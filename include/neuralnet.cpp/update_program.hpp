// SPDX-License-Identifier: MIT
#pragma once
#include "training_program.hpp"
#include "compute_optimizer.hpp"
#include "compute_loss.hpp"
#include <cmath>
#include <limits>
#include <optional>

namespace nn
{
// 计划的优化器身份：名字 + 结构超参（进计划身份）+ 是否捕获裁剪区。
// 定义在命名空间作用域：它是捕获入口的默认实参类型，而带默认成员初始化的
// 嵌套类型不能在同一类的默认实参里就地默认构造。
struct UpdateOptimizerSpec
{
    std::string_view optimizer = "adam";
    UpdateMath math{};
    bool clipping = false;
};

// 捕获规格的唯一来源 = **live 优化器的声明**。手拼 `UpdateMath`（从 TrainingConfig
// 取 β/wd）会与实例的配方漂移——例如 Adam 根本不消费 weight_decay，手拼出来的
// "adam + wd=0.01" 与实例声明的 "decay=none" 就不是同一份计划（B03 实测撞到）。
[[nodiscard]] inline UpdateOptimizerSpec optimizer_spec_of(const Optimizer& live,
                                                           bool clipping = false)
{
    const UpdateRecipe& recipe = live.recipe();
    return UpdateOptimizerSpec{optimizer_kind_name(recipe.kind), recipe.math, clipping};
}

// One fixed-shape update, separated at existing host callbacks and batch fences.
// The compiled regions own no optimizer, tensors, or per-step coefficients.
//
// 与优化器的耦合只有**声明**（`update_recipe.hpp`）：
//   · 捕获时用真实工厂在录制器上构造同种优化器 → 它自己给出槽表与系数顺序，
//     本类不做任何 `if (优化器名 == …)` 选路；
//   · 绑定时比对 live 配方与计划配方（`same_update_plan`），差异即拒绝；
//   · 每步的 lr / 偏置修正 / 衰减因子从 `coefficients_for` 取（唯一推导点），
//     按声明顺序绑成运行期标量槽——不进计划身份。
class UpdateProgram
{
    using Region = std::shared_ptr<const ModelProgram>;

public:
    using OptimizerSpec = UpdateOptimizerSpec;
    struct Batch
    {
        const Tensor& input;
        std::span<const std::size_t> documents;
        std::span<const std::size_t> labels;
        std::span<const Scalar> mask;
        const Tensor& dense;
    };
    struct Clip
    {
        ModelFrame norm;
        Region scale;
        std::vector<Tensor> gradients;
    };
    // Bound only at the final microstep. Earlier invocations cannot clear
    // accumulated gradients, advance Adam or trigger the norm readback.
    struct Finish
    {
        ModelFrame adam;
        ModelFrame clear;
        std::optional<Clip> clip;
        exstl::Result<void> clip_gradients(ComputeEngine& engine, Scalar limit)
        {
            if (!clip) EX_FAIL("update program: clipping was not captured");
            prof::Scope scope("program.clip");
            EX_TRY(result, clip->norm.execute());
            if (result->size() != 1) EX_FAIL("update program: expected one squared norm");
            // Preserve the existing scalar readback and conditional write.
            EX_TRY(norm, Optimizer::read_global_norm_(engine, result->front()));
            if (*norm <= limit) return {};
            const Scalar args[]{limit / *norm};
            EX_TRY(scale, ModelFrame::bind(clip->scale, engine, clip->gradients, args));
            return submit(*scale, "program.scale");
        }

        static exstl::Result<void> submit(ModelFrame& region, const char* name)
        {
            prof::Scope scope(name);
            EX_TRY(outputs, region.execute());
            if (!outputs->empty()) EX_FAIL("update program: unexpected update output");
            return {};
        }
    };
    struct Frame
    {
        ModelFrame model;
        std::vector<Tensor> targets;
        std::size_t units;
        std::optional<Finish> finish;
    };

private:
    TrainingProgram model_;
    LossDefinition definition_;
    OptimizerSpec spec_;
    UpdateRecipe recipe_;   // 计划身份（捕获期由同种优化器实例声明）
    Region loss_, update_, clear_, norm_, scale_;

    UpdateProgram(TrainingProgram program, LossDefinition definition, OptimizerSpec spec)
        : model_(std::move(program)), definition_(definition), spec_(spec)
    {
    }

    // 数学声明 → 完整声明。**形状由录制的输出决定**（唯一来源）：调用方自带非零形状
    // 时必须与输出一致，否则就是声明与模型不符。合法性（kind/format/分母组合、
    // 词表上限）在补齐形状之后一次判定。
    [[nodiscard]] static exstl::Result<LossDefinition> complete_(LossDefinition declared,
                                                                 const ModelProgram& graph)
    {
        const auto [classes, columns] = graph.output_shape();
        if (!classes || !columns) EX_FAIL("update program: empty model output");
        if ((declared.classes && declared.classes != classes) ||
            (declared.columns && declared.columns != columns))
            EX_FAIL(
                "update program: loss declaration shape disagrees with the model output（声明 " +
                std::to_string(declared.classes) + "×" + std::to_string(declared.columns) +
                "，输出 " + std::to_string(classes) + "×" + std::to_string(columns) + "）");
        declared.classes = classes;
        declared.columns = columns;
        if (declared.format == TargetFormat::SparseLabels && classes > loss::detail::kMaxExactLabel)
            EX_FAIL("update program: vocabulary exceeds FP32 label range");
        if (!declared.legal())
            EX_FAIL(
                "update program: illegal loss declaration（kind/format/denominator 组合不接受）");
        return declared;
    }

    // 损失区：声明 → 目标槽 → 唯一数学节点 → 封区。种子与分子都出自同一节点。
    exstl::Result<Region> record_loss_() const
    {
        auto rec = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        const auto [classes, count] = model_.graph().output_shape();
        EX_TRY(targets, loss::detail::declare_targets(*rec, definition_));
        EX_TRY(slot_list, loss::detail::target_slots(*targets));
        std::vector<Tensor> slots = std::move(*slot_list);
        EX_TRY(y, rec->try_create_tensor(classes, count, Precision::F32));
        // 分母分两类（B01 §2.2）：有效目标数随批变化 ⇒ 必须是运行期参数槽；
        // 列数/元素数是形状派生值 ⇒ 作为计划常量（同形状必然同分母，无需重绑）。
        const bool dynamic_units = definition_.denominator == DenominatorRule::ValidTargets;
        if (dynamic_units)
        {
            // 稀疏：输出槽同时是种子的目的地（原地复用，省一份 (classes,total)）。
            EX_TRY_CHECK(rec->begin_kernel(slots, {&*y, 1}, 1));
        }
        else
        {
            slots.push_back(*y);
            EX_TRY_CHECK(rec->begin_kernel(slots, {}, 0));
        }
        const std::size_t fixed_units = definition_.denominator == DenominatorRule::Elements
                                            ? definition_.classes * definition_.columns
                                            : definition_.columns;
        const Scalar seed_scale =
            dynamic_units ? rec->argument(0) : definition_.seed_scale(fixed_units);
        Tensor grad;
        Tensor* const reuse = dynamic_units ? &*y : nullptr;   // 动态参数槽必须落在声明的目的地
        EX_TRY(eval,
               loss::detail::evaluate(*rec, definition_, *y, *targets, seed_scale, &grad, reuse));
        const Tensor outputs[]{eval->sum(), grad};
        return rec->seal_kernel(outputs);
    }

    exstl::Result<void> record_clip_(std::span<const Tensor> slots)
    {
        if (slots.empty()) EX_FAIL("update program: clipping requires gradients");
        std::vector<Tensor> values(slots.begin(), slots.end());
        std::vector<TensorRef> refs;
        for (auto& g : values) refs.emplace_back(g);

        auto norm = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        EX_TRY_CHECK(norm->begin_kernel(values, {}, 0));
        EX_TRY(sum, Optimizer::gradient_square_sum_(*norm, refs));
        EX_TRY(reduction, norm->seal_kernel({&*sum, 1}));
        norm_ = std::move(*reduction);

        auto scale = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        EX_TRY_CHECK(scale->begin_kernel({}, values, 1));
        EX_TRY_CHECK(Optimizer::scale_gradients_(*scale, refs, scale->argument(0)));
        EX_TRY(apply, scale->seal_kernel({}));
        scale_ = std::move(*apply);
        return {};
    }

    // 优化器区：**由声明驱动**。槽表、系数顺序、衰减/偏置语义全部来自
    // `Optimizer::recipe()`；本函数不认识任何具体算法。
    exstl::Result<void> record_optimizer_(Model& shadow)
    {
        auto rec = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        auto& engine = *rec;
        auto params = shadow.parameters();
        auto grads = shadow.param_gradients();

        // 计划身份的早期判定（不构造实例、不分配状态就给出明确原因）。
        const auto* meta = find_optimizer(spec_.optimizer);
        if (!meta)
            EX_FAIL("update program: unknown optimizer '" + std::string(spec_.optimizer) + "'");
        const UpdateRecipe declared = make_recipe(meta->kind, spec_.math, Precision::F32);
        if (!declared.captured)
            EX_FAIL("update program: optimizer '" + std::string(spec_.optimizer) +
                    "' has no captured execution（" +
                    std::string(declared.capture_disabled_reason) + "）");

        // 用真实工厂在录制器上构造同种优化器：声明与实现同源，新增算法
        // 不需要改这里（也不允许它在这里加分支）。
        EX_TRY(detached, create_optimizer(spec_.optimizer, engine, params, grads, /*lr=*/0,
                                          spec_.math.weight_decay, PrecisionProfile{},
                                          spec_.math.beta1, spec_.math.beta2));
        recipe_ = (*detached)->recipe();
        if (!same_update_plan(recipe_, declared))
            EX_FAIL("update program: optimizer recipe disagrees with its own spec（实例 " +
                    describe_recipe(recipe_) + "，声明 " + describe_recipe(declared) + "）");

        std::vector<Tensor> sources, destinations;
        for (auto g : grads) sources.push_back(g.get());
        for (auto p : params) destinations.push_back(p.get());
        // 状态槽也是本区的**显式写目标**（顺序 = 断点契约）
        EX_TRY_CHECK((*detached)->save_state(destinations));
        EX_TRY_CHECK(rec->begin_kernel(sources, destinations, recipe_.coefficients().size()));
        UpdateCoefficients args{};
        const auto coefficients = recipe_.coefficients();
        for (std::size_t k = 0; k < coefficients.size(); ++k)
            assign_coefficient(args, coefficients[k],
                               ModelRecorder::argument(static_cast<std::uint16_t>(k)));
        EX_TRY_CHECK((*detached)->emit_all_(args));
        EX_TRY(plan, rec->seal_kernel({}));
        update_ = std::move(*plan);

        auto zero = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        std::vector<Tensor> slots;
        for (const auto& g : sources)
        {
            EX_TRY(x, zero->try_create_tensor(g.rows(), g.cols(), Precision::F32));
            slots.push_back(std::move(*x));
        }
        if (spec_.clipping) EX_TRY_CHECK(record_clip_(slots));
        EX_TRY_CHECK(zero->begin_kernel({}, slots, 0));
        for (auto& g : slots) EX_TRY_CHECK(zero->zero(g));
        EX_TRY(clear, zero->seal_kernel({}));
        clear_ = std::move(*clear);
        return {};
    }

public:
    bool supports_clipping() const noexcept { return spec_.clipping; }
    // BiasCorrected 家族的计划才要求会话计数与优化器计数同步；无状态算法
    // （SGD / Momentum / Muon）的步号由会话持有。
    bool tracks_state_step() const noexcept { return recipe_.step == StepRule::BiasCorrected; }
    const UpdateRecipe& recipe() const noexcept { return recipe_; }
    // 计划承载的数学与分母规则（会话用它取符号，不再自己假定"loss 是负对数似然"）。
    const LossDefinition& definition() const noexcept { return definition_; }

    const TrainingProgram& model_program() const noexcept { return model_; }
    bool accepts_text_batch(const Tensor& input, std::size_t docs, std::size_t vocab) const
    {
        return definition_.format == TargetFormat::SparseLabels &&
               model_.accepts_shape(input, docs) && model_.graph().output_shape().first == vocab;
    }

    // 损失是**声明**，不是菜单：调用方给出数学（`cross_entropy_math` /
    // `squared_error_math` 或自定义 LossDefinition），形状由输出补齐。
    template <class Factory>
    static exstl::Result<UpdateProgram>
    capture(Factory&& factory, std::size_t rows, std::size_t cols, std::size_t doc_count,
            LossDefinition definition, OptimizerSpec spec = {},
            ModelProgram::Scratch scratch = ModelProgram::Scratch::Reuse)
    {
        if (!std::isfinite(spec.math.beta1) || !std::isfinite(spec.math.beta2) ||
            !std::isfinite(spec.math.eps) || !std::isfinite(spec.math.weight_decay))
            EX_FAIL("update program: non-finite optimizer hyperparameters");
        auto rec = std::make_shared<ModelRecorder>(scratch);
        EX_TRY(shadow, factory(*rec));
        EX_TRY(program, TrainingProgram::record_(*rec, *shadow, rows, cols, doc_count));
        EX_TRY(complete, complete_(definition, program->graph()));
        UpdateProgram result(std::move(*program), *complete, spec);
        EX_TRY(ce, result.record_loss_());
        result.loss_ = std::move(*ce);
        EX_TRY_CHECK(result.record_optimizer_(*shadow));
        return result;
    }

    exstl::Result<Frame> bind(Model& model, Optimizer& optimizer, const Batch& batch, Scalar lr,
                              std::size_t normalization_units, std::size_t previous_units = 0,
                              bool final = true) const
    {
        if (!model.engine_bound()) EX_FAIL("update program: model has no engine");
        // 计划身份比对取代了逐类型/逐字段检查：任何会影响录制节点或常量的差异
        // （算法、槽布局、衰减规则、eps 位置、步号语义、β/eps/wd 取值）都在这里拒绝。
        const UpdateRecipe live = optimizer.recipe();
        if (!same_update_plan(live, recipe_))
            EX_FAIL("update program: incompatible optimizer（计划 " + describe_recipe(recipe_) +
                    "，实际 " + describe_recipe(live) + "）");
        if (!std::isfinite(lr)) EX_FAIL("update program: non-finite learning rate");
        EX_TRY(frame, model_.bind(model, batch.input, batch.documents));
        auto& e = model.engine();
        EX_TRY(bound,
               loss::detail::bind_targets(e, definition_, batch.dense, batch.labels, batch.mask));
        EX_TRY(slots, loss::detail::target_slots(*bound));
        std::vector<Tensor> targets = std::move(*slots);
        const std::size_t units = bound->units;
        if (!normalization_units || previous_units > normalization_units ||
            units > normalization_units - previous_units ||
            (final && units != normalization_units - previous_units))
            EX_FAIL("update program: inconsistent global normalization count");
        Frame result{std::move(*frame), std::move(targets), units, {}};
        if (!final) return result;

        std::vector<Tensor> gradients;
        for (auto g : model.param_gradients()) gradients.push_back(g.get());
        EX_TRY(clear, ModelFrame::bind(clear_, e, gradients));
        std::optional<Clip> clip;
        if (norm_)
        {
            EX_TRY(norm, ModelFrame::bind(norm_, e, gradients));
            clip.emplace(std::move(*norm), scale_, gradients);
        }
        for (auto p : model.parameters()) gradients.push_back(p.get());
        EX_TRY_CHECK(optimizer.save_state(gradients));
        // 偏置修正用**将要提交的步号**（state_step + 1）；无状态算法不消费它。
        if (tracks_state_step() &&
            optimizer.state_step() == std::numeric_limits<std::uint64_t>::max())
            EX_FAIL("update program: optimizer step overflow");
        const UpdateCoefficients c = coefficients_for(recipe_, lr, optimizer.state_step() + 1);
        std::vector<Scalar> args;
        const auto coefficients = recipe_.coefficients();
        args.reserve(coefficients.size());
        for (auto which : coefficients)
            args.push_back(coefficient_value(c, which));
        EX_TRY(update, ModelFrame::bind(update_, e, gradients, args));
        result.finish.emplace(std::move(*update), std::move(*clear), std::move(clip));
        return result;
    }

    // A negative sum of log probabilities is returned on device. The session
    // owns the denominator and the existing deferred scalar readback queue.
    exstl::Result<std::pair<Tensor, Tensor>> loss(ComputeEngine& e, Frame& frame, Tensor& logits) const
    {
        NN_PROF_SCOPE("program.loss");
        frame.targets.push_back(logits);
        // 唯一运行期标量 = 声明的种子归一化因子（系数/单位）；分母形状派生时计划里是常量。
        const Scalar args[]{definition_.seed_scale(frame.units)};
        const std::span<const Scalar> bound =
            definition_.denominator == DenominatorRule::ValidTargets ? std::span<const Scalar>(args)
                                                                     : std::span<const Scalar>{};
        EX_TRY(ce, ModelFrame::bind(loss_, e, frame.targets, bound));
        EX_TRY(outputs, ce->execute());
        return std::pair{std::move((*outputs)[0]), std::move((*outputs)[1])};
    }
};

// 产品入口的**唯一**捕获入口：门槛 → 规格（取自 live 优化器）→ 捕获 → 结构自检。
// 影子模型由调用方给同一架构工厂；本函数不认识模型、领域或损失种类。
// `Session` 走鸭子类型（`require_capture_capable()` / `optimizer()` / `model()` /
// `config()`），因此本头不必反向依赖 `training_session.hpp`。
template <class Session, class Factory>
[[nodiscard]] exstl::Result<UpdateProgram>
capture_update_plan(Session& session, Factory&& factory, std::size_t rows, std::size_t cols,
                    std::size_t documents, LossDefinition definition,
                    ModelProgram::Scratch scratch = ModelProgram::Scratch::Reuse)
{
    EX_TRY_CHECK(session.require_capture_capable());
    const UpdateOptimizerSpec spec =
        optimizer_spec_of(session.optimizer(), session.config().clip_grad_norm > 0);
    EX_TRY(plan, UpdateProgram::capture(factory, rows, cols, documents, definition, spec, scratch));
    // 同一 factory 建出的模型必须与计划结构相同，否则第一步就会执行别人的录制结果。
    EX_TRY_CHECK(plan->model_program().check(session.model()));
    return plan;
}
} // namespace nn
