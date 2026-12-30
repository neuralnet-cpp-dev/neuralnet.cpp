// SPDX-License-Identifier: MIT
#pragma once
#include "training_program.hpp"
#include "compute_optimizer.hpp"
#include "compute_loss.hpp"
#include <cmath>
#include <optional>
#include <typeinfo>

namespace nn
{
// One fixed-shape update, separated at existing host callbacks and batch fences.
// The compiled regions own no optimizer, tensors, or per-step coefficients.
class UpdateProgram
{
    using Region = std::shared_ptr<const ModelProgram>;

public:
    struct OptimizerSpec
    {
        // A present zero still requires an AdamW optimizer at bind time.
        std::optional<Scalar> adamw_decay;
        bool clipping = false;
    };
    enum class Targets { Sparse, Dense };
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
    Targets kind_;
    LossDefinition definition_;
    Scalar beta1_, beta2_;
    OptimizerSpec spec_;
    Region loss_, update_, clear_, norm_, scale_;

    UpdateProgram(TrainingProgram program, Targets targets, LossDefinition definition, Scalar beta1,
                  Scalar beta2, OptimizerSpec spec)
        : model_(std::move(program)), kind_(targets), definition_(definition), beta1_(beta1),
          beta2_(beta2), spec_(spec)
    {
    }

    // 兼容词 → 声明。只翻译目标格式与数学种类，不参与选路（B01-E1/E2）。
    [[nodiscard]] static exstl::Result<LossDefinition> define_(Targets targets, std::size_t classes,
                                                               std::size_t columns)
    {
        if (classes > loss::detail::kMaxExactLabel && targets == Targets::Sparse)
            EX_FAIL("update program: vocabulary exceeds FP32 label range");
        return loss::detail::cross_entropy_definition(
            targets == Targets::Sparse ? TargetFormat::SparseLabels : TargetFormat::DenseTargets,
            classes, columns, Precision::F32);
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

    exstl::Result<void> record_optimizer_(Model& shadow)
    {
        // Reuse only FP32 shape witnesses from the model visit. A fresh
        // recorder gives Adam its own region and independent slot namespace.
        auto rec = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        auto& engine = *rec;
        auto params = shadow.parameters();
        auto grads = shadow.param_gradients();
        Adam detached(engine, params, grads, 0, beta1_, beta2_);
        std::vector<Tensor> sources, destinations;
        for (auto g : grads) sources.push_back(g.get());
        for (auto p : params) destinations.push_back(p.get());
        EX_TRY_CHECK(detached.save_state(destinations));
        const bool decay = spec_.adamw_decay.value_or(0) != 0;
        EX_TRY_CHECK(rec->begin_kernel(sources, destinations, decay ? 4 : 3));
        std::optional<Scalar> factor;
        if (decay) factor = rec->argument(3);
        EX_TRY_CHECK(detached.emit_update_(rec->argument(0), rec->argument(1),
                                           rec->argument(2), factor));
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

    const TrainingProgram& model_program() const noexcept { return model_; }
    bool accepts_text_batch(const Tensor& input, std::size_t docs, std::size_t vocab) const
    {
        return kind_ == Targets::Sparse && model_.accepts_shape(input, docs) &&
               model_.graph().output_shape().first == vocab;
    }

    template <class Factory>
    static exstl::Result<UpdateProgram> capture(Factory&& factory, std::size_t rows,
        std::size_t cols, std::size_t doc_count, Targets targets,
        Scalar beta1 = 0.9f, Scalar beta2 = 0.999f,
        ModelProgram::Scratch scratch = ModelProgram::Scratch::Reuse,
        OptimizerSpec spec = {std::nullopt, false})
    {
        if (spec.adamw_decay && !std::isfinite(*spec.adamw_decay))
            EX_FAIL("update program: non-finite weight decay");
        auto rec = std::make_shared<ModelRecorder>(scratch);
        EX_TRY(shadow, factory(*rec));
        EX_TRY(program, TrainingProgram::record_(*rec, *shadow, rows, cols, doc_count));
        const auto [classes, count] = program->graph().output_shape();
        EX_TRY(definition, define_(targets, classes, count));
        UpdateProgram result(std::move(*program), targets, *definition, beta1, beta2, spec);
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
        if (spec_.adamw_decay)
        {
            if (typeid(optimizer) != typeid(AdamW) ||
                static_cast<AdamW&>(optimizer).wd_ != *spec_.adamw_decay)
                EX_FAIL("update program: incompatible AdamW decay");
        }
        else if (typeid(optimizer) != typeid(Adam))
            EX_FAIL("update program: expected Adam");
        auto* adam = static_cast<Adam*>(&optimizer);
        if (adam->beta1_ != beta1_ ||
            adam->beta2_ != beta2_ || adam->eps_ != Scalar{1e-8} || !std::isfinite(lr))
            EX_FAIL("update program: incompatible optimizer");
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
        if (adam->state_step() >= std::numeric_limits<std::size_t>::max())
            EX_FAIL("update program: Adam step overflow");
        const auto [first, second] = adam->bias_correction_(adam->state_step() + 1);
        const auto factor = Adam::decay_factor_(lr, spec_.adamw_decay.value_or(0));
        const Scalar args[]{lr, first, second, factor.value_or(1)};
        EX_TRY(update, ModelFrame::bind(update_, e, gradients,
                                       std::span<const Scalar>(args, factor ? 4 : 3)));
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
} // namespace nn
