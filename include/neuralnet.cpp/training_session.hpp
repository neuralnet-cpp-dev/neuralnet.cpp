#pragma once

// ── training_session.hpp — TrainingSession：单次参数更新会话（docs/internal/30）──
//
// 定位：
//   · 拥有 Model + Optimizer，结构性保证 optimizer 先于参数所有者析构；
//   · 接收一个已经装配好的 micro-batch，通过任务回调完成 forward/loss/backward；
//   · 内部维护梯度累积，在 update 边界统一归一化、裁剪、step、zero_grad；
//   · **不**拥有数据集、shuffle、epoch、lr 曲线、评估或 checkpoint 策略。
//
// 一次 update 的全局有效单位由调用方传入。Step 回调返回“已按
// gradient_units 归一化”的输出梯度；Session 再乘
// gradient_units / normalization_units，使多个 micro-batch 等价于一个
// global batch。该契约保证 mask 后有效 token 不等的 micro-batch 不会被错误地
// 按“micro 均值的均值”训练。
//
// 推荐用法：
//     auto session = EX_UNWRAP(nn::TrainingSession::create(std::move(model), cfg));
//     for (each micro_batch) {
//         auto report = EX_UNWRAP(session.train_step(
//             micro_batch, opts,
//             [&](nn::Model& model, nn::ComputeEngine& engine, const Batch& batch) {
//                 ... forward + loss + loss.backward() ...
//                 return nn::TrainingStepOutput{grad, units, loss};   // loss = LossObjective
//             }));
//     }
// ─────────────────────────────────────────────────────────────────────────

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "compute_engine.hpp"
#include "compute_optimizer.hpp"
#include "loss_definition.hpp"
#include <exstl/errors.hpp>
#include "model_container.hpp"
#include "training_program.hpp"
#include "update_program.hpp"
#include "model_serialization.hpp"   // save_checkpoint/resume（issue #37）
#include "train_state.hpp"           // TrainState / verify_resume（issue #37）
#include <neuralnet.cpp/precision.hpp>

namespace nn
{

// 创建优化器与单步执行所需的稳定配置。
// epoch/lr 曲线/数据网格不在这里；它们属于 Run Driver。
struct TrainingConfig
{
    std::string optimizer = "adamw";
    Scalar lr = 1e-4f;
    Scalar weight_decay = 0.01f;
    PrecisionProfile precision{};
    Scalar beta1 = 0.9f;
    Scalar beta2 = 0.999f;
    Scalar clip_grad_norm = 0;          // 低层 clip_grads() 的默认值
    std::size_t grad_accum_steps = 1;   // 一次 update 的 micro-step 数

    // 模型侧训练期开关（create 在构造优化器前应用）。
    bool activation_offload = false;
    std::size_t checkpoint_every = 0;
};

struct TrainingSessionState
{
    Scalar current_lr = 0;
    std::uint64_t optimizer_step = 0;
    std::size_t microsteps_in_update = 0;
    LossObjective pending_loss;
    Scalar update_lr = 0;
    std::size_t update_normalization_units = 0;
    bool accumulation_dirty = false;
};

// 任务 Step 回调的输出。
//
// `grad` 可以按本 micro-batch 的自然单位归一化（例如 CE 按本 micro 的
// 有效 token 数），但必须通过 `gradient_units` 如实报告该归一化单位数。
// `loss` 是**同一张票**：设备侧分子 + 逻辑单位 + 符号朝向，正损失只经
// `LossObjective::mean_*` 换算（单位 0 ⇒ 0）。会话按票累加，不再平行维护
// 「分子 / 单位」两个字段，也不做第二次符号翻转。
struct TrainingStepOutput
{
    Tensor grad;
    std::size_t gradient_units = 0;
    LossObjective loss;
};

// 具名多输出模型的 micro-step 结果。字段必须覆盖本次 forward 产生的输出端口；
// Session 只负责按 global normalization 缩放并交给 Model::backward_named。
struct NamedTrainingStepOutput
{
    GradientBundle gradients;
    std::size_t gradient_units = 0;
    LossObjective loss;
};

struct TrainingStepOptions
{
    std::optional<Scalar> lr;
    Scalar clip_grad_norm = 0;
    // 本次 global update 的有效单位总数。必须在本 update 的所有 micro-step
    // 中保持一致。
    std::size_t normalization_units = 0;
    bool force_update = false;

    // backward 已结束、参数尚未更新。返回 true = 中止本次 update（梯度清零，
    // report.aborted = true）；返回错误 = 传播错误并将累积标记为无效。
    std::function<exstl::Result<bool>()> before_update;
    // optimizer.step 已成功、zero_grad 之前。适合梯度统计等诊断。
    std::function<exstl::Result<void>()> after_update;
};

struct TrainingStepReport
{
    bool parameters_updated = false;
    bool aborted = false;
    std::uint64_t optimizer_step = 0;
    std::size_t microsteps_accumulated = 0;
    // 本组所有微批的规范量（分子相加、单位相加）。正损失 = `loss.mean_value(engine)`。
    LossObjective loss;
};

class TrainingSession
{
public:
    [[nodiscard]] static exstl::Result<TrainingSession> create(Model model, TrainingConfig cfg = {})
    {
        if (!model.engine_bound())
            EX_FAIL("TrainingSession::create: Model 未绑定引擎"
                    "（请用 Model(engine) / build_*_model 构建）");
        if (cfg.grad_accum_steps == 0)
            EX_FAIL("TrainingSession::create: grad_accum_steps 必须 > 0");

        if (cfg.checkpoint_every > 0) model.set_checkpoint_every(cfg.checkpoint_every);
        if (cfg.activation_offload)
        {
            if (model.engine().device() != Device::GPU)
                EX_FAIL("TrainingSession::create: activation_offload 仅支持 GPU 引擎"
                        "（CPU 的 offload 原语是 no-op，请改用 checkpoint_every）");
            model.set_activation_offload(true);
        }

        ComputeEngine& engine = model.engine();
        // 未知名在工厂侧已是错误（消息带 kOptimizerTable 的名单，RV-04）
        EX_TRY(opt, create_optimizer(cfg.optimizer, engine, model.parameters(),
                                     model.param_gradients(), cfg.lr, cfg.weight_decay,
                                     cfg.precision, cfg.beta1, cfg.beta2));

        TrainingSessionState state;
        state.current_lr = cfg.lr;
        return TrainingSession(std::move(model), std::move(*opt), std::move(cfg), std::move(state));
    }

    TrainingSession(TrainingSession&&) noexcept = default;
    TrainingSession& operator=(TrainingSession&&) noexcept = default;
    TrainingSession(const TrainingSession&) = delete;
    TrainingSession& operator=(const TrainingSession&) = delete;
    ~TrainingSession() = default;

    [[nodiscard]] Model& model() noexcept { return model_; }
    [[nodiscard]] const Model& model() const noexcept { return model_; }
    [[nodiscard]] Optimizer& optimizer() noexcept { return *opt_; }
    [[nodiscard]] const Optimizer& optimizer() const noexcept { return *opt_; }
    [[nodiscard]] ComputeEngine& engine() noexcept { return model_.engine(); }
    [[nodiscard]] const TrainingConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const TrainingSessionState& state() const noexcept { return state_; }
    [[nodiscard]] Scalar current_lr() const noexcept { return state_.current_lr; }
    [[nodiscard]] std::uint64_t step_count() const noexcept { return state_.optimizer_step; }

    // 核心单步入口。`step_fn` 只在本次调用期间使用，不进入 Session 状态。
    // 单 Tensor 与具名多输出两个入口共用 run_micro_step_ 骨架：累积/归一化/
    // 裁剪/update 的语义只有一份实现，入口之间只差梯度容器与 backward 入口。
    template <class Batch, class StepFn>
    [[nodiscard]] exstl::Result<TrainingStepReport>
    train_step(const Batch& batch, TrainingStepOptions options, StepFn&& step_fn)
    {
        return run_micro_step_<TrainingStepOutput>("train_step", batch, std::move(options),
            std::forward<StepFn>(step_fn),
            [this](const TrainingStepOutput& out) { return model_.backward(out.grad); });
    }

    // One frame per micro-step. The loss receives the captured logits and
    // returns the same gradient and normalization contract as train_step.
    template <class Loss>
    [[nodiscard]] exstl::Result<TrainingStepReport>
    train_captured_step(const TrainingProgram& program, const Tensor& input,
                        std::span<const std::size_t> docs, TrainingStepOptions options, Loss&& loss)
    {
        EX_TRY(frame, program.bind(model_, input, docs));
        auto step = [&](Model&, ComputeEngine& e, const Tensor&) -> exstl::Result<TrainingStepOutput>
        {
            EX_TRY(y, frame->forward());
            return loss(e, *y);
        };
        return run_micro_step_<TrainingStepOutput>("train_captured_step", input, std::move(options),
            step, [&](const TrainingStepOutput& out) { return frame->backward(out.grad); });
    }

    // 捕获/重放共用的**配方门槛**（与具体计划无关的部分）：全 f32、无重算/卸载、
    // 处在微批组边界。任何要启用计划路径的入口（本会话、TextTrainer、mnist/text
    // CLI）都查这一个，避免三处各写一份判据而漂移。
    [[nodiscard]] exstl::Result<void> require_capture_capable() const
    {
        if (!detail::capture_f32(cfg_.precision) || cfg_.precision.optimizer != Precision::F32)
            EX_FAIL("update graph: 需要 FP32 的 param/compute/stable/optimizer 配方（当前为 " +
                    std::string(precision_name(cfg_.precision.param)) + "/" +
                    std::string(precision_name(cfg_.precision.compute)) + "/" +
                    std::string(precision_name(cfg_.precision.stable)) + "/" +
                    std::string(precision_name(cfg_.precision.optimizer)) + "）");
        if (cfg_.checkpoint_every || cfg_.activation_offload)
            EX_FAIL("update graph: 梯度检查点或激活卸载已开启（录制区的激活无法复用）");
        if (state_.accumulation_dirty)
            EX_FAIL("update graph: 上一次 update 留下了未清理的累积梯度");
        return {};
    }

    // First and middle microbatches accumulate gradients and loss only.
    // The last one also binds the clip, optimizer and clear regions.
    [[nodiscard]] exstl::Result<TrainingStepReport>
    train_program_step(const UpdateProgram& plan, const UpdateProgram::Batch& batch,
                       TrainingStepOptions options,
                       std::function<void(const Tensor&, bool)> observe = {})
    {
        // 入口门槛全部由**声明**判定，不再比优化器名字：
        //   · 计划与 live 优化器必须是同一份配方（算法/槽/衰减/步号语义/结构超参）；
        //   · 裁剪区必须被捕获过；
        //   · 只有 BiasCorrected 家族要求会话计数与优化器计数同步（无状态算法的
        //     步号由会话持有，`state_step()` 恒 0）。
        const UpdateRecipe live = opt_->recipe();
        if (!same_update_plan(live, plan.recipe()) ||
            (options.clip_grad_norm > 0 && !plan.supports_clipping()) ||
            (plan.tracks_state_step() && state_.optimizer_step != opt_->state_step()))
            EX_FAIL("train_program_step: plan/session state mismatch（计划 " +
                    describe_recipe(plan.recipe()) + "，优化器 " + describe_recipe(live) +
                    "，session step " + std::to_string(state_.optimizer_step) +
                    " / optimizer step " + std::to_string(opt_->state_step()) + "）");
        EX_TRY_CHECK(require_capture_capable());

        const auto pending = state_.microsteps_in_update;
        if (state_.pending_loss.valid() != (pending != 0) ||
            (!pending && state_.pending_loss.units()))
            EX_FAIL("train_program_step: inconsistent pending loss");
        const bool final = options.force_update || pending + 1 >= cfg_.grad_accum_steps;
        const Scalar lr = options.lr.value_or(current_lr());
        EX_TRY(frame, plan.bind(model_, *opt_, batch, lr, options.normalization_units,
                                state_.pending_loss.units(), final));
        auto step = [&](Model&, ComputeEngine& e, const Tensor&) -> exstl::Result<TrainingStepOutput>
        {
            EX_TRY(logits, frame->model.forward());
            if (observe) observe(*logits, false);
            EX_TRY(result, plan.loss(e, *frame, *logits));
            if (observe) observe(result->second, true);
            // 符号来自计划承载的声明（CE = 负对数似然、MSE = 正平方误差），
            // 会话不假定"损失一定是负的和"。
            return TrainingStepOutput{
                std::move(result->second), frame->units,
                LossObjective{std::move(result->first), frame->units, plan.definition().sign}};
        };
        return run_micro_step_<TrainingStepOutput>("train_program_step", batch.input,
            std::move(options), step,
            [&](const TrainingStepOutput& out) { return frame->model.backward(out.grad); },
            frame->finish ? &*frame->finish : nullptr);
    }

    // 具名多输出版本：`step_fn` 返回 GradientBundle，走 Model::backward_named。
    template <class Batch, class StepFn>
    [[nodiscard]] exstl::Result<TrainingStepReport>
    train_named_step(const Batch& batch, TrainingStepOptions options, StepFn&& step_fn)
    {
        return run_micro_step_<NamedTrainingStepOutput>(
            "train_named_step", batch, std::move(options), std::forward<StepFn>(step_fn),
            [this](const NamedTrainingStepOutput& out) { return model_.backward_named(out.gradients); });
    }

    // A failed data upload can interrupt an update between two train_step calls.
    void invalidate_pending_update() noexcept
    {
        if (state_.microsteps_in_update) state_.accumulation_dirty = true;
    }

    // 失败后显式丢弃不完整 update。正常情况下 train_step 在 update 边界自动清零。
    [[nodiscard]] exstl::Result<void> reset_accumulation()
    {
        state_.accumulation_dirty = true;
        clear_accumulation_state_();
        EX_TRY_CHECK(engine().begin_batch());
        RecordingGuard rec{engine()};
        EX_TRY_CHECK(model_.zero_grad());
        auto end_r = rec.finish();
        if (end_r) state_.accumulation_dirty = false;
        return end_r;
    }

    // ── 低层逃生接口（自定义训练器/诊断）────────────────────────────────
    [[nodiscard]] exstl::Result<void> zero_grad() { return model_.zero_grad(); }

    [[nodiscard]] exstl::Result<void> clip_grads()
    {
        if (cfg_.clip_grad_norm <= 0) return {};
        return opt_->clip_grad_norm(cfg_.clip_grad_norm);
    }

    [[nodiscard]] exstl::Result<void> step()
    {
        EX_TRY(r, opt_->step());
        ++state_.optimizer_step;
        return {};
    }

    void set_lr(Scalar lr)
    {
        state_.current_lr = lr;
        opt_->set_lr(lr);
    }

    // ── 断点编排（issue #37）────────────────────────────────────────────
    // 把"存一个断点 / 从断点续训"的零件收进库：save_state + 计数器同步 +
    // 角色门控 + 载入序（load_model → load_train_state → set_state_step →
    // load_state）。此前每个自定义训练器都要手拼这套七巧板，易错点 =
    // optimizer_blob_count 忘同步、step 与 load_state 配对靠人记。
    //
    // TrainState.recipe 中与 TrainingConfig 一一对应的字段由 `fill_recipe`
    // 自动派生（optimizer/lr/decay/beta/裁剪/累积步/精度四槽）；曲线形状
    // （epochs/调度/warmup）属 Run Driver、数据集身份属域，仍由调用方补。

    // 配方派生：只填 TrainingConfig 拥有的字段，不覆盖域已填的其余字段
    // （epochs / lr_schedule / warmup / batch_size / lr_per_epoch 等）。
    void fill_recipe(TrainRecipe& recipe) const
    {
        recipe.optimizer = cfg_.optimizer;
        recipe.lr = static_cast<double>(cfg_.lr);
        recipe.weight_decay = static_cast<double>(cfg_.weight_decay);
        recipe.beta1 = static_cast<double>(cfg_.beta1);
        recipe.beta2 = static_cast<double>(cfg_.beta2);
        recipe.max_norm = static_cast<double>(cfg_.clip_grad_norm);
        recipe.accum_steps = cfg_.grad_accum_steps;
        recipe.precision = cfg_.precision;
    }

    // 一站式断点保存：内部同步计数器（global_step/lr/优化器 t）→ 导出优化器
    // 状态 → 以 Checkpoint 角色落盘（blob 计数由 save_model 按实参回填，
    // 调用方不再需要手动同步）。`state` 的域字段（数据集身份等）由调用方
    // 预填；本入口不覆盖它们。
    [[nodiscard]] exstl::Result<void> save_checkpoint(const std::string& path, const ModelSpec& spec,
                                               TrainState& state,
                                               const std::string& tokenizer_data = {})
    {
        fill_recipe(state.recipe);
        state.counters.global_step = state_.optimizer_step;
        state.counters.lr = static_cast<double>(state_.current_lr);
        state.optimizer_step = opt_->state_step();
        std::vector<Tensor> blobs;
        EX_TRY(er, opt_->save_state(blobs));
        const CheckpointState ckpt{&state, blobs};
        return save_model(path, model_, spec, tokenizer_data, ModelRole::Checkpoint, ckpt);
    }

    // 一站式续训：读训练状态段 → 可选交叉校验（`current` = 本次训练的状态
    // 快照；配方/数据集身份不一致硬报错，Relaxed 只查 kind）→ **校验通过后**
    // 载入权重（同一 .nnckpt 文件）→ 恢复优化器状态（t 先于/后于张量无序依赖，
    // 本入口固定先 t 后张量）→ 会话计数器镜像为优化器权威 t。返回加载出的
    // 状态（域读取数据集身份等字段用）。
    //
    // 顺序即契约（issue #43）：权重载入放在校验之后，Strict 校验失败时模型
    // 参数保持调用前原样，不存在"半提交"（参数已改写却返回错误）。
    [[nodiscard]] exstl::Result<std::unique_ptr<TrainState>>
    resume(const std::string& path, const TrainState* current = nullptr,
           ResumePolicy policy = ResumePolicy::Strict)
    {
        EX_TRY(loaded, load_train_state(engine(), path));
        if (current != nullptr) { EX_TRY(vr, verify_resume(*loaded->state, *current, policy)); }
        EX_TRY(lm, load_model(path, model_, nullptr, nullptr, WeightLoadIntent::Trainable));
        opt_->set_state_step(loaded->state->optimizer_step);
        EX_TRY(ls, opt_->load_state(loaded->optimizer_blobs));
        // 步号来源按**声明**分流（不是按优化器名）：
        //   · BiasCorrected 家族：优化器 `t` 是偏置修正的权威计数 ⇒ 会话镜像它
        //     （不是 counters.global_step：后者是调度索引，warm start 时可能领先）；
        //   · 无状态算法（SGD / Momentum / Muon）：`state_step()` 恒 0，把会话计数
        //     镜像成它等于清零 ⇒ 取断点里会话自己的绝对步号 `counters.global_step`。
        if (opt_->recipe().step == StepRule::BiasCorrected)
            state_.optimizer_step = opt_->state_step();
        else state_.optimizer_step = loaded->state->counters.global_step;
        if (loaded->state->counters.lr > 0) set_lr(static_cast<Scalar>(loaded->state->counters.lr));
        clear_accumulation_state_();
        return std::move(loaded->state);
    }

private:
    // GPU 录制作用域。正常路径显式 finish()；错误提前返回时析构兜底 end_batch。
    class RecordingGuard
    {
    public:
        explicit RecordingGuard(ComputeEngine& engine) noexcept : engine_(&engine) {}
        RecordingGuard(RecordingGuard&& other) noexcept : engine_(other.engine_)
        { other.engine_ = nullptr; }
        RecordingGuard& operator=(RecordingGuard&&) = delete;
        RecordingGuard(const RecordingGuard&) = delete;
        ~RecordingGuard()
        {
            if (engine_ != nullptr) (void)engine_->end_batch();
        }

        [[nodiscard]] exstl::Result<void> finish()
        {
            ComputeEngine* e = engine_;
            engine_ = nullptr;
            if (e == nullptr) return {};
            return e->end_batch();
        }

    private:
        ComputeEngine* engine_;
    };

    // ── 单步骨架：两个公开入口的唯一实现 ──────────────────────────────────
    // 顺序即契约：脏标记校验 → lr/normalization 一致性 → 录制窗口 + step_fn →
    // 按 global 单位归一化缩放 → backward → loss 累积 → update 边界 →
    // before_update / finish_update_。梯度形态相关部分（空梯度判据、缩放目标、
    // backward 入口、文案）经下方 GradOutput 重载分流，骨架本身逐位不变。
    template <class GradOutput, class Batch, class StepFn, class Backward>
    [[nodiscard]] exstl::Result<TrainingStepReport>
    run_micro_step_(const char* entry, const Batch& batch, TrainingStepOptions options,
                    StepFn&& step_fn, Backward&& backward, UpdateProgram::Finish* frame = nullptr)
    {
        if (state_.accumulation_dirty)
            EX_FAIL(entry_error_(entry, "上一次失败留下了不完整梯度；请先 reset_accumulation()"));
        if (options.normalization_units == 0)
            EX_FAIL(entry_error_(entry, "normalization_units 必须 > 0"));

        const bool starts_update = state_.microsteps_in_update == 0;
        NN_PROF_EVENT("ev.preflight", {
            nn_prof_body_.s("plan", entry)
                .u("starts_update", starts_update ? 1u : 0u)
                .u("micro", state_.microsteps_in_update)
                .u("norm_units", options.normalization_units)
                .u("step", state_.optimizer_step)
                .b("force_update", options.force_update)
                .b("progress_hook", static_cast<bool>(options.before_update))
                .f("lr_req", static_cast<double>(options.lr.value_or(current_lr())), 8);
        });
        if (starts_update)
        {
            if (options.lr) set_lr(*options.lr);
            state_.update_lr = state_.current_lr;
            state_.update_normalization_units = options.normalization_units;
        }
        else
        {
            if (options.lr && *options.lr != state_.update_lr)
                EX_FAIL(entry_error_(entry, "同一 update 的 lr 发生变化"));
            if (options.normalization_units != state_.update_normalization_units)
                EX_FAIL(entry_error_(
                    entry, "同一 update 的 normalization_units 发生变化（" +
                               std::to_string(state_.update_normalization_units) + " vs " +
                               std::to_string(options.normalization_units) + "）"));
        }

        // update 起点不再清零：finish_update_ 成功路径已 zero_grad，构造期
        // InitSpec::zero 与 reset_accumulation() 也保证干净；失败路径靠
        // accumulation_dirty 拦截到 reset。begin_and_zero_ 每步多打一轮
        // ~N 次 fill（forward 内 140 次/步的来源之一），成功路径恒冗余。

        NN_PROF_SCOPE("train.micro");
        EX_TRY_CHECK(engine().begin_batch());
        RecordingGuard rec{engine()};
        auto out_r = step_fn(model_, engine(), batch);
        if (!out_r)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(out_r.error());
        }
        GradOutput out = std::move(*out_r);
        if (!has_gradients_(out))
        {
            state_.accumulation_dirty = true;
            EX_FAIL(entry_error_(entry, empty_grad_detail_(out)));
        }

        if (out.gradient_units > 0 && options.normalization_units != out.gradient_units)
        {
            if (out.gradient_units > options.normalization_units)
            {
                state_.accumulation_dirty = true;
                EX_FAIL(entry_error_(entry, "gradient_units 超出 normalization_units（" +
                                                std::to_string(out.gradient_units) + " > " +
                                                std::to_string(options.normalization_units) +
                                                "）"));
            }
            const Scalar scale = static_cast<Scalar>(out.gradient_units) /
                                 static_cast<Scalar>(options.normalization_units);
            if (auto sr = scale_gradients_(out, scale); !sr)
            {
                state_.accumulation_dirty = true;
                EX_FAIL(sr.error());
            }
            NN_PROF_EVENT("ev.scale", {
                nn_prof_body_.u("micro", state_.microsteps_in_update)
                    .u("grad_units", out.gradient_units)
                    .u("norm_units", options.normalization_units)
                    .f("factor", static_cast<double>(scale), 8);
            });
        }

        if (auto bwd = backward(out); !bwd)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(bwd.error());
        }
        NN_PROF_EVENT("ev.backward", {
            nn_prof_body_.u("micro", state_.microsteps_in_update)
                .u("grad_units", out.gradient_units)
                .u("loss_units", out.loss.units())
                .u("step", state_.optimizer_step);
        });

        // 分子相加、单位相加：换算（正损失）只在 LossObjective 里，会话不碰符号。
        if (auto ar = state_.pending_loss.accumulate(engine(), out.loss); !ar)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(ar.error());
        }

        if (auto end_r = rec.finish(); !end_r)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(end_r.error());
        }
        ++state_.microsteps_in_update;
        NN_PROF_EVENT("ev.micro_done", {
            nn_prof_body_.u("micro", state_.microsteps_in_update)
                .u("grad_units", out.gradient_units)
                .u("loss_units", state_.pending_loss.units())
                .u("norm_units", options.normalization_units)
                .u("step", state_.optimizer_step)
                .b("force_update", options.force_update);
        });

        const bool update_ready = state_.microsteps_in_update >= cfg_.grad_accum_steps;
        if (!update_ready && !options.force_update)
        {
            TrainingStepReport report;
            report.optimizer_step = state_.optimizer_step;
            report.microsteps_accumulated = state_.microsteps_in_update;
            NN_PROF_EVENT("ev.report", {
                nn_prof_body_.u("microsteps", report.microsteps_accumulated)
                    .u("step", report.optimizer_step)
                    .b("updated", false)
                    .b("aborted", false);
            });
            return report;
        }

        if (options.before_update)
        {
            auto stop_r = options.before_update();
            if (!stop_r)
            {
                state_.accumulation_dirty = true;
                EX_FAIL(stop_r.error());
            }
            NN_PROF_EVENT("ev.before_update", {
                nn_prof_body_.u("micro", state_.microsteps_in_update)
                    .u("step", state_.optimizer_step)
                    .b("abort", *stop_r);
            });
            if (*stop_r)
            {
                EX_TRY_CHECK(reset_accumulation());
                TrainingStepReport report;
                report.aborted = true;
                report.optimizer_step = state_.optimizer_step;
                NN_PROF_EVENT("ev.report", {
                    nn_prof_body_.u("microsteps", state_.microsteps_in_update)
                        .u("step", report.optimizer_step)
                        .b("updated", false)
                        .b("aborted", true);
                });
                return report;
            }
        }

        EX_TRY_CHECK(finish_update_(options, frame));

        TrainingStepReport report;
        report.parameters_updated = true;
        report.optimizer_step = state_.optimizer_step;
        report.microsteps_accumulated = state_.microsteps_in_update;
        report.loss = std::move(state_.pending_loss);
        NN_PROF_EVENT("ev.report", {
            nn_prof_body_.u("microsteps", report.microsteps_accumulated)
                .u("step", report.optimizer_step)
                .u("loss_units", report.loss.units())
                .b("updated", true)
                .b("aborted", false);
        });
        clear_accumulation_state_();
        return report;
    }

    // 错误文案带入口名（骨架共用，文案仍区分调用方）。
    [[nodiscard]] static std::string entry_error_(const char* entry, std::string_view detail)
    { return std::string("TrainingSession::") + entry + ": " + std::string(detail); }

    // ── 梯度形态分流（骨架的唯一差异化面）────────────────────────────────
    [[nodiscard]] static bool has_gradients_(const TrainingStepOutput& out) noexcept
    { return out.grad.valid(); }
    [[nodiscard]] static bool has_gradients_(const NamedTrainingStepOutput& out) noexcept
    { return out.gradients.size() != 0; }

    [[nodiscard]] static std::string_view empty_grad_detail_(const TrainingStepOutput&) noexcept
    { return "Step 回调返回了空梯度"; }
    [[nodiscard]] static std::string_view
    empty_grad_detail_(const NamedTrainingStepOutput&) noexcept
    { return "Step 回调返回了空梯度包"; }

    [[nodiscard]] exstl::Result<void> scale_gradients_(TrainingStepOutput& out, Scalar scale)
    { return engine().scale_inplace(out.grad, scale); }

    [[nodiscard]] exstl::Result<void> scale_gradients_(NamedTrainingStepOutput& out, Scalar scale)
    {
        for (std::size_t i = 0; i < out.gradients.schema().size(); ++i)
        {
            const FieldHandle handle{out.gradients.schema().fingerprint(), i};
            EX_TRY(grad_r, out.gradients.require(handle));
            if (*grad_r == nullptr) continue;
            EX_TRY_CHECK(engine().scale_inplace(**grad_r, scale));
        }
        return {};
    }

    [[nodiscard]] exstl::Result<void> finish_update_(const TrainingStepOptions& options,
                                                     UpdateProgram::Finish* frame)
    {
        NN_PROF_SCOPE("train.update");
        auto begin = engine().begin_batch();
        if (!begin)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(begin.error());
        }
        RecordingGuard rec{engine()};

        const Scalar max_norm = options.clip_grad_norm;
        NN_PROF_EVENT("ev.clip", {
            nn_prof_body_.f("max_norm", static_cast<double>(max_norm), 8)
                .b("applied", max_norm > 0)
                .s("route", frame ? "program" : "optimizer")
                .u("step_before", state_.optimizer_step);
        });
        if (max_norm > 0)
        {
            auto clipped = frame ? frame->clip_gradients(engine(), max_norm)
                                 : opt_->clip_grad_norm(max_norm);
            if (!clipped)
            {
                state_.accumulation_dirty = true;
                EX_FAIL(clipped.error());
            }
        }

        if (auto s = frame ? UpdateProgram::Finish::submit(frame->adam, "program.adam")
                           : opt_->step(); !s)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(s.error());
        }
        ++state_.optimizer_step;
        // 计划路径不调用 `opt_->step()`，偏置修正计数由会话推回优化器
        // （无状态算法不覆写 set_state_step ⇒ 自然 no-op）。
        if (frame) opt_->set_state_step(state_.optimizer_step);
        state_.current_lr = state_.update_lr;
        NN_PROF_EVENT("ev.param_write", {
            nn_prof_body_.u("microsteps", state_.microsteps_in_update)
                .u("step_before", state_.optimizer_step - 1)
                .u("step_after", state_.optimizer_step)
                .u("loss_units", state_.pending_loss.units())
                .b("program", frame != nullptr)
                .f("lr", static_cast<double>(state_.current_lr), 8);
        });

        if (options.after_update)
        {
            if (auto h = options.after_update(); !h)
            {
                state_.accumulation_dirty = true;
                EX_FAIL(h.error());
            }
        }
        if (auto z = frame ? UpdateProgram::Finish::submit(frame->clear, "program.clear")
                           : model_.zero_grad(); !z)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(z.error());
        }
        NN_PROF_EVENT("ev.zero_grad", {
            nn_prof_body_.u("step", state_.optimizer_step)
                .b("program", frame != nullptr);
        });
        if (auto end_r = rec.finish(); !end_r)
        {
            state_.accumulation_dirty = true;
            EX_FAIL(end_r.error());
        }
        return {};
    }

    void clear_accumulation_state_() noexcept
    {
        state_.microsteps_in_update = 0;
        state_.pending_loss = {};
        state_.update_lr = state_.current_lr;
        state_.update_normalization_units = 0;
    }

    // ⚠ 声明顺序 = 析构顺序：model 先声明、optimizer 后声明 ⇒ optimizer 先析构。
    Model model_{};
    std::unique_ptr<Optimizer> opt_{};
    TrainingConfig cfg_{};
    TrainingSessionState state_{};

    TrainingSession(Model model, std::unique_ptr<Optimizer> opt, TrainingConfig cfg,
                    TrainingSessionState state)
        : model_(std::move(model)), opt_(std::move(opt)), cfg_(std::move(cfg)),
          state_(std::move(state))
    {
    }
};

} // namespace nn
