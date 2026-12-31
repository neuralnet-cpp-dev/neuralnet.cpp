#pragma once

// ── run_driver.hpp — 领域无关训练骨架（RFC 32 §5；issue #39）─────────────
//
// 补上 `TrainingSession`（单步，docs/internal/30）与 `TextTrainer`（文本域驱动）
// 之间的**空洞层**：epoch/step 循环、lr 调度接线、断点节奏、报告聚合。
//
// 分层（不变 vs 可变）：
//   · **RunDriver（本头）拥有"不变"**：外层循环、`compute_epoch_lr`/`compute_step_lr`
//     接线、断点触发时机（epoch 边界 + save_interval）、计数器归一化、报告；
//   · 域通过 RunHooks::do_update 取数据、切分微批、提供损失绑定与指标回读。
//     RunDriver::train_update 组织一次更新，TrainingSession 持有梯度和优化器状态。
//
// 必选核心 vs 可选能力（自由度不损失，RFC §5.1）：
//   · 必选：epoch/step 计数、断点时机、lr 接线、报告聚合 —— 保证库口径统一；
//   · 可选（默认开，可关/可空）：评估 `evaluate`、指标 `on_epoch_end`、
//     断点 `on_checkpoint`、相位 `on_phase` —— 空 = 该能力不启用。
//
// 用法（域只写 do_update，不碰外层循环）：
//     auto driver = EX_UNWRAP(nn::RunDriver::create(session, source, state, cfg));
//     driver.set_hooks({.do_update = [&](nn::TrainingSession& s, const nn::UpdateRequest& r) {
//         ... 取批 / micro 切分 / nn::RunDriver::train_update(s, count, options, prepare) ...
//         return nn::UpdateOutcome{...};
//     }});
//     auto report = EX_UNWRAP(driver.fit());
// ─────────────────────────────────────────────────────────────────────────

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <exstl/errors.hpp>      // exstl::Result / EX_FAIL / EX_TRY
#include "batch_source.hpp"                   // nn::BatchSource / BatchAt
#include "compute_engine.hpp"                 // nn::ComputeEngine
#include "lr_scheduler.hpp"                   // compute_epoch_lr / compute_step_lr
#include "train_state.hpp"                    // nn::TrainState
#include "compute_loss.hpp"
#include "training_session.hpp"               // nn::TrainingSession

namespace nn
{

// ── 一次 update 的请求（driver → 域；"何时 + 什么 lr"由 driver 决定）────────
struct UpdateRequest
{
    std::size_t epoch = 0;              // 当前 epoch（步进驱动 = 0）
    std::size_t step = 0;               // 本 epoch 内步号
    std::uint64_t global_step = 0;      // 绝对步号 = epoch·steps_per_epoch + step
                                        //（跨续训累计，与 step 级调度同定义）
    Scalar lr = 0;                      // 本步学习率（driver 按 schedule 算好）
    bool is_final_step = false;         // 完整执行本次 update 后停止（不是提前结束微批）
    std::size_t steps_per_epoch = 0;    // 0 = 无固定 epoch（步进驱动）
};

// ── 一次 update 的结果（域 → driver；"是否更新/是否中止/消费了多少"）────────
struct UpdateOutcome
{
    bool parameters_updated = false;
    bool aborted = false;               // 探针要求中止（exit 9 语义）
    std::size_t samples = 0;            // 本步消费样本数（末批可能不满）
    Scalar loss = 0;                    // 本步 loss（域已回读后给出）
    bool has_loss = false;              // false = 本步无 loss（不计入均值）
};

// ── 训练报告（领域无关；退出码/统计由调用方消费）──────────────────────────
struct RunReport
{
    Scalar seconds = 0;                 // 循环墙钟（秒）
    std::uint64_t elapsed_ns = 0;       // 同一区间的纳秒数
    std::size_t steps_executed = 0;     // 本进程执行的训练步数
    std::size_t samples_executed = 0;   // 本进程实际消费的样本数
    std::size_t ckpt_failures = 0;      // 断点保存失败次数
    std::size_t eval_failures = 0;      // 评估失败次数（评估失败不中止训练）
    int abort_code = 0;                 // 非 0 = 被探针中止（9）
    Scalar final_lr = 0;
    std::size_t final_epoch = 0;        // 停止时的 epoch（正常跑完 = epochs）
    std::size_t final_step_in_epoch = 0;// 停止时的 epoch 内步号
    Scalar avg_loss = 0;                // 最后一个完整 epoch 的平均 loss（域提供时）
};

// ── 领域注入点（do_update 必选；其余可空 = 该能力不启用）───────────────────
struct RunHooks
{
    // 必选：执行一步 optimizer update（取批 + micro 切分 + train_step）。
    // 域在这里拥有 batch 类型与 loss 回读时机；driver 只给 lr/步号/final 标记。
    std::function<exstl::Result<UpdateOutcome>(TrainingSession&, const UpdateRequest&)> do_update;

    // 可选：一个 epoch 结束时的评估（返回标量指标，如 test loss）。
    std::function<exstl::Result<Scalar>(TrainingSession&, std::size_t epoch)> evaluate;
    // 可选：一个 epoch 结束（指标/落盘）。返回错误 = 中止训练并传播
    // （epoch 末 drain 等失败必须能终止，与旧 TextTrainer 口径一致）。
    std::function<exstl::Result<void>(const RunReport&, std::size_t epoch)> on_epoch_end;
    // 可选：断点请求（"何时/状态是什么"由 driver 决定；路径与格式由域落地）。
    // 返回错误 = 本次断点未落盘（driver 计数，训练继续）。
    std::function<exstl::Result<void>(TrainingSession&, const TrainState&)> on_checkpoint;
    // 可选：显存/阶段标记探针。
    std::function<void(const char*)> on_phase;
};

// ── 骨架配置（领域无关的运行配方）─────────────────────────────────────────
struct RunDriverConfig
{
    int epochs = 1;                     // <=0 = 步进驱动（按 max_steps 推进；0 = 0 步）
    std::size_t max_steps = 0;          // 0 = 按 epoch 跑完
    int stop_after_epoch = 0;           // >0 = 训到该 epoch（1-based，不含）存档退出

    // lr 调度（接线 compute_epoch_lr / compute_step_lr）
    std::string lr_schedule = "fixed";  // 名单见 kLrSchedules（lr_scheduler.hpp）
    Scalar lr = 0.001f;
    Scalar min_lr = 0;
    int warmup_epochs = 0;
    std::size_t warmup_steps = 0;
    std::vector<Scalar> lr_per_epoch;   // 逃生舱：非空则覆盖自动调度

    // 断点节奏
    std::size_t save_interval = 0;      // 0 = 仅 epoch 边界断点

    // 可选能力开关（默认全开；关 = 高自由度/简单域）
    bool enable_checkpoint = true;
    bool enable_metrics = true;
    bool enable_eval = true;
};

// ═══════════════════════════════════════════════════════════════════════
//  RunDriver：领域无关训练骨架
// ═══════════════════════════════════════════════════════════════════════
// Own device tensors until the micro-step returns. Host spans borrow the prepared batch.
struct CrossEntropyBatch
{
    CrossEntropyLoss& loss;
    Tensor input;
    Tensor dense;
    std::span<const std::size_t> documents;
    std::span<const std::size_t> labels;
    std::span<const Scalar> mask;
    std::size_t classes;
    const UpdateProgram* program = nullptr;

    [[nodiscard]] exstl::Result<TrainingStepReport>
    execute(TrainingSession& session, const TrainingStepOptions& options) const
    {
        if (program)
        {
            const UpdateProgram::Batch bindings{input, documents,
                                                labels, mask, dense};
            return session.train_program_step(*program, bindings, options);
        }
        return session.train_step(*this, options,
            [](Model& model, ComputeEngine& engine, const auto& data)
                -> exstl::Result<TrainingStepOutput>
            {
                EX_TRY(logits, model.forward(data.input));
                return data.evaluate(engine, *logits);
            });
    }

    [[nodiscard]] exstl::Result<TrainingStepOutput> evaluate(ComputeEngine& engine, Tensor& logits) const
    {
        if (logits.rows() != classes)
            EX_FAIL("CrossEntropyBatch: 模型 logits 行数与标签类别数不匹配");
        // 分子落在规范量里（`loss.objective()`）；这里只取单位数，不另存一份。
        std::size_t units = 0;
        if (labels.empty())
        {
            EX_TRY_CHECK(loss.forward_dense_sum(engine, logits, dense));
            units = loss.objective().units(); // 稠密分母 = 列数（声明决定，不在此重算）
        }
        else
        {
            EX_TRY_CHECK(
                loss.forward_sparse_sum(engine, logits, labels, mask, classes, units, &logits));
        }
        EX_TRY(grad, loss.backward());
        NN_PROF_EVENT("ev.loss", {
            nn_prof_body_.s("targets", labels.empty() ? "dense" : "sparse")
                .u("classes", classes)
                .u("cols", logits.cols())
                .u("units", units)
                .u("documents", documents.size())
                .b("reuse_logits", !labels.empty());
        });
        return TrainingStepOutput{std::move(*grad), units, loss.objective()};
    }
};

class RunDriver
{
public:
    [[nodiscard]] static exstl::Result<RunDriver> create(TrainingSession& session, BatchSource& source,
                                                  std::unique_ptr<TrainState> state,
                                                  RunDriverConfig cfg)
    {
        if (!state) EX_FAIL("RunDriver::create: state 不能为空（域需提供其 TrainState 子类）");
        if (cfg.epochs < 0) EX_FAIL("RunDriver::create: epochs 不能为负");
        if (cfg.stop_after_epoch < 0) EX_FAIL("RunDriver::create: stop_after_epoch 不能为负");
        if (cfg.stop_after_epoch > cfg.epochs && cfg.epochs > 0)
            EX_FAIL("RunDriver::create: stop_after_epoch 超出 epochs");
        return RunDriver(session, source, std::move(state), std::move(cfg));
    }

    // A prepared group is one optimizer transaction. Never adopt partial gradients
    // from an earlier failed group or commit before the final micro-batch.
    template <class Prepare>
    [[nodiscard]] static exstl::Result<TrainingStepReport>
    train_update(TrainingSession& session, std::size_t count, TrainingStepOptions options,
                 Prepare&& prepare)
    {
        if (!count || count > session.config().grad_accum_steps || !options.normalization_units ||
            session.state().microsteps_in_update || session.state().accumulation_dirty)
            EX_FAIL("RunDriver::train_update: 无效微批组或存在未清理的累积梯度");

        auto run_micro = [&](std::size_t i) -> exstl::Result<TrainingStepReport>
        {
            EX_TRY(batch, prepare(i));
            options.force_update = i + 1 == count;
            return batch->execute(session, options);
        };
        for (std::size_t i = 0; i < count; ++i)
        {
            auto report = run_micro(i);
            if (!report)
            {
                session.invalidate_pending_update();
                EX_FAIL(report.error());
            }
            // Release the uploaded inputs before trimming the device pool.
            auto released = session.engine().release_idle_pool_blocks();
            if (!released)
            {
                session.invalidate_pending_update();
                EX_FAIL(released.error());
            }
            if (report->aborted) return std::move(*report);
            if (report->parameters_updated != options.force_update)
            {
                session.invalidate_pending_update();
                EX_FAIL("RunDriver::train_update: 参数更新与微批组边界不一致");
            }
            if (report->parameters_updated) return std::move(*report);
        }
        EX_FAIL("RunDriver::train_update: 未完成更新");
    }

    // 注入钩子（生命周期：活到下一次 fit 返回；fit 结束会清空）。
    void set_hooks(RunHooks hooks) { hooks_ = std::move(hooks); }

    // 驱动：epoch×step 循环 + lr 接线 + 断点节奏 + 报告。
    // 循环形态留在本函数；单步更新序列、epoch 收尾、断点计数器装配由 FitRun 唯一实现。
    [[nodiscard]] exstl::Result<RunReport> fit()
    {
        if (!hooks_.do_update) EX_FAIL("RunDriver::fit: do_update 钩子必选（域的单步更新逻辑）");

        const auto t0 = std::chrono::steady_clock::now();
        const auto spe = source_.steps_per_epoch();   // nullopt = 步进驱动
        const bool epoch_mode = spe.has_value() && cfg_.epochs > 0;

        FitRun run{*this, epoch_mode, spe.value_or(0)};
        EX_TRY_CHECK(run.init_start());     // 起点校验 + 起始 epoch 的 lr
        EX_TRY_CHECK(run.rewind_start());   // 数据源定位（断点续训 = 游标移到起点）

        if (epoch_mode)
        {
            EX_TRY_CHECK(run.run_epochs());
        }
        else
        {
            EX_TRY_CHECK(run.run_steps());
        }

        RunReport report = run.finish_report(std::chrono::steady_clock::now() - t0);
        hooks_ = {};   // 钩子只活到本次 fit 返回
        return report;
    }

    // ── 诊断面 ────────────────────────────────────────────────────────
    [[nodiscard]] const TrainState& state() const noexcept { return *state_; }
    [[nodiscard]] const RunDriverConfig& config() const noexcept { return cfg_; }

private:
    RunDriver(TrainingSession& session, BatchSource& source, std::unique_ptr<TrainState> state,
              RunDriverConfig cfg)
        : session_(session), source_(source), state_(std::move(state)), cfg_(std::move(cfg))
    {
    }

    // ── 一次 fit 的运行态（两种驱动共用同一套单步/收尾序列）────────────────
    // epoch 驱动与步进驱动只在"循环形态"和 UpdateRequest 装配上不同：
    // 单步更新序列（do_update → 记账 → 中止判定 → save_interval 断点）、epoch
    // 收尾（断点 + 评估 + 指标）、断点计数器装配在本结构里各自唯一实现。
    struct FitRun
    {
        FitRun(RunDriver& driver, bool mode_epoch, std::size_t spe);

        RunDriver& d;
        RunReport report;
        LrScheduleConfig epoch_lr_cfg;
        StepLrScheduleConfig step_lr_cfg;
        bool epoch_mode;
        std::size_t steps_per_epoch;
        Scalar current_lr;
        std::size_t start_epoch;
        std::size_t start_step;
        std::uint64_t steps_executed = 0;
        std::size_t samples_executed = 0;
        std::size_t ckpt_failures = 0;
        std::size_t eval_failures = 0;
        std::size_t last_epoch;
        std::size_t last_step_done;
        bool stop_training = false;
        int abort_code = 0;

        // 绝对步号 = epoch·steps_per_epoch + step（与 step 级调度同定义；
        // 跨续训累计，进程无关）。步进驱动退化为 step 本身。
        [[nodiscard]] std::uint64_t abs_global_step(std::size_t epoch,
                                                    std::size_t step) const noexcept
        {
            return static_cast<std::uint64_t>(epoch) * static_cast<std::uint64_t>(steps_per_epoch) +
                   static_cast<std::uint64_t>(step);
        }

        // 起点：续训位置校验 + 起始 epoch 的 lr（与 TextTrainer 同口径）
        [[nodiscard]] exstl::Result<void> init_start();
        // 数据源定位（断点续训：把游标移到起始位置）
        [[nodiscard]] exstl::Result<void> rewind_start();

        // epoch 级 lr（step_cosine 由 step 级接管）
        void sync_epoch_lr(int epoch);
        void sync_step_lr(std::uint64_t gstep);

        // 单步更新序列。返回 true = 内层循环继续；false = 停止训练（中止 / final 步）
        [[nodiscard]] exstl::Result<bool> execute_step(const UpdateRequest& req,
                                                       bool checkpoint_at_epoch_end);
        // 计数器记"下一步的位置"，epoch 边界归一化；失败计入 ckpt_failures。
        [[nodiscard]] exstl::Result<void> checkpoint(std::size_t epoch, std::size_t step_done);
        // epoch 边界：断点 + 评估 + 指标
        [[nodiscard]] exstl::Result<void> finish_epoch(std::size_t epoch);
        [[nodiscard]] exstl::Result<void> run_epochs();
        [[nodiscard]] exstl::Result<void> run_steps();
        [[nodiscard]] RunReport finish_report(std::chrono::steady_clock::duration elapsed);
    };

    TrainingSession& session_;
    BatchSource& source_;
    std::unique_ptr<TrainState> state_;
    RunDriverConfig cfg_;
    RunHooks hooks_;
};

// ═══════════════════════════════════════════════════════════════════════
//  RunDriver::FitRun —— 单步 / 收尾序列的唯一实现
// ═══════════════════════════════════════════════════════════════════════
inline RunDriver::FitRun::FitRun(RunDriver& driver, bool mode_epoch, std::size_t spe)
    : d(driver), epoch_mode(mode_epoch), steps_per_epoch(spe), current_lr(driver.cfg_.lr),
      start_epoch(static_cast<std::size_t>(driver.state_->counters.epoch)),
      start_step(static_cast<std::size_t>(driver.state_->counters.step_in_epoch)),
      last_epoch(static_cast<std::size_t>(driver.state_->counters.epoch)),
      last_step_done(static_cast<std::size_t>(driver.state_->counters.step_in_epoch))
{
    const RunDriverConfig& cfg = d.cfg_;
    epoch_lr_cfg.base_lr = cfg.lr;
    epoch_lr_cfg.min_lr = cfg.min_lr;
    epoch_lr_cfg.warmup_epochs = cfg.warmup_epochs;
    epoch_lr_cfg.total_epochs = (cfg.epochs > 0) ? cfg.epochs : 1;
    epoch_lr_cfg.schedule = cfg.lr_schedule;
    for (Scalar v : cfg.lr_per_epoch)
        epoch_lr_cfg.lr_per_epoch.push_back(v);

    step_lr_cfg.base_lr = cfg.lr;
    step_lr_cfg.min_lr = cfg.min_lr;
    step_lr_cfg.warmup_steps = static_cast<int>(cfg.warmup_steps);
    step_lr_cfg.total_steps = static_cast<int>(
        (steps_per_epoch > 0)
            ? steps_per_epoch * static_cast<std::size_t>((cfg.epochs > 0) ? cfg.epochs : 1)
            : cfg.max_steps);
    step_lr_cfg.cosine = (cfg.lr_schedule == "step_cosine");
}

inline exstl::Result<void> RunDriver::FitRun::init_start()
{
    if (epoch_mode && start_epoch > static_cast<std::size_t>(d.cfg_.epochs))
        EX_FAIL("RunDriver::fit: 断点 epoch 超出本次配方 epochs");
    if (epoch_mode && d.cfg_.lr_schedule != "step_cosine")
    {
        // 续训起点：先按起始 epoch 定 lr（与 TextTrainer 同口径）
        const Scalar elr = compute_epoch_lr(epoch_lr_cfg, static_cast<int>(start_epoch));
        if (elr != d.session_.current_lr()) d.session_.set_lr(elr);
        current_lr = elr;
    }
    return {};
}

inline exstl::Result<void> RunDriver::FitRun::rewind_start()
{
    EX_TRY_CHECK(d.source_.rewind(start_epoch, start_step));
    return {};
}

inline void RunDriver::FitRun::sync_epoch_lr(int epoch)
{
    const Scalar elr = compute_epoch_lr(epoch_lr_cfg, epoch);
    if (elr != current_lr)
    {
        d.session_.set_lr(elr);
        current_lr = elr;
    }
}

inline void RunDriver::FitRun::sync_step_lr(std::uint64_t gstep)
{
    const Scalar slr = compute_step_lr(step_lr_cfg, static_cast<int>(gstep));
    if (slr != current_lr)
    {
        d.session_.set_lr(slr);
        current_lr = slr;
    }
}

inline exstl::Result<bool> RunDriver::FitRun::execute_step(const UpdateRequest& req,
                                                           bool checkpoint_at_epoch_end)
{
    EX_TRY(outcome, d.hooks_.do_update(d.session_, req));
    samples_executed += outcome->samples;

    if (outcome->aborted)
    {
        abort_code = 9;
        stop_training = true;
        return false;
    }

    // save_interval 断点（以 update step 计）；epoch 驱动的末步已覆盖 epoch 末。
    if (d.cfg_.save_interval > 0 && ((req.step + 1) % d.cfg_.save_interval == 0 ||
                                     (checkpoint_at_epoch_end && req.step + 1 == steps_per_epoch)))
    {
        EX_TRY_CHECK(checkpoint(req.epoch, req.step + 1));
    }

    if (req.is_final_step)
    {
        stop_training = true;
        return false;
    }
    return true;
}

inline exstl::Result<void> RunDriver::FitRun::checkpoint(std::size_t epoch, std::size_t step_done)
{
    if (!d.cfg_.enable_checkpoint || !d.hooks_.on_checkpoint) return {};
    // 计数器记"下一步的位置"，epoch 边界归一化（step_done >= steps_per_epoch
    // ⇒ 下一 epoch 第 0 步）。
    if (steps_per_epoch > 0 && step_done >= steps_per_epoch)
    {
        ++epoch;
        step_done = 0;
    }
    d.state_->counters.epoch = epoch;
    d.state_->counters.step_in_epoch = step_done;
    d.state_->counters.global_step = abs_global_step(epoch, step_done);
    d.state_->counters.lr = static_cast<double>(current_lr);
    if (const auto r = d.hooks_.on_checkpoint(d.session_, *d.state_); !r) ++ckpt_failures;
    return {};
}

inline exstl::Result<void> RunDriver::FitRun::finish_epoch(std::size_t epoch)
{
    // 断点：save_interval==0 时以 epoch 边界为节奏；save_interval>0 时
    // 末步（step+1==steps_per_epoch）已覆盖 epoch 末，这里不再双写。
    if (d.cfg_.save_interval == 0) EX_TRY_CHECK(checkpoint(epoch + 1, 0));

    // 评估失败不中止训练（与 TextTrainer 同口径），但计入 RunReport 供调用方观测。
    if (d.cfg_.enable_eval && d.hooks_.evaluate)
    {
        if (const auto r = d.hooks_.evaluate(d.session_, epoch); !r) ++eval_failures;
    }

    if (d.cfg_.enable_metrics && d.hooks_.on_epoch_end)
    {
        RunReport snapshot = report;
        snapshot.steps_executed = steps_executed;
        snapshot.samples_executed = samples_executed;
        snapshot.ckpt_failures = ckpt_failures;
        snapshot.eval_failures = eval_failures;
        snapshot.final_lr = current_lr;
        snapshot.final_epoch = epoch + 1;
        snapshot.final_step_in_epoch = 0;
        EX_TRY_MSG(hk, "on_epoch_end 失败", d.hooks_.on_epoch_end(snapshot, epoch));
    }
    return {};
}

inline exstl::Result<void> RunDriver::FitRun::run_epochs()
{
    for (int epoch = static_cast<int>(start_epoch); epoch < d.cfg_.epochs; ++epoch)
    {
        // epoch 级 lr（step_cosine 由 step 级接管）
        if (d.cfg_.lr_schedule != "step_cosine") sync_epoch_lr(epoch);

        const std::size_t epoch_first_step =
            (static_cast<std::size_t>(epoch) == start_epoch) ? start_step : 0;
        EX_TRY(rw2, d.source_.rewind(static_cast<std::size_t>(epoch), epoch_first_step));

        for (std::size_t step = epoch_first_step; step < steps_per_epoch; ++step)
        {
            if (d.cfg_.lr_schedule == "step_cosine")
                sync_step_lr(static_cast<std::uint64_t>(epoch) *
                                 static_cast<std::uint64_t>(steps_per_epoch) +
                             static_cast<std::uint64_t>(step));

            const bool is_final =
                (d.cfg_.max_steps > 0) && (steps_executed + 1 >= d.cfg_.max_steps);
            ++steps_executed;
            last_epoch = static_cast<std::size_t>(epoch);
            last_step_done = step + 1;

            UpdateRequest req;
            req.epoch = static_cast<std::size_t>(epoch);
            req.step = step;
            req.global_step = abs_global_step(static_cast<std::size_t>(epoch), step);
            req.lr = current_lr;
            req.is_final_step = is_final;
            req.steps_per_epoch = steps_per_epoch;

            EX_TRY(cont, execute_step(req, /*checkpoint_at_epoch_end=*/true));
            if (!*cont) break;   // false = 中止 / 达到 max_steps 收尾
        }

        if (stop_training) break;

        EX_TRY_CHECK(finish_epoch(static_cast<std::size_t>(epoch)));

        // --stop-after-epoch：训到该 epoch（1-based，不含）即退出
        if (d.cfg_.stop_after_epoch > 0 && epoch + 1 >= d.cfg_.stop_after_epoch)
        {
            stop_training = true;
            last_epoch = static_cast<std::size_t>(epoch) + 1;
            last_step_done = 0;
            break;
        }
    }

    // 正常跑完（未中止/未提前停）⇒ 计数器归一化到 (epochs, 0)
    // （"下一步位置"语义；与 epoch 边界断点一致）。
    if (!stop_training && abort_code == 0 && static_cast<std::size_t>(d.cfg_.epochs) > start_epoch)
    {
        last_epoch = static_cast<std::size_t>(d.cfg_.epochs);
        last_step_done = 0;
    }
    return {};
}

inline exstl::Result<void> RunDriver::FitRun::run_steps()
{
    // ── 步进驱动（无固定 epoch；RL/在线学习）───────────────────────────────
    const std::size_t total = d.cfg_.max_steps;   // 0 = 0 步运行（合法）
    for (std::size_t step = start_step; step < total; ++step)
    {
        sync_step_lr(static_cast<std::uint64_t>(step));

        const bool is_final = (step + 1 >= total);
        ++steps_executed;
        last_step_done = step + 1;

        UpdateRequest req;
        req.epoch = 0;
        req.step = step;
        req.global_step = abs_global_step(0, step);
        req.lr = current_lr;
        req.is_final_step = is_final;
        req.steps_per_epoch = 0;

        EX_TRY(cont, execute_step(req, /*checkpoint_at_epoch_end=*/false));
        if (!*cont) break;   // false = 中止 / 达到 max_steps 收尾
    }
    return {};
}

inline RunReport RunDriver::FitRun::finish_report(std::chrono::steady_clock::duration elapsed)
{
    // 非中止时停止位置按"下一步位置"归一化（step_done 越过 epoch 末 ⇒
    // 下一 epoch 第 0 步）；中止保持原始 (epoch, step+1)，与旧口径一致。
    if (abort_code == 0 && steps_per_epoch > 0 && last_step_done >= steps_per_epoch)
    {
        ++last_epoch;
        last_step_done = 0;
    }

    report.seconds = std::chrono::duration<Scalar>(elapsed).count();
    report.elapsed_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    report.steps_executed = steps_executed;
    report.samples_executed = samples_executed;
    report.ckpt_failures = ckpt_failures;
    report.eval_failures = eval_failures;
    report.abort_code = abort_code;
    report.final_lr = current_lr;
    report.final_epoch = last_epoch;
    report.final_step_in_epoch = last_step_done;
    return report;
}

} // namespace nn
