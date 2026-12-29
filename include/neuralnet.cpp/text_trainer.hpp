// ── text_trainer.hpp — 文本训练 Run Driver：数据集 → global batch → Session ─
//
// P2b（docs/internal/29 §8）的"训练工厂"：把原先散在 `text_train.cpp` / `cli/
// text_train_loop.hpp` 里的**数据装配 + epoch×step 循环 + 断点状态**收进库层，
// 调用方只需要：
//
//     auto dataset  = EX_UNWRAP(nn::Dataset::open(path));
//     auto session  = EX_UNWRAP(nn::TrainingSession::create(std::move(model), tcfg));
//     auto trainer  = EX_UNWRAP(nn::TextTrainer::create(std::move(session), dataset,
//                                                       nn::TextTrainConfig{}));
//     auto report   = EX_UNWRAP(trainer.fit());
//
// 分工（docs/internal/30）：
//   · `TrainingSession` 拥有 Model + Optimizer，执行 micro-step 并内置梯度累积；
//   · Step 回调承载文本 sparse-CE，Session 不认识 token/loss mask；
//   · `TextSampleSet` 拥有样本与最终 loss_mask，负责 batch 装配；
//   · **本类 = Run Driver**：global batch 切分、sample 顺序、lr 调度、epoch、
//     测试评估、TrainState 与断点时机。Session 仍不打印、不保存、不看数据。
//
// Batch 语义：`cfg.batch_size` = 一次 optimizer update 的理论 global batch；
// 实际 micro-batch = `cfg.batch_size / cfg.accum_steps`。一次 update 的梯度按
// global batch 的有效 token 总数归一化，而不是把各 micro 的均值再平均。
//
// 可观测行为锚（与 P1-1 拆分后的 `cli/text_train_loop.hpp` 逐字一致）：
//   * 进度/epoch 汇总/测试 loss 的文案与顺序；
//   * 同一 seed 语义：每 epoch shuffle；种子默认由 random_device 给出，
//     `TextTrainConfig::shuffle_seed` 非 0 时固定（可复现）；
//   * 断点触发点与 TrainState 计数器语义（make_train_state 的 epoch 归一化）。
// ─────────────────────────────────────────────────────────────────────────

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "compute_engine.hpp"        // nn::ComputeEngine
#include "compute_loss.hpp"          // nn::CrossEntropyLoss
#include "compute_optimizer.hpp"     // nn::Optimizer
#include <neuralnet.cpp/core_config.hpp>           // nn::Scalar
#include <exstl/errors.hpp>           // exstl::Result / EX_TRY / EX_FAIL
#include <neuralnet.cpp/core_file.hpp>             // nn::sha256_file_hex（数据集身份）
#include "core_profile.hpp"          // NN_PROF_SCOPE / nn::prof::Phase
#include <neuralnet.cpp/dataset.hpp>               // nn::Dataset
#include "dataset_samples.hpp"       // nn::TextSampleSet / TextSampleBatch
#include <neuralnet.cpp/domain_tokenizer.hpp>      // nn::load_tokenizer_from_kvrec / Tokenizer
#include "lr_scheduler.hpp"          // nn::compute_epoch_lr / compute_step_lr
#include "run_driver.hpp"            // nn::RunDriver（RFC 32：外层循环/lr/断点节奏）
#include "model_container.hpp"       // nn::Model
#include "text_train_config.hpp"     // nn::TextTrainConfig
#include "train_state.hpp"           // nn::TrainState / DatasetIdentity
#include "training_session.hpp"      // nn::TrainingSession

namespace nn
{

// ── 断点保存请求（CLI 的序列化层在 hook 里落地）──────────────────────────
// Trainer 负责"何时/状态是什么"，保存路径与文件格式留给调用方（CLI 的
// `save_ckpt_with_state` / 库外使用者自己的 save_model）。
struct TextCheckpointRequest
{
    TrainingSession& session;      // model/optimizer 的当前状态
    const TextTrainState& state;   // 已按计数器/配方/数据集身份装配好
};

// ── 训练期钩子（全部可空；空 = 该能力不启用）─────────────────────────────
struct TextTrainerHooks
{
    std::ostream* out = &std::cout;   // 进度输出（默认 stdout；测试可重定向）
    std::ostream* err = &std::cerr;   // 错误/警告输出（当前 Trainer 本体不写）

    // batch 装配完成后、上传前（诊断探针用；NN_NAN_TRACE 的 token/doc_ids 快照）
    std::function<void(TrainingSession&, const TextSampleBatch&, std::size_t step)> on_batch_ready;
    // backward 已提交后（返回 true = 探针要求中止训练：退出码 9 语义）
    std::function<bool(TrainingSession&, std::size_t step)> on_probe_check;
    // 参数更新完成、zero_grad 之前（--grad-log 的梯度统计）
    std::function<void(TrainingSession&, std::size_t epoch, std::size_t step, Scalar lr)> on_update;
    // 定期断点。返回错误 = 本次断点未落盘（Trainer 计数，训练继续）。
    // **契约**：诊断信息由 hook 自己打印（CLI 用 TextTrainCheckpointLog）；Trainer
    // 只计数并计入 TextTrainReport.ckpt_failures（供收尾退出码）。
    std::function<exstl::Result<void>(const TextCheckpointRequest&)> on_checkpoint;
    // 显存阶段标记（NN_MEM_STATS 探针）
    std::function<void(const char*)> on_phase;
};

// ── 训练结果（退出码/统计由调用方消费）───────────────────────────────────
struct TextTrainReport
{
    Scalar seconds = 0;                 // 循环墙钟（秒）
    std::uint64_t elapsed_ns = 0;       // 同一区间的纳秒数（NN_PROFILE 报告用）
    std::size_t steps_executed = 0;     // 本进程执行的训练步数（--max-steps 计数）
    std::size_t samples_executed = 0;   // 本进程实际消费的样本数（含末批不满）
    std::size_t ckpt_failures = 0;      // 断点保存失败次数（收尾退出码据此）
    int abort_code = 0;                 // 非 0 = 训练被探针中止（9）：跳过收尾保存
    Scalar final_lr = 0;
    // 训练停止时的"下一步位置"（与 Trainer 持有的 TrainState 同口径）：
    // 正常跑完 = (epochs, 0)；--max-steps 提前停 = 实际下一步；探针中止 = 不更新状态，
    // 这两个字段仍报告实际位置。
    std::size_t final_epoch = 0;
    std::size_t final_step_in_epoch = 0;
    // 取数等待（docs/internal/39 §6 的验收指标）：训练线程阻塞在预取 acquire 上的
    // 累计纳秒与"超过 1 ms"的次数。预热后应趋 0（第 1 步允许一次同步读）。
    std::uint64_t prefetch_wait_ns = 0;
    std::size_t prefetch_stalls = 0;
};

// ── 从 Session 的优化器配方派生训练配方（避免两份默认值漂移）──────────────
// `TextTrainConfig` 中 optimizer/lr/weight_decay/beta/precision/max_norm 必须与
// 构造 Session 的 `TrainingConfig` 一致（`TextTrainer::create` 会逐项校验）；
// 这个 helper 给出"从 Session 展开"的便捷起步，调用方只改数据网格/调度形状。
[[nodiscard]] inline TextTrainConfig make_text_train_config(const TrainingSession& session)
{
    TextTrainConfig c;
    const TrainingConfig& sc = session.config();
    c.optimizer_name = sc.optimizer;
    c.lr = sc.lr;
    c.weight_decay = sc.weight_decay;
    c.beta1 = sc.beta1;
    c.beta2 = sc.beta2;
    c.precision = sc.precision;
    c.max_norm = sc.clip_grad_norm;
    c.accum_steps = sc.grad_accum_steps;
    return c;
}

// ── 断点状态装配（P2b：唯一实现；CLI/测试都走这里）────────────────────────
// 计数器记的是**下一步的位置**（epoch 边界已归一化）⇒ 续训直接拿它当起点；
// `global_step` 与 step 级调度的索引同定义（= epoch·steps_per_epoch + step）；
// `lr` 只作显示/交叉校验（权威值由调度按步号重算）。
[[nodiscard]] inline TextTrainState
make_text_train_state(const TextTrainConfig& cfg, const DatasetIdentity& identity,
                      std::size_t steps_per_epoch, std::size_t epoch, std::size_t step_done,
                      Scalar current_lr, std::uint64_t optimizer_step)
{
    TextTrainState s;
    std::size_t e = epoch, st = step_done;
    if (steps_per_epoch > 0 && st >= steps_per_epoch)
    {
        ++e;
        st = 0;
    }
    s.counters.epoch = e;
    s.counters.step_in_epoch = st;
    s.counters.global_step =
        static_cast<std::uint64_t>(e) * static_cast<std::uint64_t>(steps_per_epoch) + st;
    s.counters.lr = static_cast<double>(current_lr);

    s.recipe.precision = cfg.precision;
    s.recipe.optimizer = cfg.optimizer_name;
    s.recipe.lr_schedule = cfg.lr_schedule;
    s.recipe.lr = static_cast<double>(cfg.lr);
    s.recipe.min_lr = static_cast<double>(cfg.min_lr);
    s.recipe.weight_decay = static_cast<double>(cfg.weight_decay);
    s.recipe.beta1 = static_cast<double>(cfg.beta1);
    s.recipe.beta2 = static_cast<double>(cfg.beta2);
    s.recipe.max_norm = static_cast<double>(cfg.max_norm);
    s.recipe.epochs = static_cast<std::uint64_t>(cfg.epochs);
    s.recipe.total_steps =
        static_cast<std::uint64_t>(steps_per_epoch) * static_cast<std::uint64_t>(cfg.epochs);
    s.recipe.warmup_epochs = static_cast<std::uint64_t>(cfg.warmup_epochs);
    s.recipe.warmup_steps = static_cast<std::uint64_t>(cfg.warmup_steps);
    s.recipe.batch_size = static_cast<std::uint64_t>(cfg.batch_size);
    s.recipe.micro_batch_size = static_cast<std::uint64_t>(cfg.batch_size / cfg.accum_steps);
    s.recipe.batch_size_is_global = true;
    s.recipe.accum_steps = static_cast<std::uint64_t>(cfg.accum_steps);
    s.stride = static_cast<std::uint64_t>(cfg.stride);
    s.shuffle_seed = cfg.shuffle_seed;
    s.sampler_version = cfg.shuffle_seed == 0 ? 0 : TEXT_SAMPLER_VERSION;
    s.recipe.lr_per_epoch.clear();
    s.recipe.lr_per_epoch.reserve(cfg.lr_per_epoch.size());
    for (Scalar v : cfg.lr_per_epoch)
        s.recipe.lr_per_epoch.push_back(static_cast<double>(v));

    s.dataset = identity;
    s.dataset.steps_per_epoch = static_cast<std::uint64_t>(steps_per_epoch);
    s.optimizer_step = optimizer_step;
    return s;
}

// ══════════════════════════════════════════════════════════════════════════
//  TextTrainer
// ══════════════════════════════════════════════════════════════════════════
[[nodiscard]] inline bool same_precision_profile(const PrecisionProfile& a,
                                                 const PrecisionProfile& b) noexcept
{
    return a.param == b.param && a.compute == b.compute && a.stable == b.stable &&
           a.optimizer == b.optimizer;
}
class TextTrainer
{
public:
    // 便捷入口：直接把数据集交给训练工厂（内部建样本集 + 载词表）。
    // `cfg.identity` 为空字段由工厂补齐（sha256 空 = 计算整文件摘要）。
    [[nodiscard]] static exstl::Result<TextTrainer> create(TrainingSession session, const Dataset& dataset,
                                                    TextTrainConfig cfg,
                                                    TextTrainerHooks hooks = {})
    {
        EX_TRY_MSG(tokenizer_r, "加载数据集内嵌词表失败",
                   load_tokenizer_from_kvrec(dataset.vocab_kvrec()));
        std::unique_ptr<Tokenizer> tokenizer = std::move(*tokenizer_r);

        const TextWindowConfig win{cfg.seq_len, cfg.stride, tokenizer->pad_id()};
        EX_TRY_MSG(train_r, "读取训练样本集失败",
                   TextSampleSet::create(dataset, DatasetSubset::Train, win, cfg.corpus_mode));
        std::optional<TextSampleSet> test;
        if (dataset.info().test_docs > 0)
        {
            EX_TRY_MSG(test_r, "读取测试样本集失败",
                       TextSampleSet::create(dataset, DatasetSubset::Test, win, cfg.corpus_mode));
            // 空 test 子集（合法文件：test 全是空 doc）⇒ 视为"无 test"，跳过评估
            if (test_r->sample_count() > 0) test = std::move(*test_r);
        }
        return create_impl(std::move(session), std::move(*train_r), std::move(test),
                           std::move(tokenizer), std::move(cfg), std::move(hooks));
    }

    // 高性能入口：调用方已建好样本集（避免同一数据集重复加载/哈希），
    // CLI 走这条（样本集在打印数据集统计时就要用到）。
    [[nodiscard]] static exstl::Result<TextTrainer> create(TrainingSession session, TextSampleSet train,
                                                    std::optional<TextSampleSet> test,
                                                    TextTrainConfig cfg,
                                                    TextTrainerHooks hooks = {})
    {
        // 高性能入口的网格来自样本集：配方必须与样本集一致（否则 cfg 会被静默覆盖）
        if (train.subset() != DatasetSubset::Train)
            EX_FAIL("TextTrainer::create: 训练样本集必须是 DatasetSubset::Train");
        if (test && test->subset() != DatasetSubset::Test)
            EX_FAIL("TextTrainer::create: 测试样本集必须是 DatasetSubset::Test");
        if (cfg.seq_len != train.seq_len())
            EX_FAIL("TextTrainer::create: 配方 seq_len 与训练样本集不一致（" +
                    std::to_string(cfg.seq_len) + " vs " + std::to_string(train.seq_len()) + "）");
        if (cfg.stride != 0 && cfg.stride != train.stride())
            EX_FAIL("TextTrainer::create: 配方 stride 与训练样本集不一致（" +
                    std::to_string(cfg.stride) + " vs " + std::to_string(train.stride()) + "）");
        EX_TRY_MSG(tokenizer_r, "加载数据集内嵌词表失败",
                   load_tokenizer_from_kvrec(train.vocab_kvrec()));
        if ((*tokenizer_r)->pad_id() != train.pad_id())
            EX_FAIL("TextTrainer::create: 样本集 pad_id 与词表不一致（" +
                    std::to_string(train.pad_id()) + " vs " +
                    std::to_string((*tokenizer_r)->pad_id()) + "）");
        return create_impl(std::move(session), std::move(train), std::move(test),
                           std::move(*tokenizer_r), std::move(cfg), std::move(hooks));
    }

    TextTrainer(TextTrainer&&) noexcept = default;
    TextTrainer& operator=(TextTrainer&&) noexcept = default;
    TextTrainer(const TextTrainer&) = delete;
    TextTrainer& operator=(const TextTrainer&) = delete;
    ~TextTrainer() = default;

    // ── 训练 ────────────────────────────────────────────────────────────
    // 安装/替换钩子（CLI 在 fit 前装诊断/断点；库外使用者可留空）。
    // **生命周期契约**：hooks 只保证活到下一次 `fit()` 返回（fit 结束会清空），
    // 因此 lambda 捕获的局部引用必须活过这次调用；不要在 set_hooks 后移动 Trainer
    // 再依赖"捕获自身"的钩子。
    void set_hooks(TextTrainerHooks hooks) { hooks_ = std::move(hooks); }

    // Opt in before fit. Capture each distinct microbatch width once.
    // Publish the plans together only after every shape has been checked.
    template <class Factory>
    [[nodiscard]] exstl::Result<void> enable_update_graph(Factory&& factory)
    {
        const auto& training = session_.config();
        if (session_.engine().device() != Device::GPU)
            EX_FAIL("TextTrainer: update graph requires a Vulkan training session");
        if ((training.optimizer != "adam" && training.optimizer != "adamw") ||
            training.checkpoint_every || training.activation_offload ||
            !detail::capture_f32(training.precision) || training.precision.optimizer != Precision::F32)
            EX_FAIL("TextTrainer: update graph needs FP32 Adam/AdamW without recompute or offload");
        const std::size_t seq = cfg_.seq_len, batch = micro_batch_size_;
        if (!seq || !batch || seq > std::numeric_limits<std::size_t>::max() / batch)
            EX_FAIL("TextTrainer: invalid capture grid");
        UpdateProgram::OptimizerSpec spec{std::nullopt, training.clip_grad_norm > 0};
        if (training.optimizer == "adamw") spec.adamw_decay = training.weight_decay;
        std::vector<Bucket> plans;
        const auto tail = sample_count() % batch;
        for (auto width : {batch, tail})
        {
            if (!width || width > sample_count()) continue;
            EX_TRY(plan, UpdateProgram::capture(factory, seq, width, seq * width,
                                               UpdateProgram::Targets::Sparse, training.beta1, training.beta2,
                                               ModelProgram::Scratch::Reuse, spec));
            EX_TRY_CHECK(plan->model_program().check(session_.model()));
            if (plan->model_program().graph().output_shape().first != tokenizer_->vocab_size())
                EX_FAIL("TextTrainer: update graph vocabulary mismatch");
            plans.push_back({width, std::move(*plan)});
        }
        programs_ = std::move(plans);
        return {};
    }
    [[nodiscard]] std::size_t replayed_updates() const noexcept { return replayed_updates_; }

    [[nodiscard]] exstl::Result<TextTrainReport> fit();

    // ── 访问器（打印/门禁/测试）─────────────────────────────────────────
    [[nodiscard]] TrainingSession& session() noexcept { return session_; }
    [[nodiscard]] const TrainingSession& session() const noexcept { return session_; }
    [[nodiscard]] const Tokenizer& tokenizer() const noexcept { return *tokenizer_; }
    [[nodiscard]] std::size_t sample_count() const noexcept { return train_.sample_count(); }
    [[nodiscard]] std::size_t steps_per_epoch() const noexcept { return steps_per_epoch_; }
    [[nodiscard]] std::size_t micro_batch_size() const noexcept { return micro_batch_size_; }
    [[nodiscard]] const TextSampleSet& train_samples() const noexcept { return train_; }
    [[nodiscard]] const TextSampleSet* test_samples() const noexcept
    { return test_ ? &*test_ : nullptr; }
    [[nodiscard]] const DatasetIdentity& dataset_identity() const noexcept { return identity_; }
    // 数据集身份 sha256 的懒补齐（仅 `defer_dataset_sha256` 时有活干）：已有值即返回，
    // 否则走 `cfg.dataset_sha256_provider`（CLI 的后台哈希线程）或现算一次，并同步进
    // `train_state_`。幂等——首次写断点状态前调用即可。
    [[nodiscard]] exstl::Result<void> ensure_dataset_sha256();
    [[nodiscard]] const TextTrainState& train_state() const noexcept { return train_state_; }
    [[nodiscard]] const TextTrainConfig& config() const noexcept { return cfg_; }

private:
    struct PendingLoss
    {
        std::size_t slot = 0;
        std::size_t step = 0;
        std::size_t valid = 0;
        Scalar inv_num_valid = Scalar{0};
        Tensor keepalive;   // 回读命令引用的张量须活到就绪
    };

    TextTrainer(TrainingSession session, TextSampleSet train, std::optional<TextSampleSet> test,
                std::unique_ptr<Tokenizer> tokenizer, TextTrainConfig cfg, TextTrainerHooks hooks,
                DatasetIdentity identity, std::size_t steps_per_epoch, std::size_t micro_batch_size)
        : session_(std::move(session)), train_(std::move(train)), test_(std::move(test)),
          tokenizer_(std::move(tokenizer)), cfg_(std::move(cfg)), hooks_(std::move(hooks)),
          identity_(std::move(identity)), steps_per_epoch_(steps_per_epoch),
          micro_batch_size_(micro_batch_size)
    {
        ce_loss_.set_precision_profile(cfg_.precision);
        train_state_ = make_text_train_state(cfg_, identity_, steps_per_epoch_,
                                             static_cast<std::size_t>(cfg_.start_epoch),
                                             cfg_.start_step, cfg_.lr, session_.step_count());
    }

    [[nodiscard]] static exstl::Result<TextTrainer>
    create_impl(TrainingSession session, TextSampleSet train, std::optional<TextSampleSet> test,
                std::unique_ptr<Tokenizer> tokenizer, TextTrainConfig cfg, TextTrainerHooks hooks)
    {
        // 形状/网格前置条件（fail-fast：训练工厂不接受无法定义 step 的配置）
        if (cfg.batch_size == 0) EX_FAIL("TextTrainer::create: batch_size（global batch）必须 > 0");
        if (cfg.accum_steps == 0) EX_FAIL("TextTrainer::create: accum_steps 必须 > 0");
        if (cfg.batch_size % cfg.accum_steps != 0)
            EX_FAIL("TextTrainer::create: batch_size 必须能被 accum_steps 整除（global=" +
                    std::to_string(cfg.batch_size) + ", accum=" + std::to_string(cfg.accum_steps) +
                    "）");
        if (cfg.log_interval == 0)
            EX_FAIL("TextTrainer::create: log_interval 必须 > 0（0 会在进度打印时除零；"
                    "关闭输出请把 hooks.out 置空）");
        if (cfg.epochs < 0) EX_FAIL("TextTrainer::create: epochs 不能为负");
        if (cfg.start_epoch < 0) EX_FAIL("TextTrainer::create: start_epoch 不能为负");
        if (cfg.start_epoch > cfg.epochs) EX_FAIL("TextTrainer::create: start_epoch 超出 epochs");
        if (train.sample_count() == 0) EX_FAIL("TextTrainer::create: 训练样本集为空");
        // 模型序列长度校验（发布审查 P1-1）：窗口 seq_len 必须等于模型构建时的
        // seq_len。GPTModel::forward 用 input.rows() 解释序列长度，位置编码/
        // 因果掩码却按模型 seq_len 构建（GPU 行 gather 无越界守卫 ⇒ 越界读），
        // backward 又固定用 seq_len_ ⇒ 形状错配。spec 只在 spec 工厂/加载路径
        // 上存在；手工 build_* 调用没有 spec 时无法在此校验（该缺口记入
        // v1.10.0 release note 已知限制）。
        const auto& spec = session.model().spec();
        const std::size_t model_seq_len = spec ? (spec->is_gpt()    ? spec->as<GptSpec>()->seq_len
                                                  : spec->is_rapt() ? spec->as<RaptSpec>()->seq_len
                                                                    : 0)
                                               : 0;
        if (model_seq_len > 0 && cfg.seq_len != model_seq_len)
            EX_FAIL("TextTrainer::create: 配方 seq_len 与模型 spec.seq_len 不一致（" +
                    std::to_string(cfg.seq_len) + " vs " + std::to_string(model_seq_len) +
                    "）；请让 TextTrainConfig.seq_len 与模型构建时的 seq_len 对齐");
        if (tokenizer->pad_id() != train.pad_id())
            EX_FAIL("TextTrainer::create: 样本集 pad_id 与词表不一致");
        // 空 test 子集 = 不评估（旧 CLI 语义：样本数 0 ⇒ 跳过测试评估，不终止训练）
        if (test && test->sample_count() == 0) test.reset();
        // 训练/测试必须同一窗口网格（否则 logits 形状与掩码口径不一致）
        if (test && (test->seq_len() != train.seq_len() || test->pad_id() != train.pad_id()))
            EX_FAIL("TextTrainer::create: 训练/测试样本集的窗口网格不一致"
                    "（seq_len/pad_id 必须相同）");

        // ── 配方一致性：Session 的 TrainingConfig 是优化器侧唯一真源 ───────
        // TextTrainConfig 里的重叠字段只用于"断点状态段/调度"，必须与 Session 完全
        // 一致，否则会出现"实际用 Session 的 lr、日志/断点写配方 lr"的静默错训。
        const TrainingConfig& sc = session.config();
        if (sc.optimizer != cfg.optimizer_name)
            EX_FAIL("TextTrainer::create: 优化器不一致（Session=" + sc.optimizer +
                    ", 配方=" + cfg.optimizer_name + "）；起步请用 "
                    "nn::make_text_train_config(session) 从 Session 派生配方");
        if (sc.lr != cfg.lr)
            EX_FAIL("TextTrainer::create: lr 不一致（Session=" + std::to_string(sc.lr) +
                    ", 配方=" + std::to_string(cfg.lr) + "）");
        if (sc.weight_decay != cfg.weight_decay)
            EX_FAIL("TextTrainer::create: weight_decay 不一致（Session=" +
                    std::to_string(sc.weight_decay) + ", 配方=" + std::to_string(cfg.weight_decay) +
                    "）");
        if (sc.beta1 != cfg.beta1 || sc.beta2 != cfg.beta2)
            EX_FAIL("TextTrainer::create: beta1/beta2 不一致（Session=" + std::to_string(sc.beta1) +
                    "/" + std::to_string(sc.beta2) + ", 配方=" + std::to_string(cfg.beta1) + "/" +
                    std::to_string(cfg.beta2) + "）");
        if (!same_precision_profile(sc.precision, cfg.precision))
            EX_FAIL("TextTrainer::create: precision profile 不一致"
                    "（Session 与配方必须用同一份；见 make_text_train_config）");
        if (sc.clip_grad_norm != cfg.max_norm)
            EX_FAIL("TextTrainer::create: 梯度裁剪配置不一致（Session=" +
                    std::to_string(sc.clip_grad_norm) +
                    ", 配方 max_norm=" + std::to_string(cfg.max_norm) + "）");
        if (sc.grad_accum_steps != cfg.accum_steps)
            EX_FAIL("TextTrainer::create: 梯度累积次数不一致（Session=" +
                    std::to_string(sc.grad_accum_steps) +
                    ", 配方 accum_steps=" + std::to_string(cfg.accum_steps) + "）");

        const std::size_t steps = train.steps_per_epoch(cfg.batch_size);
        const std::size_t micro_batch_size = cfg.batch_size / cfg.accum_steps;
        if (steps == 0) EX_FAIL("TextTrainer::create: 训练步数为 0");
        if (micro_batch_size == 0) EX_FAIL("TextTrainer::create: 派生 micro_batch_size 为 0");
        if (cfg.start_step >= steps)
            EX_FAIL("TextTrainer::create: start_step 超出每 epoch 步数（" +
                    std::to_string(cfg.start_step) + " >= " + std::to_string(steps) + "）");

        // 数据身份：调用方已算好的字段优先（CLI 已为断点门禁算过一次 sha256，
        // 这里不重复哈希大文件）；未给的由样本集合补齐。
        // `defer_dataset_sha256` = 大集启动优化：先后留空，等到首次写断点状态时
        // 由 `ensure_dataset_sha256()` 取（可能来自调用方给的 provider/后台线程）。
        DatasetIdentity id = cfg.identity;
        if (id.path.empty()) id.path = train.path();
        if (id.sha256.empty() && !cfg.defer_dataset_sha256)
        {
            EX_TRY_MSG(sha_r, "计算数据集身份失败", sha256_file_hex(id.path));
            id.sha256 = std::move(*sha_r);
        }
        id.num_tokens = train.token_count();
        id.num_docs = train.doc_count();
        id.num_samples = train.sample_count();
        id.steps_per_epoch = steps;
        id.loss_scope = train.loss_scope();

        // 新训练只采种一次，配置、数据源与每次断点状态共用该实际种子。
        if (cfg.shuffle_seed == 0)
        {
            std::random_device rd;
            const auto hi = static_cast<std::uint64_t>(rd());
            const auto lo = static_cast<std::uint64_t>(rd());
            cfg.shuffle_seed = (hi << 32) | lo;
            if (cfg.shuffle_seed == 0) cfg.shuffle_seed = 1;
        }
        return TextTrainer(std::move(session), std::move(train), std::move(test),
                           std::move(tokenizer), std::move(cfg), std::move(hooks), std::move(id),
                           steps, micro_batch_size);
    }

    // 断点状态的权威装配（计数器 = "下一步的位置"，epoch 边界归一化）。
    // `optimizer_step` 取优化器权威 t（`state_step()`），**不是**会话镜像
    // `step_count()`：CLI 续训只恢复优化器、不同步会话计数，用镜像会让
    // 「续训 → 再存档」把 t 退化为本段步数（issue #42）。
    [[nodiscard]] TextTrainState make_train_state(std::size_t epoch, std::size_t step_done,
                                                  Scalar current_lr) const
    {
        return make_text_train_state(cfg_, identity_, steps_per_epoch_, epoch, step_done,
                                     current_lr, session_.optimizer().state_step());
    }

    // 显存阶段标记（探针；未装钩子时为空操作）
    void mem_mark(const char* tag) const
    {
        if (hooks_.on_phase) hooks_.on_phase(tag);
    }

    // ── 一次 fit 的可变运行态：取批 / micro 切分 / loss 回读 / epoch 汇总 ────
    // "不变"侧（循环、lr 接线、断点节奏、报告聚合）在 RunDriver；本结构承载文本域
    // 自己的任务语义：global batch 的 micro 切分、sparse-CE 单步、非阻塞 loss
    // 回读、epoch 汇总与测试评估。RunHooks 三个钩子直接转调本结构的方法。
    struct FitState
    {
        FitState(TextTrainer& owner, IndexedBatchSource& source, std::ostream& out,
                 std::ostream& err);

        TextTrainer& owner;
        IndexedBatchSource& source;
        std::ostream& out;
        std::ostream& err;
        ComputeEngine& engine;
        Model& model;
        std::size_t vocab_size;
        std::size_t loss_slots;
        std::deque<PendingLoss> pending_loss;
        std::size_t loss_slot_next = 0;
        Scalar total_weighted = 0;   // Σ(loss × 有效 token)
        std::size_t total_valid = 0;
        std::size_t cur_epoch = static_cast<std::size_t>(-1);
        std::chrono::steady_clock::time_point epoch_t0;
        Scalar cur_epoch_lr = 0;
        bool saw_final_step = false;
        TextSampleBatch batch;   // 可复用的装配缓冲（测试评估用）
        // 异步预取（docs/internal/39 §6）：后台装配未来步的 micro-batch。
        // 由 fit() 创建；`prefetch_epoch` 记录当前已交给它的 epoch（换 epoch 时重设顺序）。
        std::unique_ptr<TextBatchPrefetcher> prefetcher;
        std::size_t prefetch_epoch = static_cast<std::size_t>(-1);

        // 单 micro 的结果（public：run_micro 的出参类型，供 out-of-line 定义声明用）
        struct MicroResult
        {
            bool aborted = false;   // 探针要求中止本次 update
            bool updated = false;   // 本 micro 完成了参数更新（该 update 结束）
        };

        // ── RunHooks 三个钩子的落地 ──────────────────────────────────────
        [[nodiscard]] exstl::Result<UpdateOutcome> do_update(const UpdateRequest& req);
        [[nodiscard]] exstl::Result<void> on_epoch_end(std::size_t epoch);
        [[nodiscard]] exstl::Result<void> on_checkpoint(const TrainCounters& counters);
        [[nodiscard]] exstl::Result<void> drain_loss();
        // 单个 micro-batch：上传 → train_step（sparse-CE）→ 记账。
        // micro_index/micro_count 决定 force_update 与剖析相位。
        [[nodiscard]] exstl::Result<MicroResult>
        run_micro(const UpdateRequest& req, const TextSampleBatch& mb, std::size_t micro_index,
                  std::size_t micro_count, const UpdateProgram* plan,
                  std::size_t normalization_units, prof::Phase& phase);

    private:
        void reset_epoch(std::size_t epoch);
        // 提交一次非阻塞 loss 回读（设备侧槽位；host 不等 GPU）。
        [[nodiscard]] exstl::Result<void> record_loss(const TrainingStepReport& report,
                                                      std::size_t step);
        [[nodiscard]] exstl::Result<void> harvest_loss();
        [[nodiscard]] exstl::Result<void> evaluate_test();
    };

    TrainingSession session_;
    struct Bucket
    {
        std::size_t width;
        UpdateProgram plan;
    };
    std::vector<Bucket> programs_;
    const UpdateProgram* program_for_(const TextSampleBatch& mb) const
    {
        if (mb.seq_len != cfg_.seq_len || mb.doc_ids.size() != mb.batch * mb.seq_len)
            return nullptr;
        for (const auto& bucket : programs_)
            if (bucket.width == mb.batch) return &bucket.plan;
        return nullptr;
    }

    std::size_t replayed_updates_ = 0;
    TextSampleSet train_;
    std::optional<TextSampleSet> test_;
    std::unique_ptr<Tokenizer> tokenizer_;
    CrossEntropyLoss ce_loss_;
    TextTrainConfig cfg_;
    TextTrainerHooks hooks_;
    DatasetIdentity identity_;
    std::size_t steps_per_epoch_ = 0;
    std::size_t micro_batch_size_ = 0;
    TextTrainState train_state_;
};

// ══════════════════════════════════════════════════════════════════════════
//  TextTrainer::FitState —— 文本域的任务语义（取批 / 切分 / 单步 / 汇总 / 评估）
// ══════════════════════════════════════════════════════════════════════════
inline TextTrainer::FitState::FitState(TextTrainer& trainer, IndexedBatchSource& src,
                                       std::ostream& out_stream, std::ostream& err_stream)
    : owner(trainer), source(src), out(out_stream), err(err_stream),
      engine(trainer.session_.engine()), model(trainer.session_.model()),
      vocab_size(trainer.tokenizer_->vocab_size()),
      loss_slots(std::max<std::size_t>(trainer.session_.engine().scalar_readback_slots(), 1)),
      cur_epoch_lr(trainer.cfg_.lr)
{
}

// epoch 切换 ⇒ 重置本 epoch 的回读/统计状态（旧 fit 的 epoch 局部量）
inline void TextTrainer::FitState::reset_epoch(std::size_t epoch)
{
    pending_loss.clear();
    loss_slot_next = 0;
    total_weighted = 0;
    total_valid = 0;
    cur_epoch = epoch;
    epoch_t0 = std::chrono::steady_clock::now();
}

inline exstl::Result<void> TextTrainer::FitState::harvest_loss()
{
    while (!pending_loss.empty())
    {
        Scalar sum = Scalar{0};
        EX_TRY(pr, engine.poll_scalar_readback(pending_loss.front().slot, sum));
        if (!*pr) break;   // 未就绪：留待下次（不阻塞）
        PendingLoss pl = std::move(pending_loss.front());
        pending_loss.pop_front();
        const Scalar loss = -sum * pl.inv_num_valid;
        total_weighted += loss * static_cast<Scalar>(pl.valid);
        total_valid += pl.valid;
        if ((pl.step + 1) % owner.cfg_.log_interval == 0 || pl.step + 1 == owner.steps_per_epoch_)
        {
            out << "\r  Epoch " << cur_epoch + 1 << "/" << owner.cfg_.epochs << "  step "
                << pl.step + 1 << "/" << owner.steps_per_epoch_ << "  loss: " << std::fixed
                << std::setprecision(4) << loss << "   " << std::flush;
        }
    }
    return {};
}

inline exstl::Result<void> TextTrainer::FitState::drain_loss()
{
    while (!pending_loss.empty())
    {
        EX_TRY_CHECK(harvest_loss());
        if (pending_loss.empty()) break;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return {};
}

// 提交一次 loss 回读：cast 到 F32 → 占用设备槽位 → 入队（回读就绪前张量不释放）。
inline exstl::Result<void> TextTrainer::FitState::record_loss(const TrainingStepReport& report,
                                                              std::size_t step)
{
    EX_TRY_MSG(hv0, "harvest_loss failed", harvest_loss());
    if (pending_loss.size() >= loss_slots) { EX_TRY_MSG(hv1, "drain_loss failed", drain_loss()); }
    if (!report.loss_sum.valid() || report.loss_units == 0)
        EX_FAIL("TextTrainer::fit: update 完成但 loss_sum/loss_units 缺失");
    EX_TRY_MSG(loss_sum_f32_r, "loss 回读 cast 失败", engine.cast(report.loss_sum, Precision::F32));

    PendingLoss pl;
    pl.slot = loss_slot_next;
    pl.step = step;
    pl.valid = report.loss_units;
    pl.inv_num_valid = Scalar{1} / static_cast<Scalar>(report.loss_units);
    pl.keepalive = std::move(*loss_sum_f32_r);
    EX_TRY_MSG(sr, "submit_scalar_readback failed",
               engine.submit_scalar_readback(pl.slot, pl.keepalive));
    loss_slot_next = (loss_slot_next + 1) % loss_slots;
    pending_loss.push_back(std::move(pl));
    return {};
}

// 一个 micro-batch：Matrix→Tensor（录制前）→ sparse-CE train_step → 记账。
// 装配（含取数与掩码）已由 TextBatchPrefetcher 在后台线程完成，本函数只上传与训练。
// 只有完成参数更新的那个 micro 才提交 loss 回读（其余 micro 仍在累积梯度）。
inline exstl::Result<TextTrainer::FitState::MicroResult> TextTrainer::FitState::run_micro(
    const UpdateRequest& req, const TextSampleBatch& mb, std::size_t micro_index,
    std::size_t micro_count, const UpdateProgram* plan,
    std::size_t normalization_units, prof::Phase& phase)
{
    model.set_doc_ids(mb.doc_ids);
    if (owner.hooks_.on_batch_ready) owner.hooks_.on_batch_ready(owner.session_, mb, req.step);

    // Matrix → Tensor 必须在 Session 开始录制之前完成。
    EX_TRY_MSG(x_tensor_r, "\nfrom_matrix(x_tokens) failed", engine.from_matrix(mb.input));
    owner.mem_mark("micro/ready");

    TrainingStepOptions options;
    options.lr = req.lr;
    options.clip_grad_norm = owner.cfg_.max_norm;
    options.normalization_units = normalization_units;
    // max_steps 限制的是 optimizer update 数，而不是 micro-batch 数。
    // 即使是本次运行最后一步，也必须消费完本次 global batch；仅末 micro 收尾。
    options.force_update = (micro_index + 1 == micro_count);
    if (owner.hooks_.on_probe_check)
    {
        options.before_update = [this, &req]() -> exstl::Result<bool>
        { return owner.hooks_.on_probe_check(owner.session_, req.step); };
    }
    if (owner.hooks_.on_update)
    {
        options.after_update = [this, &req]() -> exstl::Result<void>
        {
            owner.hooks_.on_update(owner.session_, req.epoch, req.step, req.lr);
            return {};
        };
    }

    phase.start(micro_index == 0 ? "forward" : "micro");
    const std::size_t vocab = vocab_size;
    const bool replay = plan && plan->accepts_text_batch(*x_tensor_r, mb.doc_ids.size(), vocab);
    auto run = [&]() -> exstl::Result<TrainingStepReport>
    {
        if (replay)
        {
            const Tensor no_dense_labels;
            const UpdateProgram::Batch batch{*x_tensor_r, mb.doc_ids, mb.flat_targets, mb.flat_mask,
                                             no_dense_labels};
            return owner.session_.train_program_step(*plan, batch, std::move(options));
        }
        auto eager = [&](Model& step_model, ComputeEngine& step_engine,
                         const TextSampleBatch& micro_batch) -> exstl::Result<TrainingStepOutput>
        {
            auto logits_r = step_model.forward(*x_tensor_r);
            EX_TRY_CHECK(logits_r);
            Tensor logits = std::move(*logits_r);
            if (logits.rows() != vocab)
                EX_FAIL("TextTrainer::fit: 模型 logits 行数（" +
                        std::to_string(logits.rows()) + "）≠ 数据集词表大小（" +
                        std::to_string(vocab) + "）；模型与数据集词表不匹配");

            auto mask_span = std::span<const Scalar>(micro_batch.flat_mask);
            std::size_t loss_units = 0;
            EX_TRY_MSG(loss_sum_r, "损失前向（稀疏 CE）失败",
                       owner.ce_loss_.forward_sparse_sum(step_engine, logits,
                                                         micro_batch.flat_targets,
                                                         mask_span, vocab, loss_units,
                                                         /*grad_reuse=*/&logits));
            EX_TRY(grad_r, owner.ce_loss_.backward());
            TrainingStepOutput out;
            out.grad = std::move(*grad_r);
            out.gradient_units = loss_units;
            out.loss_sum = std::move(*loss_sum_r);
            out.loss_units = loss_units;
            return out;
        };
        return owner.session_.train_step(mb, std::move(options), eager);
    };
    EX_TRY_MSG(step_r, "TextTrainer: training step failed", run());
    if (replay && step_r->parameters_updated) ++owner.replayed_updates_;
    owner.mem_mark("micro/backward");
    EX_TRY_MSG(rel_r, "\n显存回收失败", engine.release_idle_pool_blocks());

    MicroResult res;
    if (step_r->aborted)
    {
        res.aborted = true;
        return res;
    }
    if (!step_r->parameters_updated) return res;
    EX_TRY_CHECK(record_loss(*step_r, req.step));
    res.updated = true;
    return res;
}

inline exstl::Result<UpdateOutcome> TextTrainer::FitState::do_update(const UpdateRequest& req)
{
    if (req.epoch != cur_epoch) reset_epoch(req.epoch);
    cur_epoch_lr = req.lr;

    // ── 取一个理论 global batch（末批可能不满）──────────────────────────────
    EX_TRY_MSG(at_r, "取 global batch 元数据失败", source.next(req.step));
    const std::size_t global_bs = at_r->samples;
    const std::size_t normalization_units = at_r->units;
    if (normalization_units == 0)
        EX_FAIL("TextTrainer::fit: 当前 global batch 没有任何有效 loss token");

    UpdateOutcome outcome;
    outcome.samples = global_bs;

    // ── 异步预取：换 epoch ⇒ 把新顺序交给预取器；然后取本步已装配好的 micro ──
    if (!prefetcher)
        EX_FAIL("TextTrainer::fit: 预取器未创建（fit 内部错误）");
    if (req.epoch != prefetch_epoch)
    {
        prefetcher->restart_epoch(source.order(), req.step);
        prefetch_epoch = req.epoch;
    }
    EX_TRY_MSG(ps_r, "预取 micro-batch 失败", prefetcher->acquire(req.step));
    const PreparedStep& ps = **ps_r;
    const std::size_t micro_count = ps.micros.size();

    NN_PROF_SCOPE("step");
    prof::Phase phase;
    phase.start("data");

    // Decide before the first gradient write, including a mixed full/short tail.
    const bool replay = !owner.programs_.empty() &&
        std::all_of(ps.micros.begin(), ps.micros.end(),
                    [&](const auto& mb) { return owner.program_for_(mb) != nullptr; });
    bool updated = false;
    for (std::size_t micro = 0; micro < micro_count; ++micro)
    {
        EX_TRY(mr, run_micro(req, ps.micros[micro], micro, micro_count,
                             replay ? owner.program_for_(ps.micros[micro]) : nullptr,
                             normalization_units, phase));
        if (mr->aborted)
        {
            outcome.aborted = true;
            outcome.parameters_updated = false;
            return outcome;
        }
        if (!mr->updated) continue;
        if (micro + 1 != micro_count)
            EX_FAIL("TextTrainer::fit: global batch 尚未消费完即更新参数");
        updated = true;
    }
    if (!updated) EX_FAIL("TextTrainer::fit: global batch 结束时未完成参数更新");

    EX_TRY_MSG(hv, "harvest_loss failed", harvest_loss());
    if (req.is_final_step) saw_final_step = true;
    outcome.parameters_updated = true;
    return outcome;
}

// ── epoch 收尾：drain + 汇总打印 + 测试评估（文案/顺序与旧 fit 一致）────────
inline exstl::Result<void> TextTrainer::FitState::on_epoch_end(std::size_t epoch)
{
    // 读完最后几步尚未取回的 loss
    EX_TRY_MSG(ep_drain, "loss drain failed", drain_loss());

    const auto ep_end = std::chrono::steady_clock::now();
    const Scalar ep_sec = std::chrono::duration<Scalar>(ep_end - epoch_t0).count();
    const Scalar avg_loss =
        (total_valid > 0) ? total_weighted / static_cast<Scalar>(total_valid) : Scalar{0};

    out << "\r  Epoch " << epoch + 1 << "/" << owner.cfg_.epochs << "  lr=" << std::scientific
        << std::setprecision(4) << cur_epoch_lr << "  avg_loss=" << std::fixed
        << std::setprecision(4) << avg_loss << "  time=" << std::setprecision(1) << ep_sec << "s";

    // 测试集评估（可选；与训练一致的滑动窗口 + doc 感知掩码）
    if (owner.test_) EX_TRY_CHECK(evaluate_test());

    out << std::endl;
    return {};
}

// 测试评估。语义：评估失败**不中止训练**（打印到 err 后放弃本轮剩余 test batch，
// 训练继续并照常保存模型）——因此本函数只在装配/前向彻底失败时提前返回成功。
inline exstl::Result<void> TextTrainer::FitState::evaluate_test()
{
    const TextSampleSet& test = *owner.test_;
    Scalar test_total_weighted = 0.0;
    std::size_t test_total_valid = 0;
    const std::size_t test_bs = std::min(owner.micro_batch_size_, test.sample_count());
    const std::size_t test_steps = (test.sample_count() + test_bs - 1) / test_bs;

    for (std::size_t tstep = 0; tstep < test_steps; ++tstep)
    {
        const std::size_t toffset = tstep * test_bs;
        const std::size_t this_bs = std::min(test_bs, test.sample_count() - toffset);
        // 测试集按样本顺序逐批评估（不沿用训练顺序）
        std::vector<std::size_t> test_indices(this_bs);
        for (std::size_t i = 0; i < this_bs; ++i)
            test_indices[i] = toffset + i;
        if (const auto br = test.make_batch(std::span<const std::size_t>(test_indices), batch); !br)
        {
            err << "  测试装配 batch 失败: " << br.error().message << '\n';
            break;
        }
        model.set_doc_ids(batch.doc_ids);

        auto tx_r = engine.from_matrix(batch.input);
        if (!tx_r)
        {
            err << "  测试 from_matrix 失败: " << tx_r.error().message << '\n';
            break;
        }
        auto tb_r = engine.begin_batch();
        if (!tb_r)
        {
            err << "  测试 begin_batch 失败: " << tb_r.error().message << '\n';
            break;
        }
        auto tf_r = model.forward(*tx_r);
        if (!tf_r)
        {
            err << "  测试前向传播出错: " << tf_r.error().message << '\n';
            (void)engine.end_batch();
            break;
        }
        auto tlogits = std::move(*tf_r);
        auto tmask = std::span<const Scalar>(batch.flat_mask);
        auto tl_r =
            owner.ce_loss_.forward_sparse(engine, tlogits, batch.flat_targets, tmask, vocab_size);
        if (!tl_r)
        {
            err << "  测试评估出错: " << tl_r.error().message << '\n';
            (void)engine.end_batch();
            break;
        }
        auto te_r = engine.end_batch();
        if (!te_r)
        {
            err << "  测试 end_batch 失败: " << te_r.error().message << '\n';
            break;
        }

        const Scalar batch_loss = *tl_r;
        test_total_weighted += batch_loss * static_cast<Scalar>(batch.valid_tokens);
        test_total_valid += batch.valid_tokens;
    }

    const Scalar test_avg_loss = (test_total_valid > 0)
                                     ? test_total_weighted / static_cast<Scalar>(test_total_valid)
                                     : Scalar{0};
    out << "  test_loss=" << std::fixed << std::setprecision(4) << test_avg_loss;
    return {};
}

// ── 数据集身份：懒补齐（defer_dataset_sha256 的唯一落点）────────────────────
inline exstl::Result<void> TextTrainer::ensure_dataset_sha256()
{
    if (!identity_.sha256.empty()) return {};
    EX_TRY_MSG(sha_r, "计算数据集身份失败",
               cfg_.dataset_sha256_provider ? cfg_.dataset_sha256_provider()
                                            : sha256_file_hex(identity_.path));
    identity_.sha256 = std::move(*sha_r);
    train_state_.dataset.sha256 = identity_.sha256;
    return {};
}

// ── 断点：状态装配（"何时/是什么"由骨架决定；路径与格式由调用方落地）────────
inline exstl::Result<void> TextTrainer::FitState::on_checkpoint(const TrainCounters& c)
{
    // 延后计算的身份在写状态段之前必须就位（否则断点缺内容身份，续训门禁失效）
    EX_TRY_CHECK(owner.ensure_dataset_sha256());
    // 权威装配走 make_train_state（配方 + 数据集身份 + 优化器 t 全量重建）
    owner.train_state_ =
        owner.make_train_state(c.epoch, c.step_in_epoch, static_cast<Scalar>(c.lr));
    if (owner.hooks_.on_checkpoint)
    {
        const TextCheckpointRequest req{owner.session_, owner.train_state_};
        if (const auto r = owner.hooks_.on_checkpoint(req); !r) return r;
    }
    return {};
}

// ══════════════════════════════════════════════════════════════════════════
//  fit —— epoch × step 训练循环
// ══════════════════════════════════════════════════════════════════════════
inline exstl::Result<TextTrainReport> TextTrainer::fit()
{
    // ── 分层（RFC 32 阶段 C dogfood）────────────────────────────────────
    // 本函数只做接线：建数据源 → 建 FitState（文本域的"可变"侧）→ 把它的方法装进
    // RunHooks → 交给 RunDriver 跑循环 → 收尾。取批/micro 切分/sparse-CE 单步/
    // loss 回读/epoch 汇总/测试评估/断点装配都在 TextTrainer::FitState 的方法里。
    // "不变"侧（epoch×step 循环、lr 双级接线、断点节奏、--max-steps/
    // --stop-after-epoch、续训 rewind、报告聚合）全部由 nn::RunDriver 保证。
    std::ostream& out = (hooks_.out != nullptr) ? *hooks_.out : std::cout;
    std::ostream& err = (hooks_.err != nullptr) ? *hooks_.err : std::cerr;

    // ── 测试子集概况（启动打印，文案/顺序不变）─────────────────────────
    if (test_)
    {
        if (test_->loss_scope() == "assistant")
        {
            EX_TRY_MSG(t_asst, "统计测试集 assistant 掩码失败", test_->masked_token_count());
            out << "测试集 assistant 掩码: " << *t_asst << " / " << test_->token_count()
                << " tokens 参与评估\n";
        }
        out << "测试集: " << test_->doc_count() << " docs  样本数: " << test_->sample_count()
            << "  tokens: " << test_->token_count() << std::endl;
    }

    // 优化器侧真源是 Session；create 已校验 cfg.lr 与之一致。这里再显式设一次，
    // 保证"日志/断点配方里的 lr"和优化器实际 lr 从第一步起就同源。
    session_.set_lr(cfg_.lr);

    // ── 数据源：样本表 + 每 epoch 版本化确定 shuffle（见 IndexedBatchSource）──
    // 装配回调只产出归一化单位（有效 token）；真正的 batch 装配在 do_update
    // 里按 micro 子跨度做（global batch 的 micro 切分是文本域语义）。
    EX_TRY(source_r, IndexedBatchSource::create(
                         train_.sample_count(), cfg_.batch_size, cfg_.shuffle_seed,
                         [this](std::span<const std::size_t> ix)
                             -> exstl::Result<std::pair<std::any, std::size_t>>
                         {
                             EX_TRY_MSG(u, "统计 global batch 有效 token 数失败",
                                        train_.valid_target_count(ix));
                             return std::make_pair(std::any{}, static_cast<std::size_t>(*u));
                         }));

    FitState fstate{*this, *source_r, out, err};
    // 异步预取（docs/internal/39 §6）：装配（取数 + 掩码 + doc_ids）放到后台线程，
    // 训练线程的取数等待趋 0。`prefetch_lookahead = 0` ⇒ 退化为每步同步装配。
    fstate.prefetcher = std::make_unique<TextBatchPrefetcher>(
        train_, cfg_.batch_size, micro_batch_size_, cfg_.prefetch_lookahead);

    // ── RunDriver 配置（"不变"侧全部交骨架）──────────────────────────────
    RunDriverConfig rcfg;
    rcfg.epochs = cfg_.epochs;
    rcfg.max_steps = cfg_.max_steps;
    rcfg.lr_schedule = cfg_.lr_schedule;
    rcfg.lr = cfg_.lr;
    rcfg.min_lr = cfg_.min_lr;
    rcfg.warmup_epochs = cfg_.warmup_epochs;
    rcfg.warmup_steps = cfg_.warmup_steps;
    rcfg.lr_per_epoch = cfg_.lr_per_epoch;
    rcfg.save_interval = cfg_.save_interval;
    // 旧语义：断点仅由 save_interval 触发（含每 epoch 末步），save_interval=0
    // 时不写断点 ⇒ 骨架的"epoch 边界节奏"对文本域关闭。
    rcfg.enable_checkpoint = cfg_.save_interval > 0;
    rcfg.enable_metrics = true;
    rcfg.enable_eval = true;   // 评估钩子不注入：文本评估在 on_epoch_end 内，
                               // 保持"汇总在前、test_loss 在后"的旧打印顺序

    EX_TRY(driver_r,
           RunDriver::create(session_, *source_r, std::make_unique<TextTrainState>(train_state_),
                             std::move(rcfg)));
    RunDriver& driver = *driver_r;

    RunHooks run_hooks;
    run_hooks.do_update = [&fstate](TrainingSession&, const UpdateRequest& req)
    { return fstate.do_update(req); };
    run_hooks.on_epoch_end = [&fstate](const RunReport&, std::size_t epoch)
    { return fstate.on_epoch_end(epoch); };
    run_hooks.on_checkpoint = [&fstate](TrainingSession&, const TrainState& st)
    { return fstate.on_checkpoint(st.counters); };
    driver.set_hooks(std::move(run_hooks));

    EX_TRY_MSG(rep_r, "RunDriver::fit 失败", driver.fit());
    const RunReport& rep = *rep_r;

    // ── 停止收尾：drain 残余 loss + --max-steps 文案（中止不 drain，与旧
    // 早退一致；正常路径 epoch 末已 drain，这里为空操作）────────────────────
    if (rep.abort_code == 0)
    {
        EX_TRY_MSG(ep_drain, "loss drain failed", fstate.drain_loss());
        if (fstate.saw_final_step)
            out << "\n已达 --max-steps=" << cfg_.max_steps << "（本进程执行 " << rep.steps_executed
                << " 步），提前结束训练\n";
    }

    // Run state = "下一步位置"：正常跑完所有 epoch ⇒ (epochs, 0)；
    // --max-steps 提前停 ⇒ 真实停止位置，绝不谎报完成。
    // 中止（abort_code=9）不动 train_state_（与旧早退一致）。
    if (rep.abort_code == 0)
    {
        const std::size_t fe = (cfg_.epochs > 0) ? rep.final_epoch : 0;
        const std::size_t fs = (cfg_.epochs > 0) ? rep.final_step_in_epoch : 0;
        train_state_ = make_train_state(fe, fs, rep.final_lr);
    }

    TextTrainReport report;
    report.seconds = (rep.abort_code == 0) ? rep.seconds : Scalar{0};    report.elapsed_ns = (rep.abort_code == 0) ? rep.elapsed_ns : 0;
    report.steps_executed = rep.steps_executed;
    report.samples_executed = rep.samples_executed;
    report.ckpt_failures = rep.ckpt_failures;
    report.abort_code = rep.abort_code;
    report.final_lr = rep.final_lr;
    if (rep.abort_code == 0)
    {
        report.final_epoch = static_cast<std::size_t>(train_state_.counters.epoch);
        report.final_step_in_epoch = static_cast<std::size_t>(train_state_.counters.step_in_epoch);
    }
    else
    {
        report.final_epoch = rep.final_epoch;
        report.final_step_in_epoch = rep.final_step_in_epoch;
    }
    if (fstate.prefetcher)
    {
        const auto pf = fstate.prefetcher->stats();
        report.prefetch_wait_ns = pf.wait_ns;
        report.prefetch_stalls = static_cast<std::size_t>(pf.stalls);
    }
    hooks_ = {};   // hooks 的契约 = 只活到 fit 返回（见 set_hooks 注释）
    return report;
}

} // namespace nn
