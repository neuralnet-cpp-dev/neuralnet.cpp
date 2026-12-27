// ── dataset_samples.hpp — 训练样本视图：Dataset → 样本（窗口）→ batch ───────
//
// P2b 的"样本概念"（docs/internal/29 §8、docs/internal/19 §0 裁决 #2/#3）：
//   · **存储单位 = doc**（`.nndataset` 里的一行文本）；
//   · **训练单位 = sample**（一个 seq_len 的滑动窗口，可能跨 doc 边界）；
//   · **step = ceil(sample_count / batch_size)** —— 派生量，不是数据集概念。
//
// 本头把"拼流 → 切窗 → 填充/PAD → 移位目标 → 掩码 → doc_ids → batch-major
// 扁平化"全部收在一处，训练驱动（TextTrainer）与测试共用同一实现，避免各入口
// 各抄一遍数据装配（旧 text_train 的 window_offsets + 手工填充块）。
//
// 取数走后端视图（docs/internal/39-dataset-streaming.md §5.2）：
//   · `TextCorpusMode::Mapped`（默认）= 只读映射直读，打开 O(1)、不整段物化；
//   · `TextCorpusMode::Materialized` = 整段物化（对拍参考实现 / 小数据 / 诊断）。
// 两种后端共用下面**唯一一份**装配逻辑，因此逐位语义只有一处实现。
//
// 逐位约定（与旧 text_train 逐字节一致，不得改）：
//   · 窗口起点 = 0, stride, 2·stride, …（stride = 0 时等于 seq_len，不重叠）；
//   · 样本内 x[t] = token_flow[offset+t]（t < valid_len），否则 pad_id；
//     目标 y[t] = token_flow[offset+t+1]（t+1 < valid_len），否则 pad_id；
//   · 位置参与 loss ⇔ t+1 < valid_len 且生成期 loss_mask[offset+t+1] ≠ 0；
//   · doc_ids 的 PAD 位置填 0（0 = "未知/填充"，块对角掩码据此隔离）；
//   · batch 内列序 = 样本下标顺序；扁平数组是 **batch-major**：i = b·seq_len + t
//     （与 GPT logits 列序一致；position-major 只用于宿主矩阵的行列寻址）。
//
// 线程安全（docs/internal/39 §6）：`TextSampleSet` 的查询方法都是 const 且
// **只经视图读语料**（视图只读无状态）⇒ 可被预取线程与训练线程并发调用；
// 每个线程各自持有取数缓冲（`detail::text_range_scratch`，thread_local）。
// ─────────────────────────────────────────────────────────────────────────

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "algebra_matrix.hpp"   // nn::Matrix（I/O 层允许；窗口装配是数据 I/O）
#include <exstl/assert.hpp>      // EX_ASSERT_ALWAYS（样本下标前置条件）
#include <neuralnet.cpp/core_config.hpp>      // nn::Scalar
#include <exstl/errors.hpp>      // exstl::Result / EX_FAIL / EX_TRY
#include <neuralnet.cpp/dataset.hpp>          // nn::Dataset / DatasetSubset / TextCorpusMode

namespace nn
{
// kvrec 实体（扁平 submodule）——裸名解析
using kvrec::KeyValueRecord;


// 窗口化策略（训练策略，留在数据装配层；不进入 `.nndataset` 文件格式）。
struct TextWindowConfig
{
    std::size_t seq_len = 0;   // 每个样本的 token 数（= 模型序列长度）
    std::size_t stride = 0;    // 窗口步长；0 = seq_len（不重叠）
    std::size_t pad_id = 0;    // 末窗不足 seq_len 时的填充 token id
};

namespace detail
{
// 每线程一份的取数缓冲：窗口装配不做逐次分配，也不跨线程共享（预取线程安全）
[[nodiscard]] inline TextRangeBuffer& text_range_scratch()
{
    static thread_local TextRangeBuffer buf;
    return buf;
}
}  // namespace detail

// 一个训练样本 = 一个窗口的**拥有型**快照（检查/调试用；不引用语料）。
// `loss_mask[i]` 是该 token 作为**目标位置**是否参与 loss 的最终样本语义。
struct TextWindow
{
    std::size_t index = 0;                   // 样本序号（0-based）
    std::size_t offset = 0;                  // 在语料 token 流中的起点
    std::size_t valid_len = 0;               // 有效 token 数（<= seq_len；末窗可能更短）
    std::vector<std::size_t> tokens;         // 长度 = valid_len
    std::vector<std::size_t> doc_ids;        // 长度 = valid_len（doc 序号 + 1）
    std::vector<unsigned char> loss_mask;    // 长度 = valid_len
};

// 一个 batch 的宿主侧装配结果（`engine.from_matrix(input)` 由训练驱动完成）。
struct TextSampleBatch
{
    Matrix input;                           // (seq_len, batch)：每列一个样本的输入
    std::vector<std::size_t> flat_targets;  // batch-major：i = b·seq_len + t
    std::vector<Scalar> flat_mask;          // batch-major：1 = 该位置参与 loss
    std::vector<std::size_t> doc_ids;       // batch-major：0 = PAD/未知
    std::size_t batch = 0;
    std::size_t seq_len = 0;
    std::size_t valid_tokens = 0;           // Σ 参与 loss 的位置数（梯度归一化用）
};

// ══════════════════════════════════════════════════════════════════════════
//  TextSampleSet — 一个子集的窗口样本集合（只读；数据集样本概念的载体）
// ══════════════════════════════════════════════════════════════════════════
class TextSampleSet
{
public:
    // 从数据集子集切窗。失败语义：seq_len=0 / 无 test 子集 → Result 错误；
    // 空子集允许存在（sample_count=0，训练集为空由 TextTrainer fail-fast，
    // 测试集为空 = 跳过评估，与旧 CLI 语义一致）。
    [[nodiscard]] static exstl::Result<TextSampleSet>
    create(const Dataset& dataset, DatasetSubset subset, TextWindowConfig cfg,
           TextCorpusMode mode = TextCorpusMode::Mapped)
    {
        if (cfg.seq_len == 0) EX_FAIL("TextSampleSet::create: seq_len 必须 > 0（窗口 = 训练样本）");
        if (dataset.info().kind != DatasetKind::Text)
            EX_FAIL("TextSampleSet::create: 只支持 text 数据集");

        EX_TRY_MSG(view_r, "建立数据集取数视图失败", dataset.make_text_view(subset, mode));

        TextSampleSet out;
        out.cfg_ = cfg;
        out.info_ = dataset.info();
        out.subset_ = subset;
        out.path_ = dataset.path();
        out.vocab_ = dataset.vocab_kvrec();
        out.view_ = std::move(*view_r);
        out.stride_ = (cfg.stride == 0) ? cfg.seq_len : cfg.stride;
        return out;
    }

    // 持有取数视图（映射或物化语料）：禁止拷贝，只允许移动。
    TextSampleSet() = default;
    TextSampleSet(TextSampleSet&&) noexcept = default;
    TextSampleSet& operator=(TextSampleSet&&) noexcept = default;
    TextSampleSet(const TextSampleSet&) = delete;
    TextSampleSet& operator=(const TextSampleSet&) = delete;
    ~TextSampleSet() = default;

    // ── 样本概念 ────────────────────────────────────────────────────────
    // 起点必须至少留两个 token（输入 + 真实移位目标）。
    // 样本数 = ceil((token 数 - 1) / stride)，不扫描 loss mask/不物化偏移表。
    [[nodiscard]] std::size_t sample_count() const noexcept
    {
        const std::size_t total = token_count();
        if (total < 2 || cfg_.seq_len < 2 || stride_ == 0) return 0;
        return 1 + (total - 2) / stride_;
    }

    // optimizer update 数 = ceil(样本数 / global_batch_size)（派生量）。
    [[nodiscard]] std::size_t steps_per_epoch(std::size_t global_batch_size) const noexcept
    {
        if (global_batch_size == 0) return 0;
        const std::size_t n = sample_count();
        return (n + global_batch_size - 1) / global_batch_size;
    }

    // 单个样本的拥有型快照（检查/调试；训练走 make_batch）
    [[nodiscard]] exstl::Result<TextWindow> sample(std::size_t index) const
    {
        EX_TRY_CHECK(require_view_());
        if (index >= sample_count())
            EX_FAIL("TextSampleSet::sample: 样本下标越界（" + std::to_string(index) + " >= " +
                    std::to_string(sample_count()) + "）");

        const std::size_t offset = index * stride_;
        const std::size_t valid_len = window_len_(offset);
        detail::TextRangeBuffer& range = detail::text_range_scratch();
        EX_TRY_CHECK(view_->read_range(offset, valid_len, range));

        TextWindow w;
        w.index = index;
        w.offset = offset;
        w.valid_len = valid_len;
        w.tokens = range.tokens;
        w.loss_mask = range.mask;
        w.doc_ids.resize(valid_len);
        for (const auto& seg : range.segs)
            for (std::size_t t = seg.begin; t < seg.end; ++t) w.doc_ids[t] = seg.doc_id;
        return w;
    }

    // 按样本下标装配一个 batch（indices 长度 = 本批实际 batch；末批可不满）。
    // 输出矩阵/数组按需 resize（复用内存）；返回本批参与 loss 的位置数。
    [[nodiscard]] exstl::Result<std::size_t> make_batch(std::span<const std::size_t> indices,
                                                        TextSampleBatch& out) const
    {
        EX_TRY_CHECK(require_view_());
        const std::size_t seq = cfg_.seq_len;
        const std::size_t bs = indices.size();
        if (out.input.rows() != seq || out.input.cols() != bs)
        {
            out.input.resize(seq, bs);
            out.seq_len = seq;
            out.batch = bs;
        }
        // 扁平数组按 seq*batch 需求 resize（与矩阵实际形状同源，防"缓存 flags 与
        // 矩阵实际形状不一致时跳过 resize"的越界写）
        if (out.flat_targets.size() != seq * bs)
        {
            out.flat_targets.resize(seq * bs);
            out.flat_mask.resize(seq * bs);
            out.doc_ids.resize(seq * bs);
        }

        const std::size_t samples = sample_count();
        detail::TextRangeBuffer& range = detail::text_range_scratch();

        std::size_t valid = 0;
        for (std::size_t b = 0; b < bs; ++b)
        {
            const std::size_t idx = indices[b];
            if (idx >= samples)
                EX_FAIL("TextSampleSet::make_batch: 样本下标越界（" + std::to_string(idx) + " >= " +
                        std::to_string(samples) + "）");
            const std::size_t offset = idx * stride_;
            const std::size_t valid_len = window_len_(offset);
            EX_TRY_CHECK(view_->read_range(offset, valid_len, range));

            const std::size_t* toks = range.tokens.data();
            const unsigned char* mask = range.mask.data();
            std::size_t seg = 0;   // doc 段游标（segs 覆盖 [0, valid_len)）

            for (std::size_t t = 0; t < seq; ++t)
            {
                const bool has_x = (t < valid_len);
                const bool has_y = (t + 1 < valid_len);
                const std::size_t x = has_x ? toks[t] : cfg_.pad_id;
                const std::size_t y = has_y ? toks[t + 1] : cfg_.pad_id;
                const bool participate = has_y && (mask[t + 1] != 0);

                out.input.set_value_unchecked(t, b, static_cast<Scalar>(x));
                const std::size_t flat = b * seq + t;   // batch-major
                out.flat_targets[flat] = y;
                out.flat_mask[flat] = participate ? Scalar{1} : Scalar{0};
                std::size_t doc_id = 0;
                if (has_x)
                {
                    while (seg + 1 < range.segs.size() && t >= range.segs[seg].end) ++seg;
                    if (seg < range.segs.size() && t >= range.segs[seg].begin &&
                        t < range.segs[seg].end)
                        doc_id = range.segs[seg].doc_id;
                }
                out.doc_ids[flat] = doc_id;
                if (participate) ++valid;
            }
        }
        out.valid_tokens = valid;
        return valid;
    }

    // 只统计目标位置的 loss 有效数，不物化 batch。
    // Global-batch 训练需要先知道整个 update 的归一化单位，再拆分 micro-batch。
    [[nodiscard]] exstl::Result<std::size_t>
    valid_target_count(std::span<const std::size_t> indices) const
    {
        EX_TRY_CHECK(require_view_());
        const std::size_t samples = sample_count();
        detail::TextRangeBuffer& range = detail::text_range_scratch();

        std::size_t valid = 0;
        for (std::size_t idx : indices)
        {
            if (idx >= samples)
                EX_FAIL("TextSampleSet::valid_target_count: 样本下标越界（" + std::to_string(idx) +
                        " >= " + std::to_string(samples) + "）");
            const std::size_t offset = idx * stride_;
            const std::size_t valid_len = window_len_(offset);
            EX_TRY_CHECK(view_->read_range(offset, valid_len, range));
            for (std::size_t t = 0; t + 1 < valid_len; ++t)
                if (range.mask[t + 1] != 0) ++valid;
        }
        return valid;
    }

    // 掩码为 1 的目标位置数（assistant 诊断/启动打印用）。
    // 分块扫描视图（Mapped 下是页缓存读，不物化整段掩码）。
    [[nodiscard]] exstl::Result<std::uint64_t> masked_token_count() const
    {
        EX_TRY_CHECK(require_view_());
        const std::uint64_t total = view_->token_count();
        constexpr std::size_t kChunk = std::size_t{1} << 16;
        detail::TextRangeBuffer& range = detail::text_range_scratch();
        std::uint64_t masked = 0;
        for (std::uint64_t pos = 0; pos < total; pos += kChunk)
        {
            const std::size_t n =
                static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, total - pos));
            EX_TRY_CHECK(view_->read_range(pos, n, range));
            for (unsigned char m : range.mask) masked += (m != 0) ? 1u : 0u;
        }
        return masked;
    }

    // ── 元数据访问（打印/身份/诊断）──────────────────────────────────────
    [[nodiscard]] DatasetSubset subset() const noexcept { return subset_; }
    [[nodiscard]] const TextWindowConfig& window() const noexcept { return cfg_; }
    [[nodiscard]] std::size_t seq_len() const noexcept { return cfg_.seq_len; }
    [[nodiscard]] std::size_t stride() const noexcept { return stride_; }
    [[nodiscard]] std::size_t pad_id() const noexcept { return cfg_.pad_id; }
    [[nodiscard]] std::size_t token_count() const noexcept
    { return view_ ? static_cast<std::size_t>(view_->token_count()) : 0; }
    [[nodiscard]] std::size_t doc_count() const noexcept
    { return subset_ == DatasetSubset::Test ? info_.test_docs : info_.num_docs; }
    [[nodiscard]] const std::string& loss_scope() const noexcept { return info_.loss_scope; }
    [[nodiscard]] const DatasetInfo& info() const noexcept { return info_; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }
    [[nodiscard]] const KeyValueRecord& vocab_kvrec() const noexcept { return vocab_; }
    [[nodiscard]] bool has_view() const noexcept { return view_ != nullptr; }

private:
    [[nodiscard]] exstl::Result<void> require_view_() const
    {
        if (!view_) EX_FAIL("TextSampleSet: 未绑定取数视图（create 未调用或对象已被移动）");
        return {};
    }

    // 窗口有效长度：min(seq_len, 剩余 token)（offset < token_count 由调用方保证）
    [[nodiscard]] std::size_t window_len_(std::size_t offset) const noexcept
    {
        const std::size_t total = token_count();
        return (offset >= total) ? 0 : std::min(cfg_.seq_len, total - offset);
    }

    std::unique_ptr<detail::TextCorpusView> view_;
    DatasetInfo info_{};
    TextWindowConfig cfg_{};
    DatasetSubset subset_ = DatasetSubset::Train;
    std::size_t stride_ = 0;
    std::string path_;
    KeyValueRecord vocab_;
};

// ══════════════════════════════════════════════════════════════════════════
//  TextBatchPrefetcher — 异步预取：让"加载等训练"（docs/internal/39 §6）
//
//  生产者线程按 epoch 顺序**提前装配**未来 lookahead 步的 micro-batch（含
//  `input` / flat_targets / flat_mask / doc_ids 全部就位，页故障也在该线程发生）；
//  训练线程只 `acquire(step)` 取走，不阻塞在取数上。
//
//  不变量：
//   · 只搬运"已定好的顺序"（`order` 由 BatchSource 的每 epoch 排列给出）⇒ 取样语义不变；
//   · 队列容量 = lookahead（默认 4 步，几十 KB），队满阻塞生产者、不占消费者；
//   · 生产者错误原样经 `acquire` 返回（不跨线程抛异常）；析构 join，幂等。
// ══════════════════════════════════════════════════════════════════════════
struct PreparedStep
{
    std::size_t step = 0;                    // epoch 内步号
    std::vector<TextSampleBatch> micros;     // 已装配好的 micro-batch（顺 barrel 序）
};

class TextBatchPrefetcher
{
public:
    struct Stats
    {
        std::uint64_t wait_ns = 0;   // 训练线程阻塞在 acquire 的累计时间
        std::uint64_t stalls = 0;    // 其中超过 1 ms 的次数（磁盘跟不上/预取未命中）
        std::uint64_t steps = 0;     // acquire 调用次数
    };

    // lookahead = 0 ⇒ 退化为同步（每步 acquire 时现装配）
    TextBatchPrefetcher(const TextSampleSet& set, std::size_t batch_size,
                        std::size_t micro_batch_size, std::size_t lookahead = 4)
        : set_(set), batch_size_(batch_size), micro_batch_size_(micro_batch_size),
          lookahead_(lookahead == 0 ? 1 : lookahead),
          sample_count_(set.sample_count()),
          steps_((batch_size == 0) ? 0 : (sample_count_ + batch_size - 1) / batch_size),
          async_(lookahead != 0)
    {
        EX_ASSERT_ALWAYS(batch_size_ != 0 && micro_batch_size_ != 0,
                         "TextBatchPrefetcher: batch_size / micro_batch_size 必须 > 0");
        if (async_) thread_ = std::thread([this] { run_(); });
    }

    TextBatchPrefetcher(const TextBatchPrefetcher&) = delete;
    TextBatchPrefetcher& operator=(const TextBatchPrefetcher&) = delete;
    ~TextBatchPrefetcher() { stop(); }

    // 切换 epoch 的取样顺序。协议：先让生产者停在步间（order_ready_=false +
    // 等 in_step_ 归零），再替换顺序并清空队列 —— 因此调用方在本函数返回后即可
    // 自由重排 order 数组（生产者只在持锁期间拷贝当前步的下标子段）。
    void restart_epoch(std::span<const std::size_t> order, std::size_t first_step = 0)
    {
        std::unique_lock lk(mu_);
        order_ready_ = false;
        cv_prod_.notify_all();
        cv_cons_.notify_all();
        cv_prod_.wait(lk, [this] { return !in_step_ || stop_; });
        queue_.clear();
        order_ = order;
        next_step_ = first_step;
        has_error_ = false;
        error_ = {};
        order_ready_ = true;
        cv_prod_.notify_all();
    }

    // 取第 step 步（epoch 内）的装配结果；阻塞到就绪。返回的 shared_ptr 由调用方
    // 持有到本步结束，生产者可继续填充后续步。
    [[nodiscard]] exstl::Result<std::shared_ptr<const PreparedStep>> acquire(std::size_t step)
    {
        if (!async_) return assemble_(step);

        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock lk(mu_);
        while (true)
        {
            if (has_error_)
                EX_FAIL("TextBatchPrefetcher::acquire: 预取装配失败（" + error_.message + "）");
            if (stop_) EX_FAIL("TextBatchPrefetcher::acquire: 预取器已停止");
            if (!queue_.empty())
            {
                if (queue_.front()->step == step) break;
                if (queue_.front()->step < step)   // 陈旧项（续训/换 epoch 后残留）
                {
                    queue_.pop_front();
                    cv_prod_.notify_all();
                    continue;
                }
            }
            if (!order_ready_)
                EX_FAIL("TextBatchPrefetcher::acquire: 未设置取样顺序（缺 restart_epoch）");
            // 生产者已跑过该步（队列里只剩更晚的步）⇒ 把它拉回 step 重产
            if (next_step_ > step)
            {
                next_step_ = step;
                queue_.clear();
                cv_prod_.notify_all();
            }
            cv_cons_.wait(lk);
        }
        auto out = queue_.front();
        queue_.pop_front();
        cv_prod_.notify_all();

        const auto wait_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                t0)
                .count());
        if (wait_ns > 1'000'000ull) ++stats_.stalls;
        stats_.wait_ns += wait_ns;
        ++stats_.steps;
        return out;
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_prod_.notify_all();
        cv_cons_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    [[nodiscard]] Stats stats() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    [[nodiscard]] std::size_t steps_per_epoch() const noexcept { return steps_; }

private:
    // 同步装配一步（lookahead=0 的退化路径）
    [[nodiscard]] exstl::Result<std::shared_ptr<const PreparedStep>> assemble_(std::size_t step)
    {
        std::vector<std::size_t> indices;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!order_ready_ && order_.empty())
                EX_FAIL("TextBatchPrefetcher: 未设置取样顺序（缺 restart_epoch）");
            indices = step_indices_(step);
        }
        return assemble_indices_(step, std::move(indices));
    }

    [[nodiscard]] std::vector<std::size_t> step_indices_(std::size_t step) const
    {
        if (step >= steps_) return {};
        const std::size_t offset = step * batch_size_;
        const std::size_t n = std::min(batch_size_, sample_count_ - offset);
        return std::vector<std::size_t>(order_.begin() + static_cast<std::ptrdiff_t>(offset),
                                        order_.begin() + static_cast<std::ptrdiff_t>(offset + n));
    }

    [[nodiscard]] exstl::Result<std::shared_ptr<const PreparedStep>>
    assemble_indices_(std::size_t step, std::vector<std::size_t> indices) const
    {
        auto ps = std::make_shared<PreparedStep>();
        ps->step = step;
        const std::size_t micro_count =
            (indices.size() + micro_batch_size_ - 1) / micro_batch_size_;
        ps->micros.resize(micro_count);
        for (std::size_t m = 0; m < micro_count; ++m)
        {
            const std::size_t off = m * micro_batch_size_;
            const std::size_t n = std::min(micro_batch_size_, indices.size() - off);
            EX_TRY_MSG(v, "预取装配 micro-batch 失败",
                       set_.make_batch(std::span<const std::size_t>(indices.data() + off, n),
                                       ps->micros[m]));
            (void)v;
        }
        return ps;
    }

    void run_()
    {
        while (true)
        {
            std::size_t step = 0;
            std::vector<std::size_t> indices;
            {
                std::unique_lock lk(mu_);
                cv_prod_.wait(lk, [this]
                              {
                                  return stop_ ||
                                         (order_ready_ && queue_.size() < lookahead_ &&
                                          next_step_ < steps_);
                              });
                if (stop_) return;
                step = next_step_++;
                in_step_ = true;   // 声明"正在装配"：restart_epoch 会等它归零
                // 只在持锁期间拷贝本步下标（几百字节）：调用方随后可以安全重排 order
                indices = step_indices_(step);
            }

            auto assembled = assemble_indices_(step, std::move(indices));

            std::lock_guard<std::mutex> lk(mu_);
            in_step_ = false;
            cv_prod_.notify_all();
            if (!assembled)
            {
                has_error_ = true;
                error_ = assembled.error();
                cv_cons_.notify_all();
                return;
            }
            queue_.push_back(std::move(*assembled));
            cv_cons_.notify_all();
        }
    }

    const TextSampleSet& set_;
    std::size_t batch_size_ = 0;
    std::size_t micro_batch_size_ = 0;
    std::size_t lookahead_ = 1;
    std::size_t sample_count_ = 0;
    std::size_t steps_ = 0;
    bool async_ = true;

    mutable std::mutex mu_;
    std::condition_variable cv_prod_;
    std::condition_variable cv_cons_;
    std::deque<std::shared_ptr<const PreparedStep>> queue_;
    std::span<const std::size_t> order_{};
    std::size_t next_step_ = 0;
    bool order_ready_ = false;
    bool in_step_ = false;
    bool stop_ = false;
    bool has_error_ = false;
    exstl::Error error_{};
    Stats stats_{};
    std::thread thread_;
};

}  // namespace nn
