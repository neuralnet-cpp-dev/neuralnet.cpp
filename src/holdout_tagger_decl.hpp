#pragma once

// ── holdout_tagger_decl.hpp — 留出任务声明（S01 第 4 项 / 42 号 V05）──────
//
// 本文件是一份**纯声明**：任务数学、数据生成规则、模型组合方式、以及该模型
// 的类型化规格（ModelSpecBase 子类）。它只使用既有层与既有算子，不含任何
// 执行策略、缓冲管理或分支选路；通用实现（RunDriver / TrainingSession /
// CrossEntropyBatch / 序列化层）没有为本文件改动过一行。
//
// 任务（每个 token 一个类别标签）：
//   序列 = seq_len 个 token id（vocab 个符号），同一样本的 token 在列方向连续
//   （batch-major 列序 i = b*seq_len + t）。标签只取决于该位置的 token 本身：
//
//     label[t] = (3 * token[t] + 1) mod classes
//
//   每条样本另有 ignore 前缀（0..2 个位置）不参与 loss（mask = 0），但仍在
//   注意力可见域内 —— 用于让同一组内各微批的有效单位不相等（归一化口径的
//   真实差异，不是测试开关）。
//
// 模型（单输入链，逐 token 输出 classes 行 logits）：
//   Embedding(vocab, d_model)
//     → TransformerEncoderLayer(d_model, num_heads, d_ff, seq_len)   （pre-norm
//       残差 + 双向自注意力 + FFN；无位置编码 ⇒ 对 token 排列等变，与上面
//       "标签只取决于 token 本身" 的任务语义一致）
//     → Linear(d_model, classes)
//
// 规格（TaggerSpec）走 ModelRegistry 的开放扩展点注册类型名 "HoldoutTagger"，
// 于是 `.nnckpt` 的 spec 头能按类型名读回并参与 load_model 的架构校验 —— 加
// 新模型不需要改序列化层的任何 switch。
// ─────────────────────────────────────────────────────────────────────────

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <exstl/errors.hpp>

namespace holdout
{

struct TaggerConfig
{
    std::size_t vocab = 6;
    std::size_t seq_len = 6;
    std::size_t d_model = 16;
    std::size_t num_heads = 2;
    std::size_t d_ff = 32;
    std::size_t classes = 4;
};

// 标签规则的唯一真源（数据生成与独立参考都从它派生）
[[nodiscard]] inline std::size_t tag_label(std::size_t token, const TaggerConfig& cfg)
{ return (3 * token + 1) % cfg.classes; }

// ── 类型化规格：参与 .nnckpt 的 spec 头读写与 load_model 架构校验 ────────
class TaggerSpec final : public nn::ModelSpecBase
{
public:
    std::size_t vocab = 0;
    std::size_t seq_len = 0;
    std::size_t d_model = 0;
    std::size_t num_heads = 0;
    std::size_t d_ff = 0;
    std::size_t classes = 0;

    [[nodiscard]] const char* type_name() const noexcept override { return "HoldoutTagger"; }

    [[nodiscard]] std::unique_ptr<nn::ModelSpecBase> clone() const override
    { return std::make_unique<TaggerSpec>(*this); }

    [[nodiscard]] bool arch_compatible(const nn::ModelSpecBase& other) const override
    {
        const auto* p = dynamic_cast<const TaggerSpec*>(&other);
        return p != nullptr && p->vocab == vocab && p->seq_len == seq_len &&
               p->d_model == d_model && p->num_heads == num_heads && p->d_ff == d_ff &&
               p->classes == classes;
    }

    [[nodiscard]] std::string summary(const nn::ModelSpec& shell) const override
    {
        std::string out = "HoldoutTagger(vocab=" + std::to_string(vocab) +
                          ",seq=" + std::to_string(seq_len) + ",d=" + std::to_string(d_model) +
                          ",heads=" + std::to_string(num_heads) + ",ff=" + std::to_string(d_ff) +
                          ",classes=" + std::to_string(classes);
        if (shell.output_schema) out += ",outputs=" + std::to_string(shell.output_schema->size());
        return out + ")";
    }

    void write_kv(KeyValueRecord& kv) const override
    {
        kv.set("vocab_size", static_cast<std::uint64_t>(vocab));
        kv.set("seq_len", static_cast<std::uint64_t>(seq_len));
        kv.set("d_model", static_cast<std::uint64_t>(d_model));
        kv.set("num_heads", static_cast<std::uint64_t>(num_heads));
        kv.set("d_ff", static_cast<std::uint64_t>(d_ff));
        kv.set("classes", static_cast<std::uint64_t>(classes));
    }

    [[nodiscard]] exstl::Result<void> read_kv(const KeyValueRecord& kv) override
    {
        // 缺键 = 保持默认（与既有内建规格同口径）
        const auto take = [&kv](const char* key, std::size_t& dst)
        {
            std::uint64_t v = static_cast<std::uint64_t>(dst);
            if (kv.get(key, v)) dst = static_cast<std::size_t>(v);
        };
        take("vocab_size", vocab);
        take("seq_len", seq_len);
        take("d_model", d_model);
        take("num_heads", num_heads);
        take("d_ff", d_ff);
        take("classes", classes);
        return {};
    }
};

inline void register_tagger_spec()
{
    nn::ModelRegistry::instance().register_type(
        "HoldoutTagger",
        [] { return std::unique_ptr<nn::ModelSpecBase>(std::make_unique<TaggerSpec>()); });
}

[[nodiscard]] inline nn::ModelSpec make_tagger_spec(const TaggerConfig& cfg)
{
    nn::ModelSpec spec;
    auto& t = spec.emplace<TaggerSpec>();
    t.vocab = cfg.vocab;
    t.seq_len = cfg.seq_len;
    t.d_model = cfg.d_model;
    t.num_heads = cfg.num_heads;
    t.d_ff = cfg.d_ff;
    t.classes = cfg.classes;
    return spec;
}

[[nodiscard]] inline exstl::Result<nn::Model> build_tagger_model(nn::ComputeEngine& engine,
                                                                 const TaggerConfig& cfg)
{
    if (cfg.vocab < 2 || cfg.seq_len < 2 || cfg.d_model == 0 || cfg.num_heads == 0 ||
        cfg.d_ff == 0 || cfg.classes < 2)
        EX_FAIL("HoldoutTagger: 配置非法（需要 vocab>=2, seq_len>=2, 正宽度, classes>=2）");
    if (cfg.d_model % cfg.num_heads != 0) EX_FAIL("HoldoutTagger: d_model 必须能被 num_heads 整除");

    nn::Model model(engine);
    EX_TRY_CHECK(model.add<nn::Embedding>(cfg.vocab, cfg.d_model));
    EX_TRY_CHECK(
        model.add<nn::TransformerEncoderLayer>(cfg.d_model, cfg.num_heads, cfg.d_ff, cfg.seq_len));
    EX_TRY_CHECK(model.add<nn::Linear>(cfg.d_model, cfg.classes));
    model.set_spec(make_tagger_spec(cfg));
    return model;
}

// ── 语料（确定性 LCG；不使用 std::random_device，跨进程/跨设备同序）────────
struct Corpus
{
    std::size_t samples = 0;
    std::size_t seq_len = 0;
    std::vector<float> tokens;         // 列序 i = s*seq_len + t
    std::vector<std::size_t> ignore;   // 每条样本前若干位置不计 loss
    std::vector<std::size_t> labels;
    std::vector<float> mask;
};

namespace detail
{
struct Lcg
{
    std::uint64_t state;
    [[nodiscard]] std::uint64_t next()
    {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return state >> 33;
    }
};
} // namespace detail

[[nodiscard]] inline Corpus make_corpus(const TaggerConfig& cfg, std::size_t samples,
                                        std::uint64_t seed)
{
    Corpus c;
    c.samples = samples;
    c.seq_len = cfg.seq_len;
    const std::size_t total = samples * cfg.seq_len;
    c.tokens.resize(total);
    c.labels.resize(total);
    c.mask.resize(total);
    c.ignore.resize(samples);
    detail::Lcg rng{seed};
    for (std::size_t s = 0; s < samples; ++s)
    {
        c.ignore[s] = std::min<std::size_t>(rng.next() % 3, cfg.seq_len - 1);
        for (std::size_t t = 0; t < cfg.seq_len; ++t)
        {
            const std::size_t i = s * cfg.seq_len + t;
            const std::size_t token = rng.next() % cfg.vocab;
            c.tokens[i] = static_cast<float>(token);
            c.labels[i] = tag_label(token, cfg);
            c.mask[i] = (t < c.ignore[s]) ? 0.0f : 1.0f;
        }
    }
    return c;
}

// ── batch 视图：ids 按 Embedding 的索引张量形状 (count*seq_len, 1) 排列 ────
struct BatchView
{
    std::size_t seq_len = 0;
    std::size_t count = 0;
    std::vector<float> ids;
    std::vector<std::size_t> labels;
    std::vector<float> mask;
    std::size_t units = 0;
};

[[nodiscard]] inline exstl::Result<BatchView> assemble(const Corpus& c,
                                                       std::span<const std::size_t> indices)
{
    if (indices.empty()) EX_FAIL("HoldoutTagger::assemble: 空 batch");
    BatchView v;
    v.seq_len = c.seq_len;
    v.count = indices.size();
    const std::size_t total = v.count * v.seq_len;
    v.ids.resize(total);
    v.labels.resize(total);
    v.mask.resize(total);
    std::size_t units = 0;
    for (std::size_t b = 0; b < v.count; ++b)
    {
        const std::size_t src = indices[b];
        if (src >= c.samples) EX_FAIL("HoldoutTagger::assemble: 样本下标越界");
        for (std::size_t t = 0; t < v.seq_len; ++t)
        {
            const std::size_t from = src * c.seq_len + t;
            const std::size_t to = b * v.seq_len + t;
            v.ids[to] = c.tokens[from];
            v.labels[to] = c.labels[from];
            v.mask[to] = c.mask[from];
            if (v.mask[to] > 0.5f) ++units;
        }
    }
    v.units = units;
    return v;
}

// 样本区间 [begin, end) → 连续列区间（列号 = b*seq_len + t，故无需重排）
[[nodiscard]] inline BatchView slice(const BatchView& v, std::size_t begin, std::size_t end)
{
    EX_ASSERT_ALWAYS(begin <= end && end <= v.count, "HoldoutTagger::slice: 样本区间越界");
    BatchView out;
    out.seq_len = v.seq_len;
    out.count = end - begin;
    const std::size_t from = begin * v.seq_len;
    const std::size_t to = end * v.seq_len;
    out.ids.assign(v.ids.begin() + static_cast<std::ptrdiff_t>(from),
                   v.ids.begin() + static_cast<std::ptrdiff_t>(to));
    out.labels.assign(v.labels.begin() + static_cast<std::ptrdiff_t>(from),
                      v.labels.begin() + static_cast<std::ptrdiff_t>(to));
    out.mask.assign(v.mask.begin() + static_cast<std::ptrdiff_t>(from),
                    v.mask.begin() + static_cast<std::ptrdiff_t>(to));
    std::size_t units = 0;
    for (float m : out.mask)
        if (m > 0.5f) ++units;
    out.units = units;
    return out;
}

} // namespace holdout
