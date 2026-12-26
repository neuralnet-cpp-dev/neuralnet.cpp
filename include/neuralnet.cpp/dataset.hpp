#pragma once

// ══════════════════════════════════════════════════════════════════════════
//  dataset.hpp — 统一数据集：.nndataset 读写 + nn::Dataset 只读类
//  （设计见 docs/internal/19-unified-dataset.md §4/§5）
//
//  文件布局（§4.3）：
//    [label "NNDS" + file_version=1][文件级 kvrec v2][doc 块 arena ...]
//    文件级 kvrec：
//      "kind"      := UInt   0=text（本轮）| 1=tabular（预留，§4.4）
//      "companion" := Record 配套：
//                        "vocab"   := Record 词表 kvrec（三层嵌套的最内层）
//                        "source"  := Record { "path" Str, "sha256" Str, "docs" UInt }
//                        "license" := Str  纯文本文档全文（可缺省；不是 kvrec）
//                        "gen"     := Record { "loss_scope" Str, "tool" Str, "created" UInt }
//      "train"     := Record 子集（§4.3.1）
//      "test"      := Record 子集（结构与 train 相同；可缺省）
//    子集 kvrec：
//      "num_docs"  := UInt   doc 数
//      "doc_index" := UIntArray(num_docs + 1)  各 doc 块的文件绝对偏移，末项 = 末块结尾
//    doc 块（经 doc_index 寻址）：
//      [token_count u64][token_count × u64 tokens][token_count × u8 loss_mask]
//      （loss_mask 段仅 loss_scope=assistant 时存在；u64 token 宽度 = 裁决 #14）
//
//  doc_id 不存储：= doc 在子集中的序号 + 1（§4.3.1，加载端按 doc_index 顺序重建）。
//  掩码不存储为全 1（loss_scope=all）：加载端按 gen.loss_scope 合成（裁决 #11 的体积实施）。
//
//  只读、不转换、不做窗口化——窗口是训练策略，留在训练入口（裁决 #3）。
// ══════════════════════════════════════════════════════════════════════════

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <exstl/errors.hpp>   // 跨仓
#include <neuralnet.cpp/core_sha256.hpp>   // 跨仓
#include "dataset_format.hpp"
#include <kvrec/kvrecord.hpp>  // kvrec
#include <kvrec/mapped_file.hpp>  // kvrec（只读映射）

namespace nn
{
// kvrec 实体（扁平 submodule）——裸名解析
using kvrec::KeyValueRecord;
namespace detail
{
using kvrec::detail::append_u64;
}  // namespace detail


enum class DatasetKind : std::uint64_t
{
    Text = 0,
    Tabular = 1
};

// 数据集子集：训练 / 测试（`.nndataset` 的 "train" / "test" 两条记录）。
enum class DatasetSubset : std::uint8_t
{
    Train = 0,
    Test = 1
};

// 取数后端（docs/internal/39-dataset-streaming.md）：
//   Mapped       = 只读内存映射直读（默认；打开 O(1)、随机窗口 ≈ 页缓存）
//   Materialized = 整段物化进堆（对拍参考实现 / 小数据 / 诊断）
enum class TextCorpusMode : std::uint8_t
{
    Mapped = 0,
    Materialized = 1
};

struct DatasetInfo
{
    DatasetKind kind = DatasetKind::Text;
    std::uint64_t num_docs = 0;     // train 子集 doc 数
    std::uint64_t test_docs = 0;    // test 子集 doc 数（0 = 无 test 子集）
    std::string loss_scope = "all"; // "all" | "assistant"（来自配套 gen）
    std::string source_path;        // 源文本路径/名称
    std::string source_sha256;      // 源文本内容摘要（诊断/复现用）
};

// 与现 tokcache + mark_assistant_spans 产物同构（§4.3.2）：
// 下游"拼流 → 滑窗 → 训练"代码一行不改。
struct TextCorpus
{
    std::vector<std::size_t> token_flow;
    std::vector<std::size_t> doc_ids;      // 每 token 的文档 id（序号 + 1）
    std::vector<unsigned char> loss_mask;  // loss_scope=all 时为全 1
};

// ── 存储单位：一个 doc（数据集里的一行文本）─────────────────────────────
// **样本（训练单位）= 窗口**，由 dataset_samples.hpp 的 TextSampleSet 给出；
// doc 只是 `.nndataset` 的存储/切分单位（裁决 #2/#3，docs/internal/19 §0）。
// 本结构给"按 doc 访问"用（检查数据/切分调试），训练走窗口样本。
struct TextDoc
{
    std::size_t doc_id = 0;                 // 子集内序号 + 1
    std::vector<std::size_t> tokens;        // 该 doc 的 token 序列
    std::vector<unsigned char> loss_mask;   // 与 tokens 等长；loss_scope=all 时全 1
};

// ══════════════════════════════════════════════════════════════════════════
//  生成期公共件（dataset_gen 与 dataset_test 共用）
//  §4.3.2 一致性硬约束的三段逻辑逐字落在本头：
//    1. 行 trim 规则（read_text_docs）      —— 原 text_train read_file_lines
//    2. 并行 tokenize 保序（encode_docs_parallel，domain_tokenizer_base.hpp）
//    3. 掩码计算的 doc 边界重置语义（mark_assistant_span 逐 doc 独立 = 全局扫描）
// ══════════════════════════════════════════════════════════════════════════

// 行 trim 规则（逐字搬自 read_file_lines：首尾去空格/`\t`/`\r`、跳过空行）
[[nodiscard]] inline exstl::Result<std::vector<std::string>> read_text_docs(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) EX_FAIL("无法打开文件: " + path);
    std::string buffer;
    buffer.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());

    std::vector<std::string> docs;
    std::size_t pos = 0;
    const std::size_t total = buffer.size();
    while (pos < total)
    {
        std::size_t line_start = pos;
        while (pos < total && buffer[pos] != '\n')
            ++pos;
        std::size_t line_end = pos;
        if (pos < total) ++pos;  // skip '\n'
        while (line_start < line_end && (buffer[line_start] == ' ' || buffer[line_start] == '\t' ||
                                         buffer[line_start] == '\r'))
            ++line_start;
        while (line_end > line_start &&
               (buffer[line_end - 1] == ' ' || buffer[line_end - 1] == '\t' ||
                buffer[line_end - 1] == '\r'))
            --line_end;
        if (line_start < line_end) docs.emplace_back(buffer, line_start, line_end - line_start);
    }
    return docs;
}

// 逐 doc 的 assistant 段掩码（裁决 #11）：
// 把 <|assistant|>…<|end_of_assistant|> 段（含首尾标记）标为 1。
// 逐 doc 独立计算与原全局扫描**逐位一致**——原逻辑在 doc 边界重置段状态。
[[nodiscard]] inline std::vector<unsigned char>
mark_assistant_span(std::span<const std::size_t> tokens, std::size_t asst_begin,
                    std::size_t asst_end)
{
    std::vector<unsigned char> mask(tokens.size(), 0);
    bool in_asst = false;
    for (std::size_t i = 0; i < tokens.size(); ++i)
    {
        const std::size_t id = tokens[i];
        if (id == asst_begin) in_asst = true;
        mask[i] = in_asst ? 1u : 0u;
        if (id == asst_end) in_asst = false;
    }
    return mask;
}

// ── doc 块编码（写入侧）────────────────────────────────────────────
// mask 为空 = 不写 mask 段（loss_scope=all）。
[[nodiscard]] inline std::uint64_t doc_block_size(std::size_t token_count, bool has_mask)
{
    return 8 + static_cast<std::uint64_t>(token_count) * 8 +
           (has_mask ? static_cast<std::uint64_t>(token_count) : 0);
}

[[nodiscard]] inline std::string encode_doc_block(std::span<const std::size_t> tokens,
                                                  std::span<const unsigned char> mask)
{
    std::string out;
    detail::append_u64(out, static_cast<std::uint64_t>(tokens.size()));
    for (std::size_t t : tokens)
        detail::append_u64(out, static_cast<std::uint64_t>(t));
    for (unsigned char m : mask)
        out.push_back(static_cast<char>(m));
    return out;
}

// ── .nndataset 写入（dataset_gen 与 dataset_test 共用）────────────────
// 两遍序列化：doc_index 的值要等文件级 kvrec 字节块定长后才能算出
// （kvrec v2 数据块连续排布，长度与取值无关 → 第二遍字节数不变）。
struct NndatasetBuild
{
    KeyValueRecord vocab_kvrec;              // companion.vocab（词表 kvrec）
    std::string source_path;                 // companion.source.path
    std::string source_sha256;               // companion.source.sha256（内容摘要）
    std::uint64_t source_docs = 0;           // companion.source.docs（源文档行数）
    std::string loss_scope = "all";          // gen.loss_scope: "all" | "assistant"
    std::string license_text;                // companion.license（可选，纯文本）
    std::string tool = "dataset_gen v1";     // gen.tool
    std::uint64_t created = 0;               // gen.created（unix 时间戳）
    std::vector<std::vector<std::size_t>> train_docs;
    std::vector<std::vector<unsigned char>> train_masks;  // assistant 模式逐 doc（可空）
    std::vector<std::vector<std::size_t>> test_docs;
    std::vector<std::vector<unsigned char>> test_masks;
};

namespace detail
{

// 组装子集 kvrec（doc_index 值由调用方给定：占位或真实偏移）
inline KeyValueRecord make_subset_record(std::size_t num_docs,
                                         const std::vector<std::uint64_t>& index)
{
    KeyValueRecord sub;
    sub.set("num_docs", static_cast<std::uint64_t>(num_docs));
    sub.set("doc_index", index);
    return sub;
}

inline KeyValueRecord make_companion_record(const NndatasetBuild& b)
{
    KeyValueRecord companion;
    companion.set("vocab", b.vocab_kvrec);

    KeyValueRecord source;
    source.set("path", b.source_path);
    source.set("sha256", b.source_sha256);
    source.set("docs", b.source_docs);
    companion.set("source", source);

    if (!b.license_text.empty()) companion.set("license", b.license_text);

    KeyValueRecord gen;
    gen.set("loss_scope", b.loss_scope);
    gen.set("tool", b.tool);
    gen.set("created", b.created);
    companion.set("gen", gen);
    return companion;
}

inline KeyValueRecord make_root_record(const NndatasetBuild& b,
                                       const std::vector<std::uint64_t>& train_index,
                                       const std::vector<std::uint64_t>& test_index)
{
    KeyValueRecord root;
    root.set("kind", static_cast<std::uint64_t>(DatasetKind::Text));
    root.set("companion", make_companion_record(b));
    root.set("train", make_subset_record(b.train_docs.size(), train_index));
    if (!b.test_docs.empty()) root.set("test", make_subset_record(b.test_docs.size(), test_index));
    return root;
}

}  // namespace detail

[[nodiscard]] inline exstl::Result<void> write_nndataset(std::ostream& os, const NndatasetBuild& b)
{
    const bool has_mask = (b.loss_scope == "assistant");
    if (has_mask)
    {
        if (b.train_masks.size() != b.train_docs.size())
            EX_FAIL("write_nndataset: assistant 模式要求 train_masks 与 train_docs 一一对应");
        if (!b.test_docs.empty() && b.test_masks.size() != b.test_docs.size())
            EX_FAIL("write_nndataset: assistant 模式要求 test_masks 与 test_docs 一一对应");
    }
    else if (!b.train_masks.empty() || !b.test_masks.empty())
    {
        EX_FAIL("write_nndataset: loss_scope=all 时不写 mask 段（masks 应为空）");
    }

    // ── 第一遍：占位 doc_index（长度正确即可）→ 定出 kvrec 字节块大小 ──
    const std::vector<std::uint64_t> zeros_train(b.train_docs.size() + 1, 0);
    const std::vector<std::uint64_t> zeros_test(b.test_docs.size() + 1, 0);
    const std::string probe =
        detail::make_root_record(b, zeros_train, zeros_test).serialize_v2(FILE_LABEL_SIZE);
    const std::uint64_t arena_begin = FILE_LABEL_SIZE + probe.size();

    // ── 算出各 doc 块真实绝对偏移（train arena 在前、test 在后）────────
    std::vector<std::uint64_t> train_index(b.train_docs.size() + 1, 0);
    std::vector<std::uint64_t> test_index(b.test_docs.size() + 1, 0);
    std::uint64_t cursor = arena_begin;
    for (std::size_t i = 0; i < b.train_docs.size(); ++i)
    {
        train_index[i] = cursor;
        cursor += doc_block_size(b.train_docs[i].size(), has_mask && !b.train_masks.empty());
    }
    train_index[b.train_docs.size()] = cursor;
    for (std::size_t i = 0; i < b.test_docs.size(); ++i)
    {
        test_index[i] = cursor;
        cursor += doc_block_size(b.test_docs[i].size(), has_mask && !b.test_masks.empty());
    }
    test_index[b.test_docs.size()] = cursor;

    // ── 第二遍：真实 doc_index → 序列化（字节数与第一遍相同）──────────
    const std::string root =
        detail::make_root_record(b, train_index, test_index).serialize_v2(FILE_LABEL_SIZE);
    if (root.size() != probe.size()) EX_FAIL("write_nndataset: 两遍序列化字节数不一致（内部错误）");

    os.write(root.data(), static_cast<std::streamsize>(root.size()));

    // ── doc 块 arena（顺序 = doc_index 指向）──────────────────────────
    auto emit_docs = [&](const std::vector<std::vector<std::size_t>>& docs,
                         const std::vector<std::vector<unsigned char>>& masks) -> exstl::Result<void>
    {
        for (std::size_t i = 0; i < docs.size(); ++i)
        {
            std::span<const unsigned char> mask;
            if (has_mask && !masks.empty())
            {
                if (masks[i].size() != docs[i].size())
                    EX_FAIL("write_nndataset: 第 " + std::to_string(i) +
                            " 个 doc 的掩码长度与 token 数不一致");
                mask = masks[i];
            }
            const std::string block = encode_doc_block(docs[i], mask);
            os.write(block.data(), static_cast<std::streamsize>(block.size()));
        }
        return {};
    };
    EX_TRY_CHECK(emit_docs(b.train_docs, b.train_masks));
    EX_TRY_CHECK(emit_docs(b.test_docs, b.test_masks));
    if (!os) EX_FAIL("write_nndataset: 写文件失败");
    return {};
}

// ══════════════════════════════════════════════════════════════════════════
//  nn::Dataset —— 统一只读类（嗅探 label magic 分派）
//
//  读侧（docs/internal/39-dataset-streaming.md）：文件以**只读内存映射**打开
//  （kvrec::MappedFile），子集索引 = doc 字节偏移 + **token 前缀和**；后者由
//  块长定式从 doc_index 零 IO 反演 ⇒ 打开 O(1)、不再整段物化、随机窗口取数
//  走页缓存（2 KB 切片 ≈ 0.84 µs，对照 ifstream seek+read ≈ 97 µs）。
//  取数后端 = TextCorpusView（Mapped 默认 / Materialized 对拍与逃生）。
// ══════════════════════════════════════════════════════════════════════════

namespace detail
{

// doc 块每 token 的字节数（含 token 本体；mask 段仅在 loss_scope=assistant 时存在）
[[nodiscard]] inline std::uint64_t doc_bytes_per_token(bool has_mask) noexcept
{
    return has_mask ? 9u : 8u;
}

// ── 子集索引：doc 字节偏移（文件 doc_index）+ token 前缀和（反演）────────
struct SubsetIndex
{
    std::vector<std::uint64_t> doc_bytes;   // num_docs + 1（文件内绝对偏移）
    std::vector<std::uint64_t> tok_begin;   // num_docs + 1（各 doc 首个 token 的流内下标）
    bool has_mask = false;                  // 块内含 mask 段

    [[nodiscard]] std::size_t doc_count() const noexcept
    { return doc_bytes.empty() ? 0 : doc_bytes.size() - 1; }

    [[nodiscard]] std::uint64_t token_count() const noexcept
    { return tok_begin.empty() ? 0 : tok_begin.back(); }

    // doc_index → 每 doc token 数：块长定式 (8 + n·(8|9)) 的逆运算，零 IO
    [[nodiscard]] exstl::Result<void> build(std::vector<std::uint64_t> doc_index, bool mask)
    {
        has_mask = mask;
        doc_bytes = std::move(doc_index);
        const std::uint64_t per_tok = doc_bytes_per_token(has_mask);
        const std::size_t n = doc_count();
        tok_begin.assign(n + 1, 0);
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::uint64_t span = doc_bytes[i + 1] - doc_bytes[i];
            if (span < sizeof(std::uint64_t) || (span - sizeof(std::uint64_t)) % per_tok != 0)
                EX_FAIL("数据集 doc 块长度与块长定式不符（第 " + std::to_string(i) + " 块，span=" +
                        std::to_string(span) + "）；文件已损坏或被篡改: 见 docs/development/10");
            tok_begin[i + 1] = tok_begin[i] + (span - sizeof(std::uint64_t)) / per_tok;
        }
        return {};
    }
};

// ── 数据集内核：映射 + 两个子集索引 ──────────────────────────────────────
// Dataset 与 TextSampleSet 共享（shared_ptr）：样本集的生命周期因此**不依赖**
// Dataset 对象存活，映射也只开一次。
struct DatasetCore
{
    kvrec::MappedFile mapping;
    std::string path;
    SubsetIndex train;
    SubsetIndex test;

    [[nodiscard]] const SubsetIndex& subset(DatasetSubset s) const noexcept
    { return (s == DatasetSubset::Test) ? test : train; }
};

// u64 文件字节 → size_t 缓冲（x64 同宽，整块 memcpy；窄平台逐元素）
inline void copy_tokens(const char* src, std::size_t n, std::size_t* dst)
{
    if constexpr (sizeof(std::size_t) == sizeof(std::uint64_t))
    {
        if (n != 0) std::memcpy(dst, src, n * sizeof(std::uint64_t));
    }
    else
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            std::uint64_t v = 0;
            std::memcpy(&v, src + i * sizeof(std::uint64_t), sizeof(std::uint64_t));
            dst[i] = static_cast<std::size_t>(v);
        }
    }
}

// ── 一个 token 区间的取数结果（每调用方自持，可跨线程各自持有）────────────
struct TextRangeBuffer
{
    std::vector<std::size_t> tokens;        // 长度 = 区间 token 数
    std::vector<unsigned char> mask;        // 同长度（文件无 mask 段时合成全 1）
    struct Seg
    {
        std::size_t begin = 0;              // 区间内起点（含）
        std::size_t end = 0;                // 区间内终点（不含）
        std::size_t doc_id = 0;             // doc 序号 + 1
    };
    std::vector<Seg> segs;                  // 覆盖整个区间、按序不重叠
};

// ── 取数后端契约 ────────────────────────────────────────────────────────
// 只读 + 无状态 ⇒ **可跨线程并发读**（TextBatchPrefetcher 的预取线程依赖此契约）。
class TextCorpusView
{
public:
    virtual ~TextCorpusView() = default;

    [[nodiscard]] virtual std::uint64_t token_count() const noexcept = 0;
    [[nodiscard]] virtual bool has_mask_section() const noexcept = 0;

    // 读 [begin, begin+count) 的 token / mask（合成）/ doc 段；越界 → Result 错误
    [[nodiscard]] virtual exstl::Result<void> read_range(std::uint64_t begin, std::size_t count,
                                                         TextRangeBuffer& out) const = 0;
};

// 默认后端：直接读映射（跨 doc 自动分段，零 seek、零中间缓冲）
class MappedCorpusView final : public TextCorpusView
{
public:
    MappedCorpusView(std::shared_ptr<const DatasetCore> core, DatasetSubset subset)
        : core_(std::move(core)), subset_(subset)
    {
    }

    [[nodiscard]] std::uint64_t token_count() const noexcept override
    { return core_->subset(subset_).token_count(); }

    [[nodiscard]] bool has_mask_section() const noexcept override
    { return core_->subset(subset_).has_mask; }

    [[nodiscard]] exstl::Result<void> read_range(std::uint64_t begin, std::size_t count,
                                                 TextRangeBuffer& out) const override
    {
        const SubsetIndex& ix = core_->subset(subset_);
        const std::uint64_t total = ix.token_count();
        if (begin > total || count > total - begin)
            EX_FAIL("数据集读取越界（begin=" + std::to_string(begin) + ", count=" +
                    std::to_string(count) + ", tokens=" + std::to_string(total) + "）: " +
                    core_->path);

        out.tokens.resize(count);
        out.mask.resize(count);
        out.segs.clear();
        if (count == 0) return {};

        const char* base = core_->mapping.bytes().data();
        const std::uint64_t end = begin + count;
        std::uint64_t pos = begin;
        std::size_t d = static_cast<std::size_t>(
                            std::upper_bound(ix.tok_begin.begin(), ix.tok_begin.end(), begin) -
                            ix.tok_begin.begin()) -
                        1;
        while (pos < end)
        {
            if (d >= ix.doc_count())
                EX_FAIL("数据集 doc 索引越界（pos=" + std::to_string(pos) + "）: " + core_->path);
            const std::uint64_t doc_toks = ix.tok_begin[d + 1] - ix.tok_begin[d];
            const std::uint64_t in_doc = pos - ix.tok_begin[d];
            const std::uint64_t avail = doc_toks - in_doc;
            const std::size_t n =
                static_cast<std::size_t>(std::min<std::uint64_t>(end - pos, avail));
            if (n == 0)
                EX_FAIL("数据集 doc 索引与 token 前缀和不一致（第 " + std::to_string(d) +
                        " 个 doc）；文件已损坏或被篡改: " + core_->path);

            const char* block = base + ix.doc_bytes[d];
            copy_tokens(block + sizeof(std::uint64_t) + in_doc * sizeof(std::uint64_t), n,
                        out.tokens.data() + (pos - begin));
            unsigned char* dst_mask = out.mask.data() + (pos - begin);
            if (ix.has_mask)
                std::memcpy(dst_mask,
                            block + sizeof(std::uint64_t) +
                                doc_toks * sizeof(std::uint64_t) + in_doc,
                            n);
            else
                std::fill_n(dst_mask, n, static_cast<unsigned char>(1));

            out.segs.push_back(TextRangeBuffer::Seg{static_cast<std::size_t>(pos - begin),
                                                    static_cast<std::size_t>(pos - begin) + n, d + 1});
            pos += n;
            ++d;
        }
        return {};
    }

private:
    std::shared_ptr<const DatasetCore> core_;
    DatasetSubset subset_;
};

// 对拍 / 逃生后端：整段物化（与 P1 之前 load_text 的输出逐位同构）
class MaterializedCorpusView final : public TextCorpusView
{
public:
    explicit MaterializedCorpusView(TextCorpus corpus) : corpus_(std::move(corpus)) {}

    [[nodiscard]] std::uint64_t token_count() const noexcept override
    { return corpus_.token_flow.size(); }

    [[nodiscard]] bool has_mask_section() const noexcept override
    { return true; }   // 物化后恒有掩码（无 mask 段时已合成全 1）

    [[nodiscard]] exstl::Result<void> read_range(std::uint64_t begin, std::size_t count,
                                                 TextRangeBuffer& out) const override
    {
        const std::size_t total = corpus_.token_flow.size();
        if (begin > total || count > total - begin)
            EX_FAIL("数据集读取越界（begin=" + std::to_string(begin) + ", count=" +
                    std::to_string(count) + ", tokens=" + std::to_string(total) + "）");

        out.tokens.assign(corpus_.token_flow.begin() + static_cast<std::ptrdiff_t>(begin),
                          corpus_.token_flow.begin() + static_cast<std::ptrdiff_t>(begin + count));
        out.mask.assign(corpus_.loss_mask.begin() + static_cast<std::ptrdiff_t>(begin),
                        corpus_.loss_mask.begin() + static_cast<std::ptrdiff_t>(begin + count));
        out.segs.clear();
        if (count == 0) return {};

        std::size_t run_begin = 0;
        for (std::size_t i = 1; i <= count; ++i)
        {
            const std::size_t next = begin + i;
            if (i == count || corpus_.doc_ids[next] != corpus_.doc_ids[begin + run_begin])
            {
                out.segs.push_back(TextRangeBuffer::Seg{
                    run_begin, i, corpus_.doc_ids[begin + run_begin]});
                run_begin = i;
            }
        }
        return {};
    }

private:
    TextCorpus corpus_;
};

// 子集记录 → 索引（num_docs / doc_index 取自文件级 kvrec）
[[nodiscard]] inline exstl::Result<SubsetIndex> subset_index(const KeyValueRecord& sub,
                                                             std::uint64_t& num_docs,
                                                             bool has_mask)
{
    std::uint64_t n = 0;
    std::vector<std::uint64_t> index;
    if (!sub.get("num_docs", n)) EX_FAIL("数据集子集缺少 num_docs");
    if (!sub.get("doc_index", index)) EX_FAIL("数据集子集缺少 doc_index");
    if (index.size() != n + 1) EX_FAIL("数据集子集 doc_index 长度与 num_docs 不符");
    num_docs = n;
    SubsetIndex out;
    EX_TRY_CHECK(out.build(std::move(index), has_mask));
    return out;
}

}  // namespace detail

class Dataset
{
public:
    // 嗅探 label magic 分派 reader：.nndataset / .nnvocab 都能开；
    // 其它扩展/坏文件 → 明确错误。文件以只读映射打开（不可映射的环境明确报错）。
    [[nodiscard]] static exstl::Result<Dataset> open(const std::string& path)
    {
        EX_TRY(mapping_r, kvrec::MappedFile::open(path));
        const std::string_view file = mapping_r->bytes();
        EX_TRY(label_r, read_file_label(file.substr(0, std::min(file.size(), FILE_LABEL_SIZE))));

        Dataset ds;
        ds.path_ = path;
        if (label_r->magic == std::string_view(NNVOCAB_MAGIC, 4))
        {
            // .nnvocab：独立词表文件（词表独立加载场景），无数据集子集
            EX_TRY(rec, parse_nnvocab(file));
            ds.vocab_ = std::move(*rec);
            ds.is_vocab_only_ = true;
            return ds;
        }
        if (label_r->magic != std::string_view(NNDATASET_MAGIC, 4))
            EX_FAIL("不是 .nndataset / .nnvocab 文件: " + path);
        if (label_r->file_version != NNDATASET_FILE_VERSION)
            EX_FAIL("不支持的 .nndataset 文件版本: " + std::to_string(label_r->file_version));

        EX_TRY(root, KeyValueRecord::parse_at(kvrec_memory_source(file), FILE_LABEL_SIZE));

        // companion
        KeyValueRecord companion;
        if (!root->get("companion", companion)) EX_FAIL(".nndataset 缺少 companion 配套记录");
        if (!companion.get("vocab", ds.vocab_)) EX_FAIL(".nndataset 配套缺少 vocab 词表记录");
        KeyValueRecord source;
        if (companion.get("source", source))
        {
            (void)source.get("path", ds.info_.source_path);
            (void)source.get("sha256", ds.info_.source_sha256);
        }
        KeyValueRecord gen;
        if (companion.get("gen", gen)) (void)gen.get("loss_scope", ds.info_.loss_scope);
        if (ds.info_.loss_scope != "all" && ds.info_.loss_scope != "assistant")
            EX_FAIL(".nndataset gen.loss_scope 非法: " + ds.info_.loss_scope);
        const bool has_mask = (ds.info_.loss_scope == "assistant");

        std::uint64_t kind = 0;
        (void)root->get("kind", kind);
        ds.info_.kind = (kind == 1) ? DatasetKind::Tabular : DatasetKind::Text;

        auto core = std::make_shared<detail::DatasetCore>();
        core->mapping = std::move(*mapping_r);
        core->path = path;

        KeyValueRecord train;
        if (!root->get("train", train)) EX_FAIL(".nndataset 缺少 train 子集");
        EX_TRY(train_ix, detail::subset_index(train, ds.info_.num_docs, has_mask));
        core->train = std::move(*train_ix);

        KeyValueRecord test;
        if (root->get("test", test))
        {
            EX_TRY(test_ix, detail::subset_index(test, ds.info_.test_docs, has_mask));
            core->test = std::move(*test_ix);
        }
        ds.core_ = std::move(core);
        return ds;
    }

    [[nodiscard]] const DatasetInfo& info() const noexcept { return info_; }

    // 数据集文件路径（身份/诊断用；与 `.nndataset` 内容无关）
    [[nodiscard]] const std::string& path() const noexcept { return path_; }

    // 词表 kvrec（companion.vocab；模型 v6 内嵌词表的字节来源）
    [[nodiscard]] const KeyValueRecord& vocab_kvrec() const noexcept { return vocab_; }

    // 子集的存储单位（doc）数量：训练样本数见 dataset_samples.hpp。
    [[nodiscard]] std::uint64_t
    doc_count(DatasetSubset subset = DatasetSubset::Train) const noexcept
    {
        if (is_vocab_only_) return 0;
        return core_->subset(subset).doc_count();
    }

    // 子集的 token 总数（O(1)：反演得到的前缀和末项）
    [[nodiscard]] std::uint64_t
    token_count(DatasetSubset subset = DatasetSubset::Train) const noexcept
    {
        if (is_vocab_only_) return 0;
        return core_->subset(subset).token_count();
    }

    // 读取单个 doc（含生成期 loss 掩码；loss_scope=all 时合成全 1）。
    // 训练路径不逐 doc 读：窗口样本走 make_text_view + TextSampleSet。
    [[nodiscard]] exstl::Result<TextDoc> text_doc(DatasetSubset subset, std::size_t index) const
    {
        EX_TRY_CHECK(check_text_subset_(subset));
        const detail::SubsetIndex& ix = core_->subset(subset);
        if (index >= ix.doc_count())
            EX_FAIL("doc 下标越界（subset=" +
                    std::string(subset == DatasetSubset::Test ? "test" : "train") +
                    ", index=" + std::to_string(index) + ", count=" + std::to_string(ix.doc_count()) +
                    "）");

        TextDoc out;
        out.doc_id = index + 1;
        const std::uint64_t count = ix.tok_begin[index + 1] - ix.tok_begin[index];
        const char* block = core_->mapping.bytes().data() + ix.doc_bytes[index];
        out.tokens.resize(static_cast<std::size_t>(count));
        detail::copy_tokens(block + sizeof(std::uint64_t), static_cast<std::size_t>(count),
                            out.tokens.data());
        out.loss_mask.resize(static_cast<std::size_t>(count));
        if (ix.has_mask)
            std::memcpy(out.loss_mask.data(),
                        block + sizeof(std::uint64_t) + count * sizeof(std::uint64_t),
                        static_cast<std::size_t>(count));
        else
            std::fill_n(out.loss_mask.data(), static_cast<std::size_t>(count),
                        static_cast<unsigned char>(1));
        return out;
    }

    // 整段物化（(token_flow, doc_ids, loss_mask) 三件套；与流式之前的输出逐位一致）。
    // 训练路径默认不再物化——这是 Materialized 后端与对拍用的参考实现。
    [[nodiscard]] exstl::Result<TextCorpus>
    load_text(DatasetSubset subset = DatasetSubset::Train) const
    {
        EX_TRY_CHECK(check_text_subset_(subset));
        const detail::SubsetIndex& ix = core_->subset(subset);

        TextCorpus out;
        const std::size_t total = static_cast<std::size_t>(ix.token_count());
        out.token_flow.resize(total);
        out.doc_ids.resize(total);
        out.loss_mask.resize(total);

        const char* base = core_->mapping.bytes().data();
        for (std::size_t i = 0; i < ix.doc_count(); ++i)
        {
            const std::uint64_t begin = ix.tok_begin[i];
            const std::uint64_t count = ix.tok_begin[i + 1] - begin;
            if (count == 0) continue;
            const char* block = base + ix.doc_bytes[i];
            detail::copy_tokens(block + sizeof(std::uint64_t), static_cast<std::size_t>(count),
                                out.token_flow.data() + begin);
            if (ix.has_mask)
                std::memcpy(out.loss_mask.data() + begin,
                            block + sizeof(std::uint64_t) + count * sizeof(std::uint64_t),
                            static_cast<std::size_t>(count));
            else
                std::fill_n(out.loss_mask.data() + begin, static_cast<std::size_t>(count),
                            static_cast<unsigned char>(1));
            std::fill_n(out.doc_ids.data() + begin, static_cast<std::size_t>(count), i + 1);
        }
        return out;
    }

    // 取数后端（Mapped = 只读映射，默认；Materialized = 整段物化）
    [[nodiscard]] exstl::Result<std::unique_ptr<detail::TextCorpusView>>
    make_text_view(DatasetSubset subset, TextCorpusMode mode) const
    {
        EX_TRY_CHECK(check_text_subset_(subset));
        if (mode == TextCorpusMode::Materialized)
        {
            EX_TRY(corpus, load_text(subset));
            return std::make_unique<detail::MaterializedCorpusView>(std::move(*corpus));
        }
        return std::make_unique<detail::MappedCorpusView>(core_, subset);
    }

private:
    [[nodiscard]] exstl::Result<void> check_text_subset_(DatasetSubset subset) const
    {
        if (is_vocab_only_) EX_FAIL("该文件是 .nnvocab 词表，不含数据集子集: " + path_);
        if (info_.kind != DatasetKind::Text)
            EX_FAIL("tabular 数据集尚未支持（阶段四预留，见 docs/internal/19 §4.4）");
        if (subset == DatasetSubset::Test && info_.test_docs == 0)
            EX_FAIL("该数据集没有 test 子集: " + path_);
        return {};
    }

    std::string path_;
    DatasetInfo info_;
    KeyValueRecord vocab_;
    std::shared_ptr<const detail::DatasetCore> core_;
    bool is_vocab_only_ = false;
};

}  // namespace nn
