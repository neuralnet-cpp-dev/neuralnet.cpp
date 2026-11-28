#pragma once

// ── domain_tokenizer.hpp — 分词器（聚合头） ─────────────────────────────
//
// 按分词器类型拆分为多个子文件，此文件按依赖顺序聚合，保持对既有代码
// （nn.hpp / text_train / tokenizer_train 等）的单一入口兼容。
//
//   domain_tokenizer_base.hpp      Tokenizer 基类（契约 / 对话标记 / 并行框架）
//                                  + BpeTokenizerBase（BPE 家族共享合并构件）
//   domain_tokenizer_bpe.hpp       字节级 BPE（BPETokenizer）
//   domain_tokenizer_charbpe.hpp   字符级 BPE（CharBPETokenizer）
//
// 工厂（make_tokenizer / load_tokenizer_from_*）放本聚合头：它同时依赖
// BPE 与 CharBPE 两个具体类型，放进任一子头都会造成子头间反向 include。
// ─────────────────────────────────────────────────────────────────────────

#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>

#include <exstl/errors.hpp>   // Result / EX_FAIL / EX_TRY

#include "domain_tokenizer_base.hpp"
#include "domain_tokenizer_bpe.hpp"
#include "domain_tokenizer_charbpe.hpp"

namespace nn
{
// （KeyValueRecord 裸名解析见 domain_tokenizer_base.hpp 的 using 声明）

// ═══════════════════════════════════════════════════════════════════════════
//  Tokenizer 工厂：根据 "type" 字段创建对应分词器实例
// ═══════════════════════════════════════════════════════════════════════════
//  自动识别 BBPE / CharBPE 两种分词器。
//  两套 type 词法并存：词表 kvrec 用 "bpe" | "char_bpe"（§4.2）；
//  旧 JSON 用 "bpe_tokenizer" | "char_bpe_tokenizer"（模型 v5 内嵌词表）。
//  训练/推理入口统一使用此工厂，无需手动判断类型。

[[nodiscard]] inline std::string peek_tokenizer_type(const std::string& json_content)
{
    // 查找 "type" 字段值
    auto p = json_content.find("\"type\"");
    if (p == std::string::npos) return {};
    auto c = json_content.find(':', p);
    if (c == std::string::npos) return {};
    ++c;
    while (c < json_content.size() && json_content[c] == ' ')
        ++c;
    if (c >= json_content.size() || json_content[c] != '"') return {};
    ++c;
    std::string val;
    while (c < json_content.size() && json_content[c] != '"')
        val += json_content[c++];
    return val;
}

[[nodiscard]] inline std::unique_ptr<Tokenizer> make_tokenizer(const std::string& type_str)
{
    if (type_str == "bpe_tokenizer" || type_str == "bpe") return std::make_unique<BPETokenizer>();
    if (type_str == "char_bpe_tokenizer" || type_str == "char_bpe")
        return std::make_unique<CharBPETokenizer>();
    return nullptr;
}

// Result 版旧 JSON 载入：错误（类型未知 / 词表损坏）原样上抛，供下面的
// Result 通道（bytes / model_blob）保留诊断。
// ⚠ JSON 词表**不直读**（裁决 #7）：仅模型 v5 内嵌词表与
//   `dataset_convert vocab` 迁移旧词表时调用本路径。
[[nodiscard]] inline exstl::Result<std::unique_ptr<Tokenizer>>
try_load_tokenizer_from_string(const std::string& json_content)
{
    auto type_str = peek_tokenizer_type(json_content);
    if (type_str.empty()) EX_FAIL("无法识别分词器类型（旧 JSON 词表缺少 \"type\" 字段）");
    auto tok = make_tokenizer(type_str);
    if (!tok) EX_FAIL("未知分词器类型: " + type_str);
    EX_TRY_CHECK(tok->load_from_string(json_content));
    return tok;
}

// 兼容入口：失败返回 nullptr（既有调用方按 bool 判空使用，签名不变）。
// 需要错误详情的调用方走 try_load_tokenizer_from_string 或下面的 Result 版。
[[nodiscard]] inline std::unique_ptr<Tokenizer>
load_tokenizer_from_string(const std::string& json_content)
{
    auto r = try_load_tokenizer_from_string(json_content);
    if (!r) return nullptr;
    return std::move(*r);
}

// 从词表 kvrec（无文件标签）创建已加载的 tokenizer
[[nodiscard]] inline exstl::Result<std::unique_ptr<Tokenizer>>
load_tokenizer_from_kvrec(const KeyValueRecord& rec)
{
    std::string type_str;
    if (!rec.get("type", type_str)) EX_FAIL("词表 kvrec 缺少 type 字段");
    auto tok = make_tokenizer(type_str);
    if (!tok) EX_FAIL("未知分词器类型: " + type_str);
    EX_TRY_CHECK(tok->load_from_kvrec(rec));
    return tok;
}

// 从词表文件镜像字节创建已加载的 tokenizer：
// .nnvocab 字节（[label "NNVC"][词表 kvrec v2]）或旧 JSON 字符串，按内容嗅探。
// 模型内嵌词表（v5 JSON / v6 kvrec）经此加载。
[[nodiscard]] inline exstl::Result<std::unique_ptr<Tokenizer>>
load_tokenizer_from_bytes(const std::string& content)
{
    if (content.size() >= 4 && content.compare(0, 4, NNVOCAB_MAGIC, 4) == 0)
    {
        EX_TRY(rec, parse_nnvocab(content));
        return load_tokenizer_from_kvrec(*rec);
    }
    if (!content.empty() && content[0] == '{')
        return try_load_tokenizer_from_string(content);
    EX_FAIL("无法识别的词表数据（既不是 .nnvocab 也不是 JSON 词表）");
}

// 模型内嵌词表按**模型版本**分派（模型格式的一部分，零破坏）：
// v5 及以下 = 内嵌 JSON 字符串；v6 起 = .nnvocab 文件镜像字节（kvrec v2）。
//（版本常量在 model_serialization.hpp 的 MODEL_VERSION；此处按字面 6 分派，
//  避免分词器域反向依赖模型序列化头。）
[[nodiscard]] inline exstl::Result<std::unique_ptr<Tokenizer>>
load_tokenizer_from_model_blob(const std::string& content, std::uint32_t model_version)
{
    if (content.empty()) EX_FAIL("模型未嵌入词表数据");
    if (model_version >= 6)
    {
        EX_TRY(rec, parse_nnvocab(content));
        return load_tokenizer_from_kvrec(*rec);
    }
    return try_load_tokenizer_from_string(content);
}

// 从 .nnvocab 词表文件创建已加载的 tokenizer。
// 旧 JSON 词表不直读：报错并提示 `dataset_convert vocab`（裁决 #7）。
[[nodiscard]] inline exstl::Result<std::unique_ptr<Tokenizer>>
load_tokenizer_from_file(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) EX_FAIL("Cannot read: " + path);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    EX_TRY(rec, parse_nnvocab(content));
    return load_tokenizer_from_kvrec(*rec);
}

} // namespace nn
