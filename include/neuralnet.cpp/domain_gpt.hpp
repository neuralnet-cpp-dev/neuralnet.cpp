#pragma once

// ── domain_gpt.hpp — GPT 领域构建层（引擎化架构） ──────────────────────────
//
// 依赖：Model + ComputeEngine + Tokenizer
//   （model_container.hpp / compute_engine.hpp / domain_tokenizer.hpp）
// ─────────────────────────────────────────────────────────────────────────

#include <cstddef>
#include <fstream>
#include <iterator>
#include <string>

#include <exstl/errors.hpp>
#include "compute_engine.hpp"
#include "model_container.hpp"
#include "model_spec.hpp"
#include <neuralnet.cpp/precision.hpp>

namespace nn
{

// ── GPT 默认超参数 ────────────────────────────────────────────────────────
inline constexpr std::size_t GPT_VOCAB_SIZE = 10000;
inline constexpr std::size_t GPT_D_MODEL = 128;
inline constexpr std::size_t GPT_NUM_HEADS = 4;
inline constexpr std::size_t GPT_D_FF = 512;
inline constexpr std::size_t GPT_NUM_LAYERS = 4;
inline constexpr std::size_t GPT_SEQ_LEN = 256;

// ── GPT 配置结构体 ────────────────────────────────────────────────────────
// 将 build_gpt_model 的多个位置参数收拢为一个结构体，避免调用方签名过长。
struct GptConfig
{
    std::size_t vocab_size = GPT_VOCAB_SIZE;
    std::size_t d_model = GPT_D_MODEL;
    std::size_t seq_len = GPT_SEQ_LEN;
    std::size_t num_heads = GPT_NUM_HEADS;
    std::size_t d_ff = GPT_D_FF;
    std::size_t num_layers = GPT_NUM_LAYERS;
    PosEncodingType pos_enc = PosEncodingType::Learned;
    ActivationType activation = ActivationType::GeLU;
    NormType norm_type = NormType::LayerNorm;
    PrecisionProfile precision;  // 模型级精度配置（§9.1，默认全 F32）
    bool subln = false;          // SubLN（BitNet 2B4T 子层归一化，docs 22 §3.1）
    std::size_t n_head_kv = 0;   // GQA 的 KV 头数（0 = num_heads = MHA，docs 22 §3.2）
    bool tie_embeddings = false; // head 复用 token embedding（docs 22 §3.3）
    // 部署构建（免 latent 构建根治，2026-11）：true = 三值层按部署形态构建
    // （BitLinear init 不分配 f32 latent，权重由载入的打包字 + τ 接管）。
    // 推理入口（text_infer）在载入 role=Model 的 .nnmodel 时置位，消除
    // "先建 GB 级 latent 再被部署条目丢弃"的载入期瞬时峰值。
    bool inference_only = false;
    // CLA（Cross-Layer Attention）：每 N 块共用一组 K/V（1 = 关闭）
    std::size_t cla_group = 1;
    // 自定义逐层排布（format_gpt_layout 文本；空 = 由 cla_group 派生同构布局）
    std::string arch_layout;
};

// ── 构建 GPT 模型（GptConfig 版本，推荐使用） ────────────────────────────
// GPTModel 是一个单一 Layer（内含 TokenEmb+PosEmb+N×GPTBlock+LN+LM Head），
// 作为 Model 的唯一层。engine 决定权重张量驻留设备。
// cfg.pos_enc 控制位置编码：Learned(默认)/Sinusoidal/ALiBi
[[nodiscard]] inline exstl::Result<Model> build_gpt_model(ComputeEngine& engine, const GptConfig& cfg)
{
    if (cfg.d_model == 0 || cfg.num_heads == 0 || cfg.seq_len == 0 || cfg.vocab_size == 0)
        EX_FAIL("GPT model parameters must be positive");
    if (cfg.d_ff == 0 || cfg.num_layers == 0) EX_FAIL("GPT d_ff and num_layers must be positive");
    if (cfg.d_model % cfg.num_heads != 0) EX_FAIL("GPT d_model must be divisible by num_heads");
    if (cfg.n_head_kv != 0 && (cfg.n_head_kv > cfg.num_heads || cfg.num_heads % cfg.n_head_kv != 0))
        EX_FAIL("GPT n_head_kv must be a divisor of num_heads (0 = MHA)");
    // 逐层排布：非空时解析成 vector（首层必须 own、项数必须等于 num_layers
    // 由 GPTModel 构造期断言）；空 = 经典同构/由 cla_group 派生。
    std::vector<GptLayerEntry> layout;
    if (!cfg.arch_layout.empty())
    {
        EX_TRY(parsed, parse_gpt_layout(cfg.arch_layout));
        layout = std::move(*parsed);
        if (cfg.cla_group != 1) EX_FAIL("arch_layout conflicts with cla_group");
        for (const auto& layer : layout)
        {
            if (layer.n_head_kv && cfg.num_heads % layer.n_head_kv != 0)
                EX_FAIL("arch_layout: KV heads must divide num_heads");
            if (layer.attention != AttentionKind::RLA) continue;
            if (cfg.pos_enc != PosEncodingType::RoPE || (cfg.d_model / cfg.num_heads) % 2)
                EX_FAIL("RLA requires --positional-encoding rope and an even head dimension");
            if (cfg.subln || cfg.precision.param == Precision::T1_58)
                EX_FAIL("RLA does not support SubLN or ternary projections");
        }
        if (layout.size() != cfg.num_layers)
            EX_FAIL("GPT model: arch_layout 项数（" + std::to_string(layout.size()) +
                    "）必须等于 num_layers（" + std::to_string(cfg.num_layers) + "）");
    }
    Model model(engine);
    {
        auto r =
            model.add<GPTModel>(cfg.vocab_size, cfg.d_model, cfg.seq_len, cfg.num_heads, cfg.d_ff,
                                cfg.num_layers, cfg.pos_enc, cfg.activation, cfg.norm_type,
                                cfg.precision, cfg.subln, cfg.n_head_kv, cfg.tie_embeddings,
                                WeightQuant::None, cfg.inference_only, cfg.cla_group,
                                std::move(layout));
        EX_TRY_CHECK(r);
    }
    return model;
}

// ── 构建 GPT 模型（位置参数版本，转发至 GptConfig 版本） ───────
[[nodiscard]] inline exstl::Result<Model>
build_gpt_model(ComputeEngine& engine, std::size_t vocab_size = GPT_VOCAB_SIZE,
                std::size_t d_model = GPT_D_MODEL, std::size_t seq_len = GPT_SEQ_LEN,
                std::size_t num_heads = GPT_NUM_HEADS, std::size_t d_ff = GPT_D_FF,
                std::size_t num_layers = GPT_NUM_LAYERS,
                PosEncodingType pos_enc_type = PosEncodingType::Learned,
                ActivationType activation = ActivationType::GeLU,
                NormType norm_type = NormType::LayerNorm,
                PrecisionProfile precision = PrecisionProfile{}, bool subln = false,
                std::size_t n_head_kv = 0, bool tie_embeddings = false,
                bool inference_only = false, std::size_t cla_group = 1,
                const std::string& arch_layout = "")
{
    return build_gpt_model(engine, GptConfig{vocab_size, d_model, seq_len, num_heads, d_ff,
                                             num_layers, pos_enc_type, activation, norm_type,
                                             precision, subln, n_head_kv, tie_embeddings,
                                             inference_only, cla_group, arch_layout});
}

// ── 从 ModelSpec 构建 GPT 模型 ──────────────────────────────────────────
// 用于从二进制文件加载时自动还原架构。
// 统一的 GPTModel 通过 spec.pos_encoding 区分 Learned/Sinusoidal/ALiBi 模式，
// 因此无需为 ALiBi 单独提供构建函数。
[[nodiscard]] inline exstl::Result<Model>
build_gpt_model_from_spec(ComputeEngine& engine, const ModelSpec& spec,
                          PrecisionProfile precision = PrecisionProfile{},
                          bool inference_only = false)
{
    // 接受 GPT 类型（含 ALiBi/RoPE 变体；旧 ALiBi_GPT 数值 type 同归 GptSpec）
    const auto* g = spec.as<GptSpec>();
    if (g == nullptr) EX_FAIL("Invalid ModelSpec type for GPT: expected GPT or ALiBi_GPT");
    // ── 三值（T1_58）权重由**规格**决定（权威来源，docs 21 §4.7/§4.8.3）──
    // 与 build_mnist_mlp_model 的加载路径同款：保存过的三值模型必须还原成
    // BitLinear（参数形状相同、语义不同），命令行传进来的 precision 会被规格覆盖。
    if (g->weight_quant == WeightQuant::T1_58) precision.param = Precision::T1_58;
    auto model =
        build_gpt_model(engine, g->vocab_size, g->d_model, g->seq_len, g->num_heads, g->d_ff,
                        g->num_layers, g->pos_encoding, g->activation, g->norm_type, precision,
                        g->subln, g->n_head_kv, g->tie_embeddings, inference_only,
                        g->cla_group, g->arch_layout);
    if (model) model->set_spec(spec);  // 记录架构规格，供 load_model 校验
    return model;
}

// ── 构造 GPT ModelSpec ──────────────────────────────────────────────────
[[nodiscard]] inline ModelSpec
make_gpt_spec(std::size_t vocab_size, std::size_t d_model, std::size_t seq_len,
              std::size_t num_heads, std::size_t d_ff, std::size_t num_layers,
              PosEncodingType pos_encoding = PosEncodingType::Learned,
              ActivationType activation = ActivationType::GeLU,
              NormType norm_type = NormType::LayerNorm, bool subln = false,
              std::size_t n_head_kv = 0, bool tie_embeddings = false,
              std::size_t cla_group = 1, const std::string& arch_layout = "")
{
    ModelSpec spec;
    auto& g = spec.emplace<GptSpec>();
    g.vocab_size = vocab_size;
    g.d_model = d_model;
    g.seq_len = seq_len;
    g.num_heads = num_heads;
    g.d_ff = d_ff;
    g.num_layers = num_layers;
    g.pos_encoding = pos_encoding;
    g.activation = activation;
    g.norm_type = norm_type;
    g.subln = subln;
    g.n_head_kv = n_head_kv;
    g.tie_embeddings = tie_embeddings;
    g.cla_group = cla_group;
    // 排布文本规范化（`own:0` 形式统一），便于 arch_compatible 逐字比较
    if (!arch_layout.empty())
    {
        auto parsed = parse_gpt_layout(arch_layout);
        g.arch_layout = parsed ? format_gpt_layout(*parsed) : arch_layout;
    }
    return spec;
}

} // namespace nn
