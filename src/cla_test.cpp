// ── CLA（Cross-Layer Attention，跨层 KV 共享）测试 ──────────────────────────
//
// 覆盖三件事：
//   1. 参数账：cla_group=N 时组内跟随块不建 w_k/w_v（参数表恰好少一组投影的
//      w+b 条目），组长仍持全套 —— CLA 的"省参数 + 省 cache"必须同时成立；
//   2. 解码共享 cache：forward_step 逐 token 增量推理（跟随块读组长的共享
//      cache）与整段 forward 的末列 logits 一致；
//   3. 保存/载入：带 CLA 的模型经 .nnmodel（Model 角色）往返后 forward 一致
//      （参数表布局随组结构变化，序列化必须按同一规格重建）。
//
// 用法：cla_test [--gpu] [--seq N] [--layers N]
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>
import nn.cli;
import nn.core;
import nn.dataset;
import nn.domain;
import nn.engine;
import nn.expr;
import nn.kvrecord;
import nn.layer;
import nn.loss;
import nn.model;
import nn.opt;
import nn.tokenizer;
import nn.train;
using nn::ComputeEngine;
using nn::GPTModel;
using nn::Matrix;
using nn::NormType;
using nn::PosEncodingType;
using nn::Scalar;
using nn::Tensor;

namespace
{
int g_failures = 0;

void check(bool ok, const std::string& what)
{
    std::cout << "  " << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
    if (!ok) ++g_failures;
}

// 整段 forward 的末列 logits（最后一个样本）
template <typename M>
std::vector<Scalar> forward_last_logits(ComputeEngine& eng, M& m, const Tensor& tokens)
{
    auto y = m.forward(tokens);
    if (!y)
    {
        std::cout << "  forward failed: " << y.error().message << "\n";
        ++g_failures;
        return {};
    }
    auto ym = eng.to_matrix(*y);
    if (!ym)
    {
        ++g_failures;
        return {};
    }
    std::vector<Scalar> out(ym->rows());
    const std::size_t last = ym->cols() - 1;
    for (std::size_t r = 0; r < ym->rows(); ++r) out[r] = ym->at_unchecked(r, last);
    return out;
}

Scalar max_abs_diff(const std::vector<Scalar>& a, const std::vector<Scalar>& b)
{
    if (a.size() != b.size()) return std::numeric_limits<Scalar>::infinity();
    Scalar m = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const Scalar d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) return std::numeric_limits<Scalar>::infinity();
        if (d > m) m = d;
    }
    return m;
}
} // namespace

int main(int argc, char* argv[])
{
    nn::cli::EngineConfig config;
    std::size_t seq_len = 8;
    std::size_t num_layers = 2;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--gpu") config.use_gpu = true;
        else if (a == "--seq" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --seq\n");
            seq_len = *v;
        }
        else if (a == "--layers" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --layers\n");
            num_layers = *v;
        }
        else if (a == "--help")
        {
            std::cout << "用法: cla_test [--gpu] [--seq N] [--layers N]\n";
            return 0;
        }
    }

    auto eng_r = nn::cli::create_engine(config, std::cout);
    if (!eng_r && config.use_gpu) return 77;
    EX_EXIT(eng_r, 1, "引擎创建失败: ");
    ComputeEngine& eng = **eng_r;

    const std::size_t vocab = 32;
    const std::size_t d_model = 16;
    const std::size_t num_heads = 2;
    const std::size_t d_ff = 32;

    std::cout << "========================================\n";
    std::cout << "  CLA（跨层 KV 共享）测试\n";
    std::cout << "========================================\n";
    std::cout << "  vocab=" << vocab << " d_model=" << d_model << " seq=" << seq_len
              << " heads=" << num_heads << " layers=" << num_layers << "\n";

    // ── 1. 参数账 ────────────────────────────────────────────────────────
    {
        GPTModel m1(vocab, d_model, seq_len, num_heads, d_ff, num_layers,
                    PosEncodingType::Learned, nn::ActivationType::GeLU, NormType::LayerNorm,
                    nn::PrecisionProfile{}, false, 0, false, nn::WeightQuant::None, false,
                    /*cla_group=*/1);
        GPTModel m2(vocab, d_model, seq_len, num_heads, d_ff, num_layers,
                    PosEncodingType::Learned, nn::ActivationType::GeLU, NormType::LayerNorm,
                    nn::PrecisionProfile{}, false, 0, false, nn::WeightQuant::None, false,
                    /*cla_group=*/2);
        EX_EXIT(m1.init(eng), 1, "m1 init: ");
        EX_EXIT(m2.init(eng), 1, "m2 init: ");
        const std::size_t p1 = m1.parameters().size();
        const std::size_t p2 = m2.parameters().size();
        // 2 层 / 组 2 → 1 个跟随块；少 w_k/w_v 的 weight+bias 共 4 条
        check(p1 == p2 + 4, "参数账：cla_group=2 比 1 少一组 K/V 投影（" + std::to_string(p2) +
                                " vs " + std::to_string(p1) + "）");
    }

    // Compare the last row of a two-sample batch with independent incremental decode.
    for (const bool mixed : {false, true})
    {
        auto layout = nn::parse_gpt_layout("rla,own:0,share,rla");
        EX_EXIT(layout, 1, "mixed layout: ");
        if (!mixed) layout->clear();
        GPTModel m(vocab, d_model, seq_len, num_heads, d_ff, mixed ? 4 : num_layers,
                   mixed ? PosEncodingType::RoPE : PosEncodingType::Learned,
                   nn::ActivationType::GeLU, NormType::LayerNorm, nn::PrecisionProfile{}, false, 0,
                   false, nn::WeightQuant::None, false, mixed ? 1 : 2, *layout);
        EX_EXIT(m.init(eng), 1, "CLA model init: ");

        std::mt19937_64 rng(4242);
        std::uniform_int_distribution<std::size_t> tok(0, vocab - 1);
        Matrix ids(seq_len, 2);
        for (std::size_t t = 0; t < seq_len; ++t)
            for (std::size_t j = 0; j < 2; ++j)
                ids.set_value_unchecked(t, j, Scalar(tok(rng)));
        auto tokens = eng.from_matrix(ids);
        EX_EXIT(tokens, 1, "from_matrix: ");

        const std::vector<Scalar> full_last = forward_last_logits(eng, m, *tokens);

        auto states = m.create_decode_states(eng);
        EX_EXIT(states, 1, "decode states: ");
        auto& [k_caches, v_caches] = *states;
        std::vector<Scalar> step_last;
        for (std::size_t t = 0; t < seq_len; ++t)
        {
            auto lg = m.forward_step(eng, static_cast<std::size_t>(ids.at_unchecked(t, 1)), t,
                                     k_caches, v_caches, t);
            if (!lg)
            {
                std::cout << "  forward_step failed: " << lg.error().message << "\n";
                ++g_failures;
                break;
            }
            auto lm = eng.to_matrix(*lg);
            if (!lm) { ++g_failures; break; }
            step_last.assign(lm->rows(), Scalar{0});
            for (std::size_t r = 0; r < lm->rows(); ++r) step_last[r] = lm->at_unchecked(r, 0);
        }
        const Scalar d = max_abs_diff(full_last, step_last);
        check(d <= 1e-3f, "解码共享 cache：forward_step 末列 ≡ forward 末列（max_abs=" +
                               std::to_string(d) + "）");
    }

    {
        nn::GptConfig cfg;
        cfg.num_layers = 2;
        cfg.arch_layout = "rla,own:0";
        check(!nn::build_gpt_model(eng, cfg), "RLA rejects learned positions");
        cfg.pos_enc = PosEncodingType::RoPE;
        cfg.precision.param = nn::Precision::T1_58;
        check(!nn::build_gpt_model(eng, cfg), "RLA rejects ternary projections");
        cfg.precision.param = nn::Precision::F32;
        cfg.arch_layout = "rla,own:3";
        check(!nn::build_gpt_model(eng, cfg), "invalid GQA divisor");
    }

    // ── 3. 保存/载入：.nnmodel 往返后 forward 一致 ──────────────────────
    for (const bool mixed : {false, true})
    {
        const auto n = mixed ? 3 : num_layers;
        const auto pos = mixed ? PosEncodingType::RoPE : PosEncodingType::Learned;
        const std::string text = mixed ? "rla,own:0,share" : "";
        auto layout = nn::parse_gpt_layout(mixed ? text : "own:0");
        EX_EXIT(layout, 1, "layout: ");
        if (!mixed) layout->clear();
        GPTModel m(vocab, d_model, seq_len, num_heads, d_ff, n, pos, nn::ActivationType::GeLU,
                   NormType::LayerNorm, nn::PrecisionProfile{}, false, 0, false,
                   nn::WeightQuant::None, false, mixed ? 1 : 2, *layout);
        EX_EXIT(m.init(eng), 1, "CLA model init: ");
        std::mt19937_64 rng(99);
        std::uniform_int_distribution<std::size_t> tok(0, vocab - 1);
        Matrix ids(seq_len, 1);
        for (std::size_t t = 0; t < seq_len; ++t) ids.set_value_unchecked(t, 0, Scalar(tok(rng)));
        auto tokens = eng.from_matrix(ids);
        EX_EXIT(tokens, 1, "from_matrix: ");
        const std::vector<Scalar> before = forward_last_logits(eng, m, *tokens);

        nn::ModelSpec spec = nn::make_gpt_spec(vocab, d_model, seq_len, num_heads, d_ff, n, pos,
                                               nn::ActivationType::GeLU, NormType::LayerNorm, false,
                                               0, false, mixed ? 1 : 2, text);
        // 用同一结构重建一个 Model 承载该 GPTModel（保存取 Model 的参数表）
        auto bm = nn::build_gpt_model_from_spec(eng, spec);
        EX_EXIT(bm, 1, "build from spec: ");
        auto model = std::move(*bm);
        {
            auto src = m.parameters();
            auto dst = model.parameters();
            check(src.size() == dst.size(), "规格重建参数表大小一致");
            for (std::size_t i = 0; i < src.size() && i < dst.size(); ++i)
            {
                auto mm = eng.to_matrix(src[i].get());
                EX_EXIT(mm, 1, "to_matrix: ");
                EX_EXIT(eng.write(dst[i].get(), mm->span()), 1, "write: ");
            }
        }
        const std::string path = (std::filesystem::temp_directory_path() /
                                  (config.use_gpu ? "cla_gpu.nnmodel" : "cla_test.nnmodel"))
                                     .string();
        EX_EXIT(nn::save_model(path, model, spec, {}, nn::ModelRole::Model), 1, "save_model: ");
        auto saved = nn::peek_model_spec(path);
        EX_EXIT(saved, 1, "read saved spec: ");
        check(saved->as<nn::GptSpec>() && saved->as<nn::GptSpec>()->arch_layout == text,
              "saved attention layout");
        auto lm2 = nn::build_gpt_model_from_spec(eng, *saved);
        EX_EXIT(lm2, 1, "rebuild: ");
        nn::Model loaded = std::move(*lm2);
        EX_EXIT(nn::load_model(path, loaded), 1, "load_model: ");
        const std::vector<Scalar> after = forward_last_logits(eng, loaded, *tokens);
        const Scalar d = max_abs_diff(before, after);
        check(d <= 1e-5f, "保存/载入（.nnmodel）往返前向一致（max_abs=" + std::to_string(d) + "）");
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // ── 4. 逐层排布（arch-layout）：语法 / 结构 / 与 CLA 等价 / 逐层 GQA ──
    {
        // 语法：own:N 与 share；首层 share 必须被拒
        check(!nn::parse_gpt_layout("own:0,rla,share"), "CLA cannot read an RLA state");
        check(!nn::parse_gpt_layout("own:18446744073709551616"), "KV head count overflow");
        auto hybrid = nn::parse_gpt_layout("rla,own:2,share");
        check(hybrid && nn::format_gpt_layout(*hybrid) == "rla,own:2,share", "hybrid round trip");
        auto p1 = nn::parse_gpt_layout("own:4,share,share,own:2,share");
        check(p1.has_value() && p1->size() == 5 && (*p1)[1].share_kv && (*p1)[3].n_head_kv == 2,
              "arch-layout 解析 own/share");
        auto p2 = nn::parse_gpt_layout("share,own:0");
        check(!p2.has_value(), "arch-layout 首层 share 被拒");
        auto p3 = nn::parse_gpt_layout("own:abc");
        check(!p3.has_value(), "arch-layout 非法头数被拒");
        auto p4 = nn::parse_gpt_layout("own:2,,share");
        check(!p4.has_value(), "arch-layout 空条目被拒");

        // 与 cla_group=2 等价：own,share,own,share ≡ 每 2 块一组
        GPTModel a(vocab, d_model, seq_len, num_heads, d_ff, 4, PosEncodingType::Learned,
                   nn::ActivationType::GeLU, NormType::LayerNorm, nn::PrecisionProfile{}, false,
                   0, false, nn::WeightQuant::None, false, /*cla_group=*/2);
        std::vector<nn::GptLayerEntry> lay = {
            {false, 0}, {true, 0}, {false, 0}, {true, 0}};
        GPTModel b(vocab, d_model, seq_len, num_heads, d_ff, 4, PosEncodingType::Learned,
                   nn::ActivationType::GeLU, NormType::LayerNorm, nn::PrecisionProfile{}, false,
                   0, false, nn::WeightQuant::None, false, /*cla_group=*/1, lay);
        EX_EXIT(a.init(eng), 1, "a init: ");
        EX_EXIT(b.init(eng), 1, "b init: ");
        check(a.parameters().size() == b.parameters().size(),
              "arch-layout own,share,... 参数表 ≡ cla_group=2");
        check(b.layer_layout_text() == "own:0,share,own:0,share", "arch-layout 规范文本往返");

        // 逐层 GQA：每层 own:1（heads=2 → kv 头 1）应可用且前向可跑
        std::vector<nn::GptLayerEntry> lay_gqa = {{false, 1}, {false, 1}};
        GPTModel g(vocab, d_model, seq_len, num_heads, d_ff, 2, PosEncodingType::Learned,
                   nn::ActivationType::GeLU, NormType::LayerNorm, nn::PrecisionProfile{}, false,
                   0, false, nn::WeightQuant::None, false, /*cla_group=*/1, lay_gqa);
        EX_EXIT(g.init(eng), 1, "gqa layout init: ");
        std::mt19937_64 rng2(7);
        std::uniform_int_distribution<std::size_t> tok2(0, vocab - 1);
        Matrix ids2(seq_len, 1);
        for (std::size_t t = 0; t < seq_len; ++t) ids2.set_value_unchecked(t, 0, Scalar(tok2(rng2)));
        auto tk2 = eng.from_matrix(ids2);
        EX_EXIT(tk2, 1, "from_matrix: ");
        const auto lg = forward_last_logits(eng, g, *tk2);
        check(!lg.empty() && std::isfinite(lg[0]), "逐层 GQA（own:1）前向可用");

        // 规格往返：arch_layout 存进 GptSpec 并能读回
        nn::ModelSpec spec = nn::make_gpt_spec(vocab, d_model, seq_len, num_heads, d_ff, 4,
                                               PosEncodingType::Learned, nn::ActivationType::GeLU,
                                               NormType::LayerNorm, false, 0, false, 1,
                                               "own:0,share,share,own:0");
        const auto* gspec = spec.as<nn::GptSpec>();
        check(gspec != nullptr && gspec->arch_layout == "own:0,share,share,own:0",
              "make_gpt_spec 记录 arch_layout");
    }

    // ── 5. 受限上下文（@window / @window:prefix:stride）：语法节 ────────────────
    //    逐层条目可追加 @window 或 @window:prefix:stride（ContextPolicy）。
    {
        auto c1 = nn::parse_gpt_layout("own:0@4");
        check(c1 && c1->size() == 1 && c1->at(0).context == nn::ContextPolicy{4} &&
                  nn::format_gpt_layout(*c1) == "own:0@4",
              "arch-layout 往返 own:0@4");
        auto c2 = nn::parse_gpt_layout("own:2@8:4:32");
        check(c2 && c2->size() == 1 && c2->at(0).context == nn::ContextPolicy{8, 4, 32, true} &&
                  nn::format_gpt_layout(*c2) == "own:2@8:4:32",
              "arch-layout 往返 own:2@8:4:32");
        auto c3 = nn::parse_gpt_layout("rla,own:0@4,share");
        check(c3 && c3->size() == 3 && c3->at(0).attention == nn::AttentionKind::RLA &&
                  c3->at(1).context.window == 4 && c3->at(2).share_kv &&
                  nn::format_gpt_layout(*c3) == "rla,own:0@4,share",
              "arch-layout 往返 rla,own:0@4,share");
        check(!nn::parse_gpt_layout("own:0@0"), "arch-layout window 必须为正（own:0@0 被拒）");
    }

    // ── 6. 受限上下文等价节：整段 forward ≡ 逐 token 增量解码 ──────────────────
    //    batch=2 + 末样本对拍（仿上方 CLA 解码节结构）；layout 含 @ 上下文。
    for (const std::string layout_text : {"own:0@4", "own:0@2:1:3", "rla@3", "rla@2:1:3",
                                          "own:0@2,share@5", "own:0@3,share", "own:0,share@2"})
    {
        auto parsed = nn::parse_gpt_layout(layout_text);
        EX_EXIT(parsed, 1, "context layout: ");
        // GPTModel 构造期断言 layout 项数 == num_layers：同一上下文条目重复到 2 层
        std::vector<nn::GptLayerEntry> layout;
        for (std::size_t i = 0; i < 2; ++i)
            layout.push_back(parsed->at(i % parsed->size()));
        GPTModel m(vocab, d_model, seq_len, num_heads, d_ff, 2, PosEncodingType::RoPE,
                   nn::ActivationType::GeLU, NormType::LayerNorm, nn::PrecisionProfile{}, false, 0,
                   false, nn::WeightQuant::None, false, /*cla_group=*/1, std::move(layout));
        EX_EXIT(m.init(eng), 1, "context model init: ");

        std::mt19937_64 rng(31337);
        std::uniform_int_distribution<std::size_t> tok(0, vocab - 1);
        Matrix ids(seq_len, 2);
        for (std::size_t t = 0; t < seq_len; ++t)
            for (std::size_t j = 0; j < 2; ++j)
                ids.set_value_unchecked(t, j, Scalar(tok(rng)));
        auto tokens = eng.from_matrix(ids);
        EX_EXIT(tokens, 1, "from_matrix: ");

        const std::vector<Scalar> full_last = forward_last_logits(eng, m, *tokens);

        auto states = m.create_decode_states(eng);
        EX_EXIT(states, 1, "decode states: ");
        auto& [k_caches, v_caches] = *states;
        std::vector<Scalar> step_last;
        for (std::size_t t = 0; t < seq_len; ++t)
        {
            auto lg = m.forward_step(eng, static_cast<std::size_t>(ids.at_unchecked(t, 1)), t,
                                     k_caches, v_caches, t);
            if (!lg)
            {
                std::cout << "  forward_step failed: " << lg.error().message << "\n";
                ++g_failures;
                break;
            }
            auto lm = eng.to_matrix(*lg);
            if (!lm)
            {
                ++g_failures;
                break;
            }
            step_last.assign(lm->rows(), Scalar{0});
            for (std::size_t r = 0; r < lm->rows(); ++r)
                step_last[r] = lm->at_unchecked(r, 0);
        }
        const Scalar d = max_abs_diff(full_last, step_last);
        check(d <= 1e-3f, "受限上下文解码：forward_step 末列 ≡ forward 末列（" + layout_text +
                              "，max_abs=" + std::to_string(d) + "）");
    }

    // Generation must sample from the entire current window (including the oldest
    // token at capacity), and match independent full causal forward after rollover.
    // Use two samples for the reference, with the prompt in the second column.
    for (const std::string layout_text : {"own:1,own:1", "rla,own:1,share", "rla,rla"})
    {
        constexpr std::size_t window = 8;
        constexpr std::size_t generated_count = 4;
        auto layout = nn::parse_gpt_layout(layout_text);
        EX_EXIT(layout, 1, "generation layout: ");
        GPTModel m(vocab, d_model, window, num_heads, d_ff, layout->size(),
                   PosEncodingType::RoPE, nn::ActivationType::GeLU, NormType::LayerNorm,
                   nn::PrecisionProfile{}, false, 0, false, nn::WeightQuant::None, false, 1,
                   *layout);
        EX_EXIT(m.init(eng), 1, "generation model init: ");
        nn::SamplingConfig sampling;
        sampling.temperature = 0;
        std::mt19937_64 rng(10483);
        std::uniform_int_distribution<std::size_t> token(0, vocab - 1);
        for (const std::size_t length : {1u, 7u, 8u, 9u, 16u})
        {
            bool matches = true;
            for (std::size_t trial = 0; trial < 3; ++trial)
            {
                std::vector<std::size_t> prompt(length);
                for (auto& t : prompt) t = token(rng);
                auto actual = m.generate(eng, prompt, generated_count, sampling);
                EX_EXIT(actual, 1, "generation: ");
                std::vector<std::size_t> context = prompt;
                std::vector<std::size_t> expected;
                for (std::size_t step = 0; step < generated_count; ++step)
                {
                    const std::size_t keep = std::min(context.size(), window);
                    Matrix ids(window, 2);
                    for (std::size_t j = 0; j < window; ++j)
                    {
                        ids.set_value_unchecked(j, 0, Scalar{0});
                        ids.set_value_unchecked(j, 1, j < keep ?
                            Scalar(context[context.size() - keep + j]) : Scalar{0});
                    }
                    auto tokens = eng.from_matrix(ids);
                    EX_EXIT(tokens, 1, "generation reference input: ");
                    auto logits = m.forward(*tokens);
                    EX_EXIT(logits, 1, "generation reference forward: ");
                    auto host = eng.to_matrix(*logits);
                    EX_EXIT(host, 1, "generation reference logits: ");
                    const std::size_t col = window + keep - 1;
                    std::size_t best = 0;
                    for (std::size_t r = 1; r < vocab; ++r)
                        if (host->at_unchecked(r, col) > host->at_unchecked(best, col)) best = r;
                    expected.push_back(best);
                    context.push_back(best);
                }
                matches &= *actual == expected;
            }
            check(matches, "generation rollover: " + layout_text +
                           " prompt length=" + std::to_string(length));
        }
        auto empty = m.generate(eng, {}, 1, sampling);
        check(!empty, "generation rejects an empty prompt");
        auto zero = m.generate(eng, {}, 0, sampling);
        check(zero && zero->empty(), "zero-token request does not require a prompt");
    }

    // A gradient on the last token cannot flow through masked keys or across samples.
    // Include the old half-window dispatch boundary at T=512, plus a longer
    // sequence that still takes the Full tiled path. Exercise the exact mask
    // on both sides of the old cliff rather than assuming performance means correctness.
    const std::vector<std::pair<std::size_t, nn::ContextPolicy>> context_cases = {
        {8, {3, 1, 5, true}}, {65, {3, 1, 5, true}},
        {512, {255}}, {512, {256}}, {512, {257}}, {513, {3, 1, 5, true}}};
    for (const auto& [length, policy] : context_cases)
    {
        nn::CausalSelfAttention full(d_model, num_heads, length, length, PosEncodingType::RoPE,
                                     false, NormType::LayerNorm, 0, nn::WeightQuant::None, false,
                                     false, policy);
        nn::ReLULinearAttention linear(d_model, num_heads, length, true, PosEncodingType::RoPE,
                                       policy);
        for (nn::DecoderAttention* layer : std::vector<nn::DecoderAttention*>{&full, &linear})
        {
            // RLA is not changed by the Full tile dispatch adjustment.
            if (length >= 512 && layer == &linear) continue;
            EX_EXIT(layer->init(eng), 1, "context grad init");
            Matrix x(d_model, 2 * length), dy(d_model, 2 * length);
            std::vector<std::size_t> docs(2 * length, 1);
            docs[length] = 0; // even a pinned prefix is invisible across documents
            layer->set_doc_ids(docs);
            for (std::size_t r = 0; r < d_model; ++r)
                for (std::size_t c = 0; c < 2 * length; ++c)
                {
                    x.set_value_unchecked(r, c, std::sin(Scalar(1 + r * 7 + c)));
                    dy.set_value_unchecked(r, c, c == 2 * length - 1 ? Scalar{1} : Scalar{0});
                }
            auto input = eng.from_matrix(x);
            auto grad = eng.from_matrix(dy);
            EX_EXIT(input, 1, "context input");
            EX_EXIT(grad, 1, "context grad");
            EX_EXIT(layer->forward(*input), 1, "context forward");
            auto dx = layer->backward(*grad);
            EX_EXIT(dx, 1, "context backward");
            auto host = eng.to_matrix(*dx);
            EX_EXIT(host, 1, "context dx");
            bool isolated = true;
            Scalar magnitude = 0;
            for (std::size_t r = 0; r < d_model; ++r)
                for (std::size_t c = 0; c < 2 * length; ++c)
                {
                    const auto v = std::fabs(host->at_unchecked(r, c));
                    isolated &= std::isfinite(v);
                    if (c <= length || !policy.visible(length - 1, c - length))
                        isolated &= v < 1e-6f;
                    else magnitude += v;
                }
            check(isolated && magnitude > 0,
                  std::string(layer->layer_name()) +
                      " context gradient isolation seq=" + std::to_string(length) +
                      " window=" + std::to_string(policy.window));
        }
    }

    // Context policies work with RLA and ALiBi Full Attention.
    {
        nn::GptConfig cfg;
        cfg.num_layers = 1;
        cfg.pos_enc = PosEncodingType::RoPE;
        cfg.arch_layout = "rla@4";
        check(!!nn::build_gpt_model(eng, cfg), "RLA accepts restricted context");
        cfg.arch_layout = "own:0@4";
        cfg.pos_enc = PosEncodingType::ALiBi;
        check(!!nn::build_gpt_model(eng, cfg), "Full layer accepts restricted context with ALiBi");
        cfg.pos_enc = PosEncodingType::RoPE;
        check(!!nn::build_gpt_model(eng, cfg), "own:0@4 with RoPE builds successfully");
    }

    std::printf("\ncla_test: %d failure(s)\n", g_failures);
    return g_failures != 0 ? 1 : 0;
}
