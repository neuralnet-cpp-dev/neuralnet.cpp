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
// 用法：cla_test [--seq N] [--layers N]
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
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

// 整段 forward 的末列 logits（batch=1：cols = seq）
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
        if (d > m) m = d;
    }
    return m;
}
} // namespace

int main(int argc, char* argv[])
{
    std::size_t seq_len = 8;
    std::size_t num_layers = 2;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--seq" && i + 1 < argc)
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
            std::cout << "用法: cla_test [--seq N] [--layers N]\n";
            return 0;
        }
    }

    auto eng_r = nn::cli::create_engine(nn::cli::EngineConfig{}, std::cout);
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

    // ── 2. 解码共享 cache：forward_step 末列 ≡ 整段 forward 末列 ────────
    {
        GPTModel m(vocab, d_model, seq_len, num_heads, d_ff, num_layers,
                   PosEncodingType::Learned, nn::ActivationType::GeLU, NormType::LayerNorm,
                   nn::PrecisionProfile{}, false, 0, false, nn::WeightQuant::None, false,
                   /*cla_group=*/2);
        EX_EXIT(m.init(eng), 1, "CLA model init: ");

        std::mt19937_64 rng(4242);
        std::uniform_int_distribution<std::size_t> tok(0, vocab - 1);
        Matrix ids(seq_len, 1); // batch=1
        for (std::size_t t = 0; t < seq_len; ++t) ids.set_value_unchecked(t, 0, Scalar(tok(rng)));
        auto tokens = eng.from_matrix(ids);
        EX_EXIT(tokens, 1, "from_matrix: ");

        const std::vector<Scalar> full_last = forward_last_logits(eng, m, *tokens);

        // 逐 token 增量：cache 与 generate 同一分配口径（跟随块共享组长的 cache）
        std::vector<Tensor> k_caches, v_caches;
        k_caches.reserve(num_layers);
        v_caches.reserve(num_layers);
        for (std::size_t i = 0; i < num_layers; ++i)
        {
            if (i % 2 != 0)
            {
                Tensor kc = k_caches[i - 1];
                Tensor vc = v_caches[i - 1];
                k_caches.push_back(std::move(kc));
                v_caches.push_back(std::move(vc));
                continue;
            }
            k_caches.push_back(eng.create_tensor(seq_len, d_model, nn::Precision::F32));
            v_caches.push_back(eng.create_tensor(seq_len, d_model, nn::Precision::F32));
        }
        std::vector<Scalar> step_last;
        for (std::size_t t = 0; t < seq_len; ++t)
        {
            auto lg = m.forward_step(eng, static_cast<std::size_t>(ids.at_unchecked(t, 0)), t,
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

    // ── 3. 保存/载入：.nnmodel 往返后 forward 一致 ──────────────────────
    {
        GPTModel m(vocab, d_model, seq_len, num_heads, d_ff, num_layers,
                   PosEncodingType::Learned, nn::ActivationType::GeLU, NormType::LayerNorm,
                   nn::PrecisionProfile{}, false, 0, false, nn::WeightQuant::None, false,
                   /*cla_group=*/2);
        EX_EXIT(m.init(eng), 1, "CLA model init: ");
        std::mt19937_64 rng(99);
        std::uniform_int_distribution<std::size_t> tok(0, vocab - 1);
        Matrix ids(seq_len, 1);
        for (std::size_t t = 0; t < seq_len; ++t) ids.set_value_unchecked(t, 0, Scalar(tok(rng)));
        auto tokens = eng.from_matrix(ids);
        EX_EXIT(tokens, 1, "from_matrix: ");
        const std::vector<Scalar> before = forward_last_logits(eng, m, *tokens);

        nn::ModelSpec spec = nn::make_gpt_spec(vocab, d_model, seq_len, num_heads, d_ff, num_layers,
                                               PosEncodingType::Learned, nn::ActivationType::GeLU,
                                               NormType::LayerNorm, false, 0, false,
                                               /*cla_group=*/2);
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
        const std::string path = (std::filesystem::temp_directory_path() / "cla_test.nnmodel").string();
        EX_EXIT(nn::save_model(path, model, spec, {}, nn::ModelRole::Model), 1, "save_model: ");
        auto lm2 = nn::build_gpt_model_from_spec(eng, spec);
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

    std::printf("\ncla_test: %d failure(s)\n", g_failures);
    return g_failures != 0 ? 1 : 0;
}
