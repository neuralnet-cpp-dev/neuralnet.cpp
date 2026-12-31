// ── attn_test — Attention 合并测试 ──────────────────────────────────────────
// 合并：attn_gradcheck + attn_consistency_test + attn_w_batch_test
// 覆盖：CausalSelfAttention 梯度检查 / forward vs forward_step 一致性 /
//       多头多 batch W 表达式行号回归 /
//       MHA 双向语义探针（fold 掩码回归钉子）+ CPU/GPU 一致性
// ───────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <cstdio>
#include <iostream>

#define main test_attn_gradcheck
// ── prelude（聚合体头提升）───────────────────────────────────────
// 下方首个嵌套 .cpp 起即出现 import；MSVC 模块消费方对「import 之后再
// 文本 include 同一头」不合并实体（C2953/C2572 族，上游 microsoft/STL
// #6436 同类）。故把 flatten（本文件+全部嵌套 .cpp）的头在此先行包含；
// include guard 幂等，clang/GCC 路径无害。改动此块须同步嵌套文件的头集合。
#include <array>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <string_view>
#include "test_common.hpp"
// 聚合体必须在此（任何嵌套子用例的文本 include 之前）自带全域 import：
// 本 wrapper 把多个子用例展平成一个 TU，子用例历史上的依赖面由公共头兜底，
// 单看各自 import 列表推不出真实面（见 CMakeLists 的 nn_source_modules）。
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
#include <algorithm>
#include <iomanip>
#include <memory>
#include <vector>

#include "attn_gradcheck.cpp"
#undef main

#define main test_attn_consistency
#include "attn_consistency_test.cpp"
#undef main

#define main test_attn_w_batch
#include "attn_w_batch_test.cpp"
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
#undef main

// ── MHA 双向语义探针（回归钉子）──────────────────────────────────
// ⚠ 约束：MHA 默认掩码必须为 Plain（双向）；默认树设为 Causal 会静默
//   因果遮蔽双向注意力（MultiHeadAttention 本应双向无掩码）。本探针钉住
//   该约束。
// 探针：仅扰动输入的"未来"列（同 batch 内 t=seq-1），位置 0 的输出必须
//   变化（双向可见）；因果掩码下位置 0 只见自己 → 输出逐位不变 → 失败。
// CSA 阴性对照：同一扰动下因果层位置 0 输出必须**不变**（证明探针本身
//   具备区分力，而非恒真）。附带 CPU/GPU forward+backward 一致性——GPU
//   侧同时覆盖 Plain fold key 与 MHA 裸 S 重算表达式的注册表登记
//   （miss 会硬报错）。
static int mha_bidirectional_probe()
{
    int failures = 0;
    auto cpu_res = nn::cli::create_engine(nn::cli::EngineConfig{}, std::cout);
    EX_EXIT(cpu_res, 1, "MHA probe: CPU 引擎创建失败\n");
    nn::ComputeEngine& cpu = **cpu_res;

    const std::size_t d_model = 16, heads = 2, seq = 4, batch = 2;
    const std::size_t total = batch * seq;
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<nn::Scalar> dist(-1, 1);

    nn::Matrix x1(d_model, total);
    for (std::size_t i = 0; i < x1.size(); ++i)
        x1.span()[i] = dist(rng);
    nn::Matrix x2(d_model, total);          // 仅扰动 (b0, t=seq-1) 一列
    for (std::size_t i = 0; i < x2.size(); ++i)
        x2.span()[i] = x1.span()[i];
    for (std::size_t r = 0; r < d_model; ++r)
        x2.span()[r * total + (seq - 1)] = dist(rng);

    // 位置 0 输出的扰动敏感度（d_model 行 × 第 0 列）
    const auto col0_delta = [](const nn::Matrix& a, const nn::Matrix& b)
    {
        nn::Scalar m = 0;
        for (std::size_t r = 0; r < a.rows(); ++r)
        {
            const nn::Scalar d = std::fabs(a.span()[r * a.cols()] - b.span()[r * b.cols()]);
            if (d > m) m = d;
        }
        return m;
    };

    // ── CPU 半场：MHA 必须敏感（双向），CSA 必须不敏感（因果阴性对照）──
    nn::MultiHeadAttention attn_c(d_model, heads, seq);
    EX_EXIT(attn_c.init(cpu), 1, "MHA cpu init: ");
    auto t1 = cpu.from_matrix(x1);
    auto t2 = cpu.from_matrix(x2);
    if (!t1 || !t2)
    {
        std::cerr << "MHA probe: from_matrix failed\n";
        return 1;
    }
    auto y1 = attn_c.forward(*t1);
    auto y2 = attn_c.forward(*t2);
    if (!y1 || !y2)
    {
        std::cerr << "MHA probe forward: " << (!y1 ? y1.error().message : y2.error().message)
                  << "\n";
        return 1;
    }
    auto m1 = cpu.to_matrix(*y1);
    auto m2 = cpu.to_matrix(*y2);
    if (!m1 || !m2)
    {
        std::cerr << "MHA probe: to_matrix failed\n";
        return 1;
    }
    const nn::Scalar d_mha = col0_delta(*m1, *m2);
    const bool mha_ok = d_mha > 1e-5f;
    std::cout << "  MHA 双向探针(改未来列→位置0须变): delta=" << d_mha
              << (mha_ok ? " ✅" : " ❌ 疑似因果掩码回归") << "\n";
    if (!mha_ok) ++failures;

    nn::CausalSelfAttention attn_cs_c(d_model, heads, seq, seq, nn::PosEncodingType::Learned);
    EX_EXIT(attn_cs_c.init(cpu), 1, "CSA cpu init: ");
    auto cy1 = attn_cs_c.forward(*t1);
    auto cy2 = attn_cs_c.forward(*t2);
    if (!cy1 || !cy2)
    {
        std::cerr << "CSA probe forward failed\n";
        return 1;
    }
    auto cm1 = cpu.to_matrix(*cy1);
    auto cm2 = cpu.to_matrix(*cy2);
    if (!cm1 || !cm2)
    {
        std::cerr << "CSA probe: to_matrix failed\n";
        return 1;
    }
    const nn::Scalar d_csa = col0_delta(*cm1, *cm2);
    const bool csa_ok = d_csa < 1e-5f;
    std::cout << "  CSA 因果阴性对照(位置0须不变): delta=" << d_csa
              << (csa_ok ? " ✅" : " ❌ 探针失效(扰动列未命中)") << "\n";
    if (!csa_ok) ++failures;

    // ── GPU 半场（可用时）：探针 + 一致性 + backward 注册表命中 ─────────
    nn::cli::EngineConfig gcfg;
    gcfg.use_gpu = true;
    auto gpu_res = nn::cli::create_engine(gcfg, std::cout);
    if (!gpu_res)
    {
        std::cout << "  GPU 不可用，跳过 GPU 半场: " << gpu_res.error().message << "\n";
        return failures;
    }
    nn::ComputeEngine& gpu = **gpu_res;
    nn::MultiHeadAttention attn_g(d_model, heads, seq);
    EX_EXIT(attn_g.init(gpu), 1, "MHA gpu init: ");
    {   // 权重同步：CPU 随机 → GPU
        auto pc = attn_c.parameters();
        auto pg = attn_g.parameters();
        for (std::size_t i = 0; i < pc.size(); ++i)
        {
            auto cm = cpu.to_matrix(pc[i].get());
            EX_EXIT(cm, 1, "to_matrix cpu failed\n");
            auto cp = gpu.write(pg[i].get(), cm->span());
            EX_EXIT(cp, 1, "write gpu failed: ");
        }
    }
    auto g1 = gpu.from_matrix(x1);
    auto g2 = gpu.from_matrix(x2);
    if (!g1 || !g2)
    {
        std::cerr << "MHA probe gpu from_matrix failed\n";
        return 1;
    }
    auto gy1 = attn_g.forward(*g1);     // 覆盖 GPU Plain fold key
    auto gy2 = attn_g.forward(*g2);     // GPU 双向探针
    if (!gy1 || !gy2)
    {
        std::cerr << "MHA GPU forward FAILED: "
                  << (!gy1 ? gy1.error().message : gy2.error().message) << "\n";
        return 1;
    }
    auto gm1 = gpu.to_matrix(*gy1);
    auto gm2 = gpu.to_matrix(*gy2);
    if (!gm1 || !gm2)
    {
        std::cerr << "MHA gpu to_matrix failed\n";
        return 1;
    }
    const nn::Scalar d_gpu = col0_delta(*gm1, *gm2);
    const bool gpu_ok = d_gpu > 1e-5f;
    std::cout << "  MHA GPU 双向探针: delta=" << d_gpu
              << (gpu_ok ? " ✅" : " ❌ GPU 疑似因果掩码回归") << "\n";
    if (!gpu_ok) ++failures;

    nn::Scalar max_abs = 0;
    for (std::size_t i = 0; i < m1->size(); ++i)
    {
        const nn::Scalar d = std::fabs(m1->span()[i] - gm1->span()[i]);
        if (d > max_abs) max_abs = d;
    }
    const bool cons_ok = max_abs <= 1e-3f;
    std::cout << "  MHA CPU/GPU forward 一致性: max_abs=" << max_abs << (cons_ok ? " ✅" : " ❌")
              << "\n";
    if (!cons_ok) ++failures;

    // backward 一致性：两侧最后 forward 对齐为同一输入后反传同一梯度
    // （GPU 侧触发 MHA 裸 S 重算表达式——scan 注册表登记的验针）
    auto b1c = attn_c.forward(*t1);
    auto b1g = attn_g.forward(*g1);
    if (!b1c || !b1g)
    {
        std::cerr << "MHA re-forward failed\n";
        return 1;
    }
    nn::Matrix gm(d_model, total);
    for (std::size_t i = 0; i < gm.size(); ++i)
        gm.span()[i] = dist(rng);
    auto tg_c = cpu.from_matrix(gm);
    auto tg_g = gpu.from_matrix(gm);
    if (!tg_c || !tg_g)
    {
        std::cerr << "grad from_matrix failed\n";
        return 1;
    }
    auto bc = attn_c.backward(*tg_c);
    auto bg = attn_g.backward(*tg_g);
    if (!bc || !bg)
    {
        std::cerr << "MHA backward FAILED: " << (!bc ? bc.error().message : bg.error().message)
                  << "\n";
        return 1;
    }
    auto bcm = cpu.to_matrix(*bc);
    auto bgm = gpu.to_matrix(*bg);
    if (!bcm || !bgm)
    {
        std::cerr << "backward to_matrix failed\n";
        return 1;
    }
    nn::Scalar bmax = 0;
    for (std::size_t i = 0; i < bcm->size(); ++i)
    {
        const nn::Scalar d = std::fabs(bcm->span()[i] - bgm->span()[i]);
        if (d > bmax) bmax = d;
    }
    const bool bok = bmax <= 1e-3f;
    std::cout << "  MHA CPU/GPU backward 一致性: max_abs=" << bmax << (bok ? " ✅" : " ❌") << "\n";
    if (!bok) ++failures;

    return failures;
}

// ── GQA 反向探针：CPU/GPU 一致性 + 归一化路径覆盖 ─────────────────────
// fold v3 反向在 GQA 下先把 K/V 展开到满头、算完再 fold_kv 归并；本探针
// 用 n_head_kv=1（MQA，最激进的共享）同时比对 grad_x 与全部参数梯度，
// 覆盖展开索引表、转置收缩 fold 与归并三段。RoPE 一并覆盖（旋转在反向
// 的补乘顺序错误只在 GQA+RoPE 组合下暴露）。
static int gqa_bwd_parity_probe()
{
    auto cpu_res = nn::cli::create_engine(nn::cli::EngineConfig{}, std::cout);
    EX_EXIT(cpu_res, 1, "GQA probe: CPU 引擎创建失败\n");
    nn::ComputeEngine& cpu = **cpu_res;

    nn::cli::EngineConfig gcfg;
    gcfg.use_gpu = true;
    auto gpu_res = nn::cli::create_engine(gcfg, std::cout);
    if (!gpu_res)
    {
        std::cout << "  GPU 不可用，跳过 GQA 反向探针\n";
        return 0;
    }
    nn::ComputeEngine& gpu = **gpu_res;

    const std::size_t d_model = 16, heads = 2, seq = 4, batch = 2, kv = 1;
    const std::size_t total = batch * seq;
    nn::CausalSelfAttention ac(d_model, heads, seq, seq, nn::PosEncodingType::RoPE,
                               /*subln=*/false, nn::NormType::LayerNorm, kv);
    nn::CausalSelfAttention ag(d_model, heads, seq, seq, nn::PosEncodingType::RoPE,
                               /*subln=*/false, nn::NormType::LayerNorm, kv);
    EX_EXIT(ac.init(cpu), 1, "GQA cpu init: ");
    EX_EXIT(ag.init(gpu), 1, "GQA gpu init: ");

    { // 权重同步 CPU → GPU
        auto pc = ac.parameters();
        auto pg = ag.parameters();
        if (pc.size() != pg.size()) { std::cout << "  GQA 参数数不一致 ❌\n"; return 1; }
        for (std::size_t i = 0; i < pc.size(); ++i)
        {
            auto cm = cpu.to_matrix(pc[i].get());
            EX_EXIT(cm, 1, "GQA to_matrix cpu failed\n");
            EX_EXIT(gpu.write(pg[i].get(), cm->span()), 1, "GQA write gpu failed: ");
        }
    }

    std::mt19937_64 rng(2024);
    std::uniform_real_distribution<nn::Scalar> dist(-1, 1);
    nn::Matrix x_m(d_model, total);
    nn::Matrix go_m(d_model, total);
    for (std::size_t i = 0; i < x_m.size(); ++i) x_m.span()[i] = dist(rng);
    for (std::size_t i = 0; i < go_m.size(); ++i) go_m.span()[i] = dist(rng);
    auto xc = cpu.from_matrix(x_m);
    auto xg = gpu.from_matrix(x_m);
    auto gc = cpu.from_matrix(go_m);
    auto gg = gpu.from_matrix(go_m);
    if (!xc || !xg || !gc || !gg) { std::cout << "  GQA from_matrix failed ❌\n"; return 1; }

    EX_EXIT(ac.forward(*xc), 1, "GQA cpu forward: ");
    EX_EXIT(ag.forward(*xg), 1, "GQA gpu forward: ");
    auto bc = ac.backward(*gc);
    auto bg = ag.backward(*gg);
    if (!bc || !bg)
    {
        std::cout << "  GQA backward FAILED: "
                  << (!bc ? bc.error().message : bg.error().message) << " ❌\n";
        return 1;
    }

    nn::Scalar max_abs = 0;
    const auto acc = [&](const nn::Matrix& a, const nn::Matrix& b)
    {
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const nn::Scalar d = std::fabs(a.span()[i] - b.span()[i]);
            if (d > max_abs) max_abs = d;
        }
    };
    {
        auto cm = cpu.to_matrix(*bc);
        auto gm = gpu.to_matrix(*bg);
        if (!cm || !gm) { std::cout << "  GQA to_matrix failed ❌\n"; return 1; }
        acc(*cm, *gm);
    }
    auto pgrads_c = ac.param_gradients();
    auto pgrads_g = ag.param_gradients();
    for (std::size_t i = 0; i < pgrads_c.size(); ++i)
    {
        auto cm = cpu.to_matrix(pgrads_c[i].get());
        auto gm = gpu.to_matrix(pgrads_g[i].get());
        if (!cm || !gm) { std::cout << "  GQA param grad to_matrix failed ❌\n"; return 1; }
        acc(*cm, *gm);
    }
    const bool ok = max_abs <= 1e-3f;
    std::cout << "  GQA(MQA) CPU/GPU backward+param 一致性: max_abs=" << max_abs
              << (ok ? " ✅" : " ❌") << "\n";
    return ok ? 0 : 1;
}

int main(int argc, char* argv[])
{
    int failures = 0;
    // 77 = 子测试因 GPU 不可用而跳过（ctest SKIP 约定），不计入失败
    const auto add = [&failures](int r)
    {
        if (r != 77) failures += r;
    };

    std::puts("=== attn_gradcheck (CausalSelfAttention numerical) ===");
    add(test_attn_gradcheck(argc, argv));
    { // Doc / AlibiDoc backward 覆盖：本段专门跑 CausalDocScoreMask /
        //   CausalAlibiDocScoreMask 分支的梯度（仅 forward 通过不足以验证——
        //   梯度跨文档串扰 forward 抓不住）；默认 learned+doc 与
        //   alibi+doc 各跑一遍数值梯度
        char n0[] = "attn_gradcheck", n1[] = "--doc", n2[] = "--pos-enc", n3[] = "alibi";
        char* av_doc[] = {n0, n1};
        char* av_adoc[] = {n0, n2, n3, n1};
        std::puts("--- gradcheck: doc variant ---");
        add(test_attn_gradcheck(2, av_doc));
        std::puts("--- gradcheck: alibi+doc variant ---");
        add(test_attn_gradcheck(4, av_adoc));
        // GQA(MQA) 数值梯度：覆盖反向 fold 的满头展开 + fold_kv 归并
        std::puts("--- gradcheck: GQA(MQA) variant ---");
        char n4[] = "attn_gradcheck", n5[] = "--n-head-kv", n6[] = "1";
        char* av_gqa[] = {n4, n5, n6};
        add(test_attn_gradcheck(3, av_gqa));
    }

    std::puts("=== gqa_bwd_parity (GQA CPU/GPU backward) ===");
    failures += gqa_bwd_parity_probe();

    std::puts("=== attn_consistency (forward vs forward_step) ===");
    add(test_attn_consistency(argc, argv));

    std::puts("=== attn_w_batch (multi-head multi-batch regression) ===");
    add(test_attn_w_batch(argc, argv));

    std::puts("=== mha_bidirectional (fold mask regression pin) ===");
    failures += mha_bidirectional_probe();

    std::printf("\nattn_test: %d failure(s)\n", failures);
    return failures != 0 ? 1 : 0;
}
