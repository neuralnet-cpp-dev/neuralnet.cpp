// ── Attention 一致性验证：forward vs forward_step ──────────────────────────
//
// 目的：验证 KV cache 增量推理（forward_step）与整段推理（forward）在相同
//       输入下产生相同的输出——两者一致即证明两条推理路径语义等价。
//
// 原理：
//   - forward: 输入整段 token 序列，带因果掩码，输出 (vocab, seq) logits
//   - forward_step: 逐 token 增量推理，KV cache 复用前文，输出 (vocab, 1) logits
//   - forward 在位置 i 的 logits（带因果掩码，只能看到 0..i）
//     应与 forward_step 在 cur_len=i 时的 logits 完全一致
//
// 用法：attn_consistency_test [--gpu] [--seq N] [--layers N]
//   --gpu       启用 GPU（Vulkan）
//   --seq N     测试序列长度（默认 16）
//   --layers N  Transformer 层数（默认 2）
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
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
using nn::PosEncodingType;
using nn::Scalar;
using nn::Tensor;


namespace
{

// ── 辅助：从 (vocab, seq) logits 矩阵取第 col 列 → 向量 ──
std::vector<Scalar> extract_logits_column(const Matrix& logits, std::size_t col)
{
    const std::size_t vocab = logits.rows();
    std::vector<Scalar> out(vocab);
    for (std::size_t v = 0; v < vocab; ++v)
        out[v] = logits.at_unchecked(v, col);
    return out;
}

// ── 辅助：从 (vocab, 1) logits 矩阵取第 0 列 → 向量 ──
std::vector<Scalar> extract_logits_single(const Matrix& logits)
{ return extract_logits_column(logits, 0); }

// ── 辅助：两个向量的最大绝对差 ──
Scalar max_abs_diff(const std::vector<Scalar>& a, const std::vector<Scalar>& b)
{
    Scalar m = Scalar{0};
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        Scalar d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ── 辅助：打印向量前 N 个元素 ──
void print_vec_head(const std::vector<Scalar>& v, std::size_t n = 8)
{
    std::cout << "[";
    const std::size_t m = std::min(n, v.size());
    for (std::size_t i = 0; i < m; ++i)
    {
        std::cout << std::scientific << std::setprecision(4) << v[i];
        if (i + 1 < m) std::cout << ", ";
    }
    if (v.size() > m) std::cout << ", ...";
    std::cout << "]";
}

// ── 单引擎一致性测试 ──
// 返回 true 表示通过（forward 与 forward_step 输出一致）
// use_rec_window：把整段 forward 与逐步 forward_step 各自包进一次
// begin_batch/end_batch（GPU 录制窗）。它与样本 batch 无关——forward_step 的
// 接口就是"单序列、单 token"，故本函数恒为样本数 1；batch>1 覆盖见
// test_batch_isolation。
bool test_consistency(ComputeEngine& engine, const std::string& engine_name, std::size_t seq_len,
                      std::size_t num_layers, PosEncodingType pos_enc,
                      const std::string& pos_enc_name, bool use_rec_window = true)
{
    // 模型超参（小规模，加速测试）
    const std::size_t vocab_size = 100;
    const std::size_t d_model = 32;
    const std::size_t num_heads = 4;
    const std::size_t d_ff = 64;

    std::cout << "\n────────────────────────────────────────────────────────\n"
              << "引擎: " << engine_name << " | 位置编码: " << pos_enc_name << " | seq=" << seq_len
              << " | layers=" << num_layers << " | 录制窗=" << (use_rec_window ? "on" : "off")
              << "\n"
              << "────────────────────────────────────────────────────────\n";

    // ── 1. 构建模型 ──
    std::cout << "[1/4] 构建 GPTModel..." << std::flush;
    GPTModel model(vocab_size, d_model, seq_len, num_heads, d_ff, num_layers, pos_enc);
    {
        auto r = model.init(engine);
        if (!r)
        {
            std::cerr << "GPTModel init 失败: " << r.error().message << "\n";
            return false;
        }
    }
    std::cout << " 完成\n";

    // ── 2. 生成随机 token 序列 ──
    std::cout << "[2/4] 生成随机 token 序列..." << std::flush;
    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<std::size_t> tok_dist(0, vocab_size - 1);
    std::vector<std::size_t> tokens(seq_len);
    for (auto& t : tokens)
        t = tok_dist(rng);
    std::cout << " 完成 (tokens:";
    for (std::size_t i = 0; i < std::min<std::size_t>(8, seq_len); ++i)
        std::cout << " " << tokens[i];
    if (seq_len > 8) std::cout << " ...";
    std::cout << ")\n";

    // ── 3. 整段 forward ──
    std::cout << "[3/4] 运行 forward（整段推理）..." << std::flush;
    Matrix tok_mat(seq_len, 1);
    for (std::size_t t = 0; t < seq_len; ++t)
        tok_mat.set_value_unchecked(t, 0, static_cast<Scalar>(tokens[t]));
    auto tok_t = engine.from_matrix(tok_mat);
    if (!tok_t)
    {
        std::cout << "\n  ❌ from_matrix 失败: " << tok_t.error().message << "\n";
        return false;
    }

    if (use_rec_window)
    {
        auto begin_batch_r = engine.begin_batch();
        if (!begin_batch_r)
        {
            std::cout << "\n  ❌ begin_batch 失败: " << begin_batch_r.error().message << "\n";
            return false;
        }
    }
    auto fwd_r = model.forward(*tok_t);
    if (!fwd_r)
    {
        std::cout << "\n  ❌ forward 失败: " << fwd_r.error().message << "\n";
        return false;
    }
    if (use_rec_window)
    {
        auto end_batch_r = engine.end_batch();
        if (!end_batch_r)
        {
            std::cout << "\n  ❌ end_batch 失败: " << end_batch_r.error().message << "\n";
            return false;
        }
    }

    auto fwd_logits_m = engine.to_matrix(*fwd_r);
    if (!fwd_logits_m)
    {
        std::cout << "\n  ❌ to_matrix 失败: " << fwd_logits_m.error().message << "\n";
        return false;
    }
    std::cout << " 完成 (logits: " << fwd_logits_m->rows() << " × " << fwd_logits_m->cols()
              << ")\n";

    // ── 4. 逐 token forward_step ──
    std::cout << "[4/4] 运行 forward_step（增量推理）并对比..." << std::flush;

    // 预分配 KV cache
    std::vector<Tensor> k_caches, v_caches;
    k_caches.reserve(num_layers);
    v_caches.reserve(num_layers);
    for (std::size_t i = 0; i < num_layers; ++i)
    {
        k_caches.push_back(engine.create_tensor(seq_len, d_model));
        v_caches.push_back(engine.create_tensor(seq_len, d_model));
        auto r1 = engine.zero(k_caches.back());
        if (!r1)
        {
            std::cout << "\n  ❌ zero(k_cache) 失败\n";
            return false;
        }
        auto r2 = engine.zero(v_caches.back());
        if (!r2)
        {
            std::cout << "\n  ❌ zero(v_cache) 失败\n";
            return false;
        }
    }

    Scalar total_max_diff = Scalar{0};
    std::size_t worst_pos = 0;
    bool all_ok = true;

    for (std::size_t i = 0; i < seq_len; ++i)
    {
        // 增量推理：cur_len = i（cache 中已有 i 个 token，准备写入第 i 个）
        if (use_rec_window)
        {
            auto br = engine.begin_batch();
            if (!br)
            {
                std::cout << "\n  ❌ begin_batch 失败\n";
                return false;
            }
        }

        auto step_r = model.forward_step(engine, tokens[i], i, k_caches, v_caches, i);
        if (!step_r)
        {
            std::cout << "\n  ❌ forward_step 在 pos=" << i << " 失败: " << step_r.error().message
                      << "\n";
            return false;
        }

        if (use_rec_window)
        {
            auto er = engine.end_batch();
            if (!er)
            {
                std::cout << "\n  ❌ end_batch 失败\n";
                return false;
            }
        }

        auto step_logits_m = engine.to_matrix(*step_r);
        if (!step_logits_m)
        {
            std::cout << "\n  ❌ to_matrix 失败\n";
            return false;
        }

        // 对比 forward 的第 i 列
        auto fwd_col = extract_logits_column(*fwd_logits_m, i);
        auto step_col = extract_logits_single(*step_logits_m);
        Scalar diff = max_abs_diff(fwd_col, step_col);

        if (diff > total_max_diff)
        {
            total_max_diff = diff;
            worst_pos = i;
        }

        // 容差：整段 forward 与逐 token forward_step 走的是不同的 kernel 组合
        // （前者 k_seq=seq 的批量 GEMM，后者 k_seq=cur_len+1 的逐步 GEMM），
        // 累加序不同 ⇒ 只能按 f32 累加误差量级比对，不能用逐位相等。
        const Scalar tolerance = 5e-2f;
        if (diff > tolerance)
        {
            all_ok = false;
            std::cout << "\n  ❌ pos=" << i << " 不一致 (max_diff=" << std::scientific
                      << std::setprecision(4) << diff << ")\n";
            std::cout << "    forward:    ";
            print_vec_head(fwd_col);
            std::cout << "\n    forward_step: ";
            print_vec_head(step_col);
            std::cout << "\n";
        }
    }

    std::cout << "\n";
    std::cout << "  最大绝对误差: " << std::scientific << std::setprecision(6) << total_max_diff
              << " (位置 " << worst_pos << ")\n";
    std::cout << "  结果: " << (all_ok ? "✅ 通过" : "❌ 失败") << "\n";

    return all_ok;
}

// ── batch>1 跨样本隔离（铁律 #5）──
// batch=1 时 batch-major (i = b*seq+t) 与 position-major (i = t*batch+b) 两种
// 列序完全重合，串扰测不出来；样本数 ≥2 才可判别。判定方式：同一模型对
// batch=3 与三条单样本序列分别整段前向，batch-major 列序下"样本 b 的输出列"
// 必须与"该序列单独前向"的输出逐元素同量级一致；对照组（三条序列互不相同）
// 保证上面的比对不是恒等式。
bool test_batch_isolation(ComputeEngine& engine, const std::string& engine_name,
                          std::size_t seq_len, std::size_t num_layers, PosEncodingType pos_enc,
                          const std::string& pos_enc_name, bool use_rec_window = true)
{
    const std::size_t vocab_size = 100;
    const std::size_t d_model = 32;
    const std::size_t num_heads = 4;
    const std::size_t d_ff = 64;
    const std::size_t n_samples = 3;

    std::cout << "\n────────────────────────────────────────────────────────\n"
              << "隔离: " << engine_name << " | 位置编码: " << pos_enc_name << " | seq=" << seq_len
              << " | 样本数=" << n_samples << "\n"
              << "────────────────────────────────────────────────────────\n";

    GPTModel model(vocab_size, d_model, seq_len, num_heads, d_ff, num_layers, pos_enc);
    if (auto r = model.init(engine); !r)
    {
        std::cerr << "GPTModel init 失败: " << r.error().message << "\n";
        return false;
    }

    std::mt19937_64 rng(20260918);
    std::uniform_int_distribution<std::size_t> tok_dist(0, vocab_size - 1);
    std::vector<std::vector<std::size_t>> seqs(n_samples, std::vector<std::size_t>(seq_len));
    for (auto& s : seqs)
        for (auto& t : s)
            t = tok_dist(rng);

    // 前向一批序列，按样本切出各自全部位置的 logits（顺序：t 外层、vocab 内层）
    const auto run_forward = [&](const std::vector<std::vector<std::size_t>>& samples,
                                 std::vector<std::vector<Scalar>>& out) -> bool
    {
        Matrix tm(seq_len, samples.size());
        for (std::size_t b = 0; b < samples.size(); ++b)
            for (std::size_t t = 0; t < seq_len; ++t)
                tm.set_value_unchecked(t, b, static_cast<Scalar>(samples[b][t]));
        auto tt = engine.from_matrix(tm);
        if (!tt)
        {
            std::cout << "\n  ❌ from_matrix 失败: " << tt.error().message << "\n";
            return false;
        }
        if (use_rec_window)
        {
            auto br = engine.begin_batch();
            if (!br)
            {
                std::cout << "\n  ❌ begin_batch 失败: " << br.error().message << "\n";
                return false;
            }
        }
        auto fr = model.forward(*tt);
        if (!fr)
        {
            std::cout << "\n  ❌ forward 失败: " << fr.error().message << "\n";
            return false;
        }
        if (use_rec_window)
        {
            auto er = engine.end_batch();
            if (!er)
            {
                std::cout << "\n  ❌ end_batch 失败: " << er.error().message << "\n";
                return false;
            }
        }
        auto lm = engine.to_matrix(*fr);
        if (!lm)
        {
            std::cout << "\n  ❌ to_matrix 失败: " << lm.error().message << "\n";
            return false;
        }
        out.assign(samples.size(), {});
        for (std::size_t b = 0; b < samples.size(); ++b)
        {
            out[b].reserve(lm->rows() * seq_len);
            for (std::size_t t = 0; t < seq_len; ++t)
                for (std::size_t v = 0; v < lm->rows(); ++v)
                    out[b].push_back(lm->at_unchecked(v, b * seq_len + t));
        }
        return true;
    };

    std::vector<std::vector<Scalar>> batched;
    if (!run_forward(seqs, batched)) return false;

    // 容差：样本数与 batch 维不同会切换 GEMM 形态（N 变小走不同 tile/gemv），
    // f32 累加序随之变化；串扰的误差量级是 O(logit)（几倍到几十倍），两者
    // 相差三个数量级以上，故 1e-3 既有判别力又不会误报。
    const Scalar tol = 1e-3f;
    bool ok = true;
    Scalar min_cross = std::numeric_limits<Scalar>::max();
    for (std::size_t b = 0; b < n_samples; ++b)
    {
        std::vector<std::vector<Scalar>> single;
        if (!run_forward({seqs[b]}, single)) return false;
        const Scalar d = max_abs_diff(batched[b], single[0]);
        std::cout << "  样本" << b << " 批内 vs 单独前向: " << std::scientific
                  << std::setprecision(3) << d;
        if (d > tol)
        {
            ok = false;
            std::cout << "  ❌ 跨样本串扰";
        }
        std::cout << "\n";
    }
    for (std::size_t i = 0; i < n_samples; ++i)
        for (std::size_t j = i + 1; j < n_samples; ++j)
            min_cross = std::min(min_cross, max_abs_diff(batched[i], batched[j]));

    // 对照组：序列不同 ⇒ 输出必须真的不同，否则"批内 vs 单独"的比对毫无判别力
    std::cout << "  对照（各样本输出两两最小差）: " << std::scientific << std::setprecision(3)
              << min_cross << "\n";
    if (min_cross <= tol)
    {
        ok = false;
        std::cout << "  ❌ 不同序列输出几乎相同：隔离用例失去判别力\n";
    }

    std::cout << "  结果: " << (ok ? "✅ 通过" : "❌ 失败") << "\n";
    return ok;
}

} // namespace

int main(int argc, char* argv[])
{
    bool use_gpu = false;
    bool use_rec_window = true;
    std::size_t seq_len = 16;
    std::size_t num_layers = 2;

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "--gpu") use_gpu = true;
        else if (arg == "--no-rec-window") use_rec_window = false;
        else if (arg == "--seq" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --seq\n");
            seq_len = *v;
        }
        else if (arg == "--layers" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --layers\n");
            num_layers = *v;
        }
        else if (arg == "--help")
        {
            std::cout << "用法: " << argv[0]
                      << " [--gpu] [--no-rec-window] [--seq N] [--layers N]\n";
            return 0;
        }
        else
        {
            std::cerr << "未知参数: " << arg << "\n";
            return 1;
        }
    }

    std::cout << "========================================\n"
              << "  Attention 一致性验证\n"
              << "  forward (整段) vs forward_step (KV cache)\n"
              << "========================================\n"
              << "  序列长度: " << seq_len << "\n"
              << "  层数:     " << num_layers << "\n"
              << "  引擎:     " << (use_gpu ? "GPU (Vulkan)" : "CPU") << "\n"
              << "  录制窗:   " << (use_rec_window ? "on" : "off") << "\n"
              << "  样本 batch>1 隔离用例: 恒开\n"
              << "========================================\n";

    // ── 创建引擎 ──
    nn::cli::EngineConfig cfg;
    cfg.use_gpu = use_gpu;
    auto engine_res = nn::cli::create_engine(cfg, std::cout);
    EX_EXIT(engine_res, 1, "引擎创建失败: ");
    auto engine = std::move(*engine_res);

    struct PosCfg
    {
        PosEncodingType type;
        const char* name;
    };
    const PosCfg pos_cfgs[] = {
        {PosEncodingType::Learned, "Learned"},
        {PosEncodingType::Sinusoidal, "Sinusoidal"},
        {PosEncodingType::ALiBi, "ALiBi"},
        {PosEncodingType::RoPE, "RoPE"},
    };

    bool all_pass = true;

    for (const auto& pc : pos_cfgs)
        all_pass &= test_consistency(*engine, use_gpu ? "GPU" : "CPU", seq_len, num_layers, pc.type,
                                     pc.name, use_rec_window);

    for (const auto& pc : pos_cfgs)
        all_pass &= test_batch_isolation(*engine, use_gpu ? "GPU" : "CPU", seq_len, num_layers,
                                         pc.type, pc.name, use_rec_window);

    std::cout << "\n════════════════════════════════════════\n";
    std::cout << "  总体结果: " << (all_pass ? "✅ 全部通过" : "❌ 存在失败");
    std::cout << "\n════════════════════════════════════════\n";

    return all_pass ? 0 : 1;
}
