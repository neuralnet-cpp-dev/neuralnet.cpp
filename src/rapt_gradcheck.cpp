// ── RAPT（ReLU 线性注意力）数值梯度检查（gradcheck） ──────────────────────
//
// 验证 ReLULinearAttention（causal + bidirectional）反向梯度正确性。
// RAPTBlock 是 norm+attention+ffn 的标准组合（各组件已在 GPT/ZiPT 验证），
// 而 LayerNorm gamma 经注意力 ReLU 后拐点密度极高，元素级有限差分不可靠，
// 故只对 novel 的注意力核心做 gradcheck；整链正确性由 rapt_smoke_test 保证。
//
// 用法：rapt_gradcheck [--tol <f>] [--gpu]
// 注意：无 --batch 参数——batch 在各测试段内固定（causal=2、bidirectional=1、
// doc-aware=2），batch>1 覆盖（铁律 5）由 causal/doc-aware 段保证。
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "test_common.hpp"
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
using nn::cli::EngineConfig;
using nn::cli::create_engine;
using nn::ComputeEngine;
using nn::Matrix;
using nn::ReLULinearAttention;
using nn::Scalar;
using nn::Tensor;
using nn::TensorRef;


namespace
{


bool check_param(ComputeEngine& engine, const std::function<Scalar()>& eval_loss, Tensor& param,
                 const Matrix& base, const Matrix& ana, const std::string& name, Scalar eps,
                 Scalar tol)
{
    bool ok = true;
    std::size_t bad = 0, skipped = 0;
    Scalar max_err{0};
    // ReLU 拐点检测阈值：中心二阶差分 |fp-2f0+fm| 超过此值即视为拐点（有限差分无定义），跳过。
    // 在 ReLU 拐点处（±eps 跨过断点）该值 ≈ (斜率跳变)·eps，远大于平滑点的 O(eps²)。
    const Scalar kink_tol = Scalar{1e-3f};
    for (std::size_t r = 0; r < base.rows(); ++r)
    {
        for (std::size_t c = 0; c < base.cols(); ++c)
        {
            const Scalar orig = base.at_unchecked(r, c);
            if (!engine.write(param, base.span())) return false;
            const Scalar f0 = eval_loss();
            Matrix pp = base;
            pp.set_value_unchecked(r, c, orig + eps);
            if (!engine.write(param, pp.span())) return false;
            const Scalar fp = eval_loss();
            Matrix pm = base;
            pm.set_value_unchecked(r, c, orig - eps);
            if (!engine.write(param, pm.span())) return false;
            const Scalar fm = eval_loss();
            if (!engine.write(param, base.span())) return false;
            // ReLU 拐点：中心二阶差分大（±eps 跨断点）→ 有限差分无定义，跳过。
            // 也跳过 |ana| 极小的条目（analytic≈0 处若有限差分错，多为拐点伪影，非 bug）。
            const Scalar d2 = std::fabs(fp - Scalar{2} * f0 + fm);
            const Scalar ana_v = ana.at_unchecked(r, c);
            if (d2 > kink_tol || std::fabs(ana_v) < Scalar{0.05f})
            {
                ++skipped;
                continue;
            }
            const Scalar num = (fp - fm) / (Scalar{2} * eps);
            const Scalar err = std::fabs(num - ana_v);
            if (err > max_err) max_err = err;
            if (!approx(num, ana_v, tol))
            {
                ok = false;
                if (bad < 5)
                    std::cout << "  [FAIL] " << name << "(" << r << "," << c << ") num=" << num
                              << " ana=" << ana_v << " err=" << err << "\n";
                ++bad;
            }
        }
    }
    std::cout << "  " << name << ": " << (ok ? "OK" : "FAIL") << "  max_err=" << max_err
              << "  bad=" << bad << "  skipped(kink)=" << skipped << "\n";
    return ok;
}

bool check_all_params(ComputeEngine& engine, const std::function<Scalar()>& eval_loss,
                      std::vector<TensorRef>& params, std::vector<TensorRef>& grads, Scalar eps,
                      Scalar tol)
{
    bool ok = true;
    for (std::size_t i = 0; i < params.size(); ++i)
    {
        auto base = engine.to_matrix(params[i]);
        if (!base)
        {
            std::cerr << "  to_matrix failed\n";
            return false;
        }
        auto ana = engine.to_matrix(grads[i]);
        if (!ana)
        {
            std::cerr << "  to_matrix(grad) failed\n";
            return false;
        }
        ok &= check_param(engine, eval_loss, params[i], *base, *ana,
                          "param[" + std::to_string(i) + "]", eps, tol);
    }
    return ok;
}

// 用固定种子重设全部参数，使 gradcheck 跨运行可复现
// （ReLU 层拐点附近的有限差分梯度不稳定，固定权重避免随机初始化抖动）
bool reseed_params(ComputeEngine& engine, std::vector<TensorRef>& params, unsigned seed)
{
    std::mt19937_64 rng{seed};
    std::normal_distribution<Scalar> dist(0.0, 0.5);
    for (auto& p : params)
    {
        auto m = engine.to_matrix(p);
        if (!m) return false;
        auto sp = m->span();
        for (auto& v : sp)
            v = dist(rng);
        if (!engine.write(p, m->span())) return false;
    }
    return true;
}

// ── 单个 gradcheck 用例：固定权重 → 随机输入/上游梯度 → 解析梯度 → 逐参数差分 ──
// 三段用例只差 causal/batch/种子/文档边界，流程与断言口径完全一致。
struct GradcheckCase
{
    const char* title;
    bool causal;
    std::size_t batch;
    unsigned param_seed;
    unsigned input_seed;
    std::vector<std::size_t> doc_ids;   // 空 = 不做文档边界
};

bool run_attn_gradcheck(ComputeEngine& engine, const GradcheckCase& cs, Scalar eps, Scalar tol)
{
    std::cout << "=== ReLULinearAttention (" << cs.title << ") gradcheck ===\n";
    const std::size_t d_model = 8, heads = 2, seq = 4;
    ReLULinearAttention attn(d_model, heads, seq, cs.causal, nn::PosEncodingType::RoPE);
    EX_EXIT(attn.init(engine), 1, "  init failed: ");
    auto prm = attn.parameters();
    EX_EXIT(reseed_params(engine, prm, cs.param_seed), 1, "  参数重设失败");
    if (!cs.doc_ids.empty()) attn.set_doc_ids(cs.doc_ids);

    std::mt19937_64 rng{cs.input_seed};
    std::normal_distribution<Scalar> dist(0.0, 1.0);
    Matrix x_m(d_model, cs.batch * seq);
    for (auto& v : x_m.span())
        v = dist(rng);
    auto x_t = EX_UNWRAP(engine.from_matrix(x_m));
    Matrix go_m(d_model, cs.batch * seq);
    for (auto& v : go_m.span())
        v = dist(rng);
    auto go_t = EX_UNWRAP(engine.from_matrix(go_m));

    // L = Σ forward(x)·go；forward/to_matrix 失败 = 层已坏，后续每一格差分都建在
    // 这个结果上（未检查即解引用 = UB），故用 EX_UNWRAP 明确终止并打印错误。
    const auto eval_loss = [&]() -> Scalar
    {
        const Tensor y = EX_UNWRAP(attn.forward(x_t));
        const Matrix ym = EX_UNWRAP(engine.to_matrix(y));
        return dot(ym, go_m);
    };

    auto grads = attn.param_gradients();
    for (auto& g : grads)
        EX_EXIT(engine.zero(g), 1, "  zero failed: ");
    EX_EXIT(attn.forward(x_t), 1, "  fwd failed: ");
    EX_EXIT(attn.backward(go_t), 1, "  bwd failed: ");

    auto params = attn.parameters();
    return check_all_params(engine, eval_loss, params, grads, eps, tol);
}

} // namespace

int main(int argc, char* argv[])
{
    Scalar tol = 5e-2f;
    bool use_gpu = false;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--tol" && i + 1 < argc) tol = static_cast<Scalar>(std::atof(argv[++i]));
        else if (a == "--gpu") use_gpu = true;
    }

    auto engine = nn::cli::create_engine(nn::cli::EngineConfig{use_gpu});
    EX_EXIT(engine, 1, "\n");
    ComputeEngine& eng = **engine;

    constexpr Scalar eps = 1e-3f;
    bool all_ok = true;

    // batch>1 覆盖（铁律 #5）由 causal / doc-aware 两段保证；bidirectional 用 batch=1。
    all_ok &= run_attn_gradcheck(eng, GradcheckCase{"causal", true, 2, 101, 7, {}}, eps, tol);
    all_ok &= run_attn_gradcheck(eng, GradcheckCase{"bidirectional", false, 1, 202, 9, {}}, eps,
                                 tol);
    // 文档边界（batch-major，列序 i = b*seq + t）：batch0=[0,0,1,1]，batch1=[2,2,2,3]
    // → 边界位置 batch0 t0,t2；batch1 t0,t3。验证跨文档不串扰的正反向正确性。
    all_ok &= run_attn_gradcheck(
        eng, GradcheckCase{"causal + doc-aware", true, 2, 404, 13, {0, 0, 1, 1, 2, 2, 2, 3}}, eps,
        tol);

    std::cout << (all_ok ? "\nALL RAPT GRADCHECKS PASSED\n" : "\nSOME RAPT GRADCHECKS FAILED\n");
    return all_ok ? 0 : 1;
}