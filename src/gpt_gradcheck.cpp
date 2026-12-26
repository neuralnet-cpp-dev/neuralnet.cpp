// ── GPTModel 整链数值梯度检查（gradcheck） ────────────────────────────────
//
// 目的：验证 GPTModel 完整 forward/backward 链路的梯度正确性。
//       单层 gradcheck（rmsnorm/swiglu）只覆盖层内数学；多层堆叠 +
//       learned 位置编码 + token_emb scatter 的整链路径由本测试专门验证
//       （链路级错误只有整链梯度对拍才抓得住）。
//
// 原理：
//   L(θ) = Σ_ij logits_ij * go_ij   （go 为固定"输出权重"）
//   则 dL/dlogits = go；对每个参数元素做 ±eps 扰动重算 L，
//   中心差分近似解析梯度（backward 所得）并比对。
//
// 用法：gpt_gradcheck [--gpu] [--layers N] [--tol <f>]
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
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
using nn::ActivationType;
using nn::ComputeEngine;
using nn::GPTModel;
using nn::Layer;
using nn::Matrix;
using nn::NormType;
using nn::PosEncodingType;
using nn::Scalar;
using nn::Tensor;
using nn::TensorRef;


namespace
{


// 用当前参数前向，返回 L = Σ logits*go
Scalar eval_loss(ComputeEngine& engine, GPTModel& model, const Tensor& input, const Tensor& go)
{
    const Tensor y = EX_UNWRAP(model.forward(input), "eval_loss: model.forward");
    const Matrix y_m = EX_UNWRAP(engine.to_matrix(y), "eval_loss: to_matrix(y)");
    const Matrix go_m = EX_UNWRAP(engine.to_matrix(go), "eval_loss: to_matrix(go)");
    return dot(y_m, go_m);
}


// 验证单个参数张量梯度（逐元素中心差分）
bool check_grad_tensor(ComputeEngine& engine, GPTModel& model, const Tensor& input,
                       const Tensor& go, Tensor& param, const Matrix& base,
                       const Matrix& grad_analytical, const std::string& name, Scalar eps,
                       Scalar tol)
{
    bool ok = true;
    std::size_t bad = 0;
    Scalar max_err{0};
    for (std::size_t r = 0; r < base.rows(); ++r)
    {
        for (std::size_t c = 0; c < base.cols(); ++c)
        {
            const Scalar orig = base.at_unchecked(r, c);

            Matrix pp = base;
            pp.set_value_unchecked(r, c, orig + eps);
            auto r_p = engine.write(param, pp.span());
            if (!r_p)
            {
                std::cerr << "write(+) failed\n";
                return false;
            }
            const Scalar lp = eval_loss(engine, model, input, go);

            Matrix pm = base;
            pm.set_value_unchecked(r, c, orig - eps);
            auto r_m = engine.write(param, pm.span());
            if (!r_m)
            {
                std::cerr << "write(-) failed\n";
                return false;
            }
            const Scalar lm = eval_loss(engine, model, input, go);

            // 恢复原值
            auto r_r = engine.write(param, base.span());
            if (!r_r)
            {
                std::cerr << "write(restore) failed\n";
                return false;
            }

            const Scalar num = (lp - lm) / (Scalar{2} * eps);
            const Scalar ana = grad_analytical.at_unchecked(r, c);
            const Scalar err = std::fabs(num - ana);
            if (err > max_err) max_err = err;
            if (!approx(num, ana, tol))
            {
                ok = false;
                if (bad < 6)
                    std::cout << "  [FAIL] " << name << "(" << r << "," << c << ") num=" << num
                              << " ana=" << ana << " err=" << err << "\n";
                ++bad;
            }
        }
    }
    std::cout << "  " << name << ": " << (ok ? "OK" : "FAIL") << "  max_err=" << max_err
              << "  bad=" << bad << "\n";
    return ok;
}

} // namespace

int main(int argc, char* argv[])
{
    Scalar tol = 5e-2f;
    bool use_gpu = false;
    std::size_t num_layers = 2;
    std::size_t batch = 2;
    std::string pos_enc_name = "learned";
    std::size_t cla_group = 1;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--tol" && i + 1 < argc)
        {
            auto v = exstl::parse_number<Scalar>(argv[++i]);
            EX_EXIT(v, 1, "无效 --tol\n");
            tol = *v;
        }
        else if (a == "--layers" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --layers\n");
            num_layers = *v;
        }
        else if (a == "--batch" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --batch\n");
            batch = *v;
        }
        else if (a == "--pos-enc" && i + 1 < argc) pos_enc_name = argv[++i];
        else if (a == "--cla-group" && i + 1 < argc)
        {
            auto v = exstl::parse_number<std::size_t>(argv[++i]);
            EX_EXIT(v, 1, "无效 --cla-group\n");
            cla_group = *v;
        }
        else if (a == "--gpu") use_gpu = true;
        else if (a == "--help")
        {
            std::cout << "用法: gpt_gradcheck [--gpu] [--layers N] [--batch N] [--tol <f>] "
                         "[--pos-enc learned|sinusoidal|alibi|rope] [--cla-group N]\n";
            return 0;
        }
    }

    nn::cli::EngineConfig ecfg;
    ecfg.use_gpu = use_gpu;
    auto engine_res = nn::cli::create_engine(ecfg, std::cout);
    EX_EXIT(engine_res, 1, "引擎创建失败: ");
    auto engine = std::move(*engine_res);
    ComputeEngine& eng = *engine;

    // 小规模，加速测试。配置与用户实际使用一致：swiglu + rmsnorm + pos_enc
    const std::size_t vocab = 32;
    const std::size_t d_model = 16;
    const std::size_t seq_len = 8;
    const std::size_t num_heads = 2;
    const std::size_t d_ff = 32;
    // batch 由命令行控制，默认 2（验证 rearrange_3d batch 路径）

    PosEncodingType pos_enc = PosEncodingType::Learned;
    if (pos_enc_name == "rope") pos_enc = PosEncodingType::RoPE;
    else if (pos_enc_name == "sinusoidal") pos_enc = PosEncodingType::Sinusoidal;
    else if (pos_enc_name == "alibi") pos_enc = PosEncodingType::ALiBi;

    std::cout << "========================================\n";
    std::cout << "  GPTModel 整链数值梯度检查 (gradcheck)\n";
    std::cout << "========================================\n";
    std::cout << "  vocab=" << vocab << " d_model=" << d_model << " seq=" << seq_len
              << " batch=" << batch << " heads=" << num_heads << " d_ff=" << d_ff
              << " layers=" << num_layers << " cla_group=" << cla_group << "\n";
    std::cout << "  activation=SwiGLU norm=RMSNorm pos=" << pos_enc_name << "\n";
    std::cout << "  tol=" << tol << "\n";

    GPTModel model(vocab, d_model, seq_len, num_heads, d_ff, num_layers, pos_enc,
                   ActivationType::SwiGLU, NormType::RMSNorm, nn::PrecisionProfile{}, false,
                   /*n_head_kv=*/0, /*tie_embeddings=*/false, nn::WeightQuant::None,
                   /*inference_only=*/false, cla_group);
    EX_EXIT(model.init(eng), 1, "GPTModel init 失败: ");

    std::mt19937_64 rng(123);
    std::uniform_real_distribution<Scalar> dist(-1, 1);

    // 输入：token IDs (seq, batch)
    Matrix x_m(seq_len, batch);
    for (std::size_t i = 0; i < x_m.size(); ++i)
        x_m.span()[i] = static_cast<Scalar>(rng() % vocab);

    // 输出权重 go (vocab, seq*batch)
    Matrix go_m(vocab, seq_len * batch);
    for (std::size_t i = 0; i < go_m.size(); ++i)
        go_m.span()[i] = dist(rng);

    auto x = eng.from_matrix(x_m);
    EX_EXIT(x, 1, "from_matrix(x) failed\n");
    auto go = eng.from_matrix(go_m);
    EX_EXIT(go, 1, "from_matrix(go) failed\n");

    // ── 前向一次：填充各层 forward 缓存 ──
    auto y_fwd = model.forward(*x);
    EX_EXIT(y_fwd, 1, "forward failed: ");
    std::cout << "  forward OK, logits: " << y_fwd->rows() << "x" << y_fwd->cols() << "\n";

    // ── 清零梯度并 backward ──
    auto params = model.parameters();
    auto grads = model.param_gradients();
    if (params.size() != grads.size())
    {
        std::cerr << "params/grads size mismatch: " << params.size() << " vs " << grads.size()
                  << "\n";
        return 1;
    }
    for (auto& g : grads)
    {
        auto rz = eng.zero(g.get());
        EX_EXIT(rz, 1, "zero failed\n");
    }
    auto gx = model.backward(*go);
    EX_EXIT(gx, 1, "backward failed: ");
    std::cout << "  参数总数: " << params.size() << "\n";

    // ── 验证每个参数梯度 ──
    const Scalar eps = 1e-3f;
    bool all_pass = true;
    std::size_t pi = 0;
    for (std::size_t p = 0; p < params.size(); ++p)
    {
        auto pm = eng.to_matrix(params[p].get());
        EX_EXIT(pm, 1, "to_matrix(param) failed\n");
        auto gm = eng.to_matrix(grads[p].get());
        EX_EXIT(gm, 1, "to_matrix(grad) failed\n");
        if (pm->rows() != gm->rows() || pm->cols() != gm->cols())
        {
            std::cerr << "shape mismatch param[" << p << "]: " << pm->rows() << "x" << pm->cols()
                      << " vs grad " << gm->rows() << "x" << gm->cols() << "\n";
            return 1;
        }
        std::string name = "param[" + std::to_string(pi++) + "]";
        // 精简命名：按顺序标注
        static constexpr std::array<std::string_view, 12> tags = {
            "token_emb",    "pos_emb",    "blk0.wq",    "blk0.wk",    "blk0.wv",    "blk0.wo",
            "blk0.norm1.g", "blk0.fc1.w", "blk0.fc1.b", "blk0.fc2.w", "blk0.fc2.b", "blk0.norm2.g"};
        if (pi - 1 < 12)
            name = std::string("p[") + std::to_string(pi - 1) + "]= " + std::string(tags[pi - 1]);
        all_pass &=
            check_grad_tensor(eng, model, *x, *go, params[p].get(), *pm, *gm, name, eps, tol);
    }

    std::cout << "----------------------------------------\n";
    std::cout << "  结果: " << (all_pass ? "✅ 全部通过" : "❌ 存在失败") << "\n";
    return all_pass ? 0 : 1;
}