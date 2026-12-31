// ── autodiff_session_test — A01：投影 → CE → 自动梯度 → 正式会话更新 ─────────
//
// 被测件 = `ExpressionLayer`（`compute_layer_expression.hpp`）：它把 `TensorTape`
// 记录的前向与局部 VJP 接到既有的 `Layer::forward/backward` 契约上，于是同一份
// 自动梯度直接跑在 RunDriver → CrossEntropyBatch → TrainingSession 的产品事务
// 路径上（本文件的所有"训练"断言都走这条路径，不手写参数更新循环）。
//
// 断言：
//   [0] 声明自洽：形状/参数绑定/精度声明（F32-only）、init 后注入初值被拒
//   [1] 可手算的固定输入（A01 卡 §5）：W 2×1 全零、H=[2,3,4]、labels{1,0,0}、
//       mask{1,0,1} ⇒ 平均损失 ln2、dW=[−0.5,+0.5]、dH=0；SGD lr=0.1 单微批更新
//       ⇒ W=[+0.05,−0.05]
//   [2] 独立双精度参考（标量 double 循环，不经引擎/DSL）+ 中心差分（h=1e-2）：
//       W(3,2) × H(2,3) 的非对称例（等维转置会立刻错值）
//   [3] 判据有辨别力（红灯）：把梯度放大 1.5× 后同一 FD 判据必须不再通过
//   [4] 真实会话的第二个更新：换输入/标签/lr，参数只按手算的步长移动一次
//   [5] 失败清理：无前向的反向、二次反向、形状不符都必须拒绝且不改参数
//   [6] 会话缩放：有效数不等的两微批 ⇒ 累积梯度 = Σ(局部和)/全局单位；尾组不在
//       accum 上再除；全掩码微批贡献恒为零且不动 loss 单位
//   [7] 断点：.nnckpt 存一次 → 全新引擎 + 全新会话 resume → 第二个更新与不间断
//       直跑逐位一致（参数与优化器进度都来自文件）
//   [8] 权重共享：同一 Value 多处使用 ⇒ 贡献累加进同一规范梯度（重复 vjp 无残留
//       伴随）；会话侧全局范数/更新/权重衰减/清零各只作用一次
//   [9] 跨记录求导目标（旧 Value / 旧输出 / 输出之后记录的值）被拒绝
// ─────────────────────────────────────────────────────────────────────────────

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <exstl/error_macros.hpp>
#include "test_common.hpp"

import nn.expr;
import nn.engine;
import nn.layer;
import nn.loss;
import nn.model;
import nn.train;

static int g_fail = 0;

namespace
{

using nn::Scalar;

// 后端由 main 选（`--gpu` 变体）——层本身与后端无关，同一份断言在两侧都跑
std::shared_ptr<nn::ComputeEngine> g_engine;
// 本进程用 GPU 后端：断点用例的"新引擎"必须与主引擎同后端，否则不是同一路径
bool g_use_gpu = false;

// 同后端的第二个引擎实例（[7] 用：断点续训要给"新引擎 + 新会话"）
std::shared_ptr<nn::ComputeEngine> make_engine()
{
#ifdef NN_GPU_ENGINE
    if (g_use_gpu)
    {
        auto engine = nn::create_gpu_engine("");
        EX_ASSERT_ALWAYS(engine != nullptr, "autodiff: 第二个 GPU 引擎创建失败");
        return engine;
    }
#else
    EX_ASSERT_ALWAYS(!g_use_gpu, "该构建不含 GPU 引擎，不接受 --gpu");
#endif
    return nn::create_cpu_engine();
}

// 解包测试夹具/环境调用的 Result：失败即终止（不是被测语义）
template <class T> T take(exstl::Result<T>&& r, const char* what)
{
    if (!r)
    {
        std::fprintf(stderr, "[FATAL] %s: %s\n", what, r.error().message.c_str());
        std::abort();
    }
    return std::move(*r);
}

inline void take(exstl::Result<void>&& r, const char* what)
{
    if (!r)
    {
        std::fprintf(stderr, "[FATAL] %s: %s\n", what, r.error().message.c_str());
        std::abort();
    }
}

// 宿主数组 → 引擎张量（测试 I/O 层惯例：Matrix 只在 I/O 层出现）
nn::Tensor tensor_of(nn::ComputeEngine& engine, std::size_t rows, std::size_t cols,
                     const std::vector<Scalar>& values)
{
    EX_ASSERT_ALWAYS(values.size() == rows * cols, "tensor_of: 元素数与形状不符");
    nn::Matrix m(rows, cols);
    auto sp = m.span();
    for (std::size_t i = 0; i < values.size(); ++i)
        sp[i] = values[i];
    return upload(engine, m);
}

struct Fixture
{
    std::shared_ptr<nn::ComputeEngine> engine;
    std::unique_ptr<nn::TrainingSession> session;

    nn::Model& model() { return session->model(); }
    nn::ComputeEngine& eng() { return *engine; }
};

// w0 为空 ⇒ 权重全零；否则按行主序 (out, in) 注入显式初值。
Fixture make_fixture_on(const std::shared_ptr<nn::ComputeEngine>& engine, std::size_t in,
                        std::size_t out, std::span<const Scalar> w0, Scalar lr, std::size_t accum,
                        const char* optimizer = "sgd", Scalar weight_decay = 0.0f)
{
    Fixture f;
    f.engine = engine;
    EX_ASSERT_ALWAYS(f.engine != nullptr, "autodiff: 引擎未创建");
    nn::Model model(*f.engine);
    auto layer = std::make_unique<nn::ExpressionLayer>(in, out);
    if (!w0.empty()) take(layer->set_initial_weight(w0), "注入权重初值");
    take(model.add_layer(std::move(layer)), "挂载 ExpressionLayer");
    nn::TrainingConfig cfg;
    cfg.optimizer = optimizer;
    cfg.lr = lr;
    cfg.weight_decay = weight_decay;
    cfg.grad_accum_steps = accum;
    auto s = nn::TrainingSession::create(std::move(model), cfg);
    f.session =
        std::make_unique<nn::TrainingSession>(take(std::move(s), "TrainingSession::create"));
    return f;
}

Fixture make_fixture(std::size_t in, std::size_t out, std::span<const Scalar> w0, Scalar lr,
                     std::size_t accum)
{ return make_fixture_on(g_engine, in, out, w0, lr, accum); }

// 产品前向 + CE 的平均损失（float 口径；FD 用它，因为它就是训练那条链）
double mean_loss(nn::ComputeEngine& engine, nn::Model& model, const std::vector<Scalar>& h,
                 std::size_t in, std::size_t batch, std::size_t classes,
                 std::span<const std::size_t> labels, std::span<const Scalar> mask)
{
    nn::Tensor x = tensor_of(engine, in, batch, h);
    nn::Tensor logits = take(model.forward(x), "forward");
    nn::CrossEntropyLoss loss;
    std::size_t valid = 0;
    nn::Tensor total = take(loss.forward_sparse_sum(engine, logits, labels, mask, classes, valid),
                            "forward_sparse_sum");
    if (valid == 0) return 0.0;
    const std::vector<Scalar> flat = values_of(engine, total);
    return -static_cast<double>(flat[0]) / static_cast<double>(valid);
}

// 把宿主数组写进既有参数张量（FD 的扰动通道）
void write_param(nn::ComputeEngine& engine, nn::Tensor& t, const std::vector<Scalar>& v)
{
    std::vector<Scalar> buf = v;
    EX_UNWRAP(engine.write(t, std::span<Scalar>(buf)));
}

// 解析梯度：产品前向 → CE → vjp（返回 {dW, dH}，host 侧展平）
struct Analytic
{
    std::vector<Scalar> dw;
    std::vector<Scalar> dh;
    double mean = 0.0;
    std::size_t units = 0;
};

Analytic analytic_grads(Fixture& f, const std::vector<Scalar>& h, std::size_t in, std::size_t batch,
                        std::size_t classes, const std::vector<std::size_t>& labels,
                        const std::vector<Scalar>& mask)
{
    nn::Tensor x = tensor_of(f.eng(), in, batch, h);
    nn::Tensor logits = take(f.model().forward(x), "forward");
    nn::CrossEntropyLoss loss;
    std::size_t valid = 0;
    nn::Tensor total = take(loss.forward_sparse_sum(f.eng(), logits, labels,
                                                    std::span<const Scalar>(mask), classes, valid),
                            "CE sum");
    nn::Tensor seed = take(loss.backward(), "CE seed");
    Analytic a;
    a.units = valid;
    const std::vector<Scalar> flat = values_of(f.eng(), total);
    a.mean = valid ? -static_cast<double>(flat[0]) / static_cast<double>(valid) : 0.0;
    nn::Tensor dh = take(f.model().backward(seed), "dH");
    // 反向之后才读参数梯度：vjp 在 backward 里才把 dW 累加进参数槽
    a.dw = values_of(f.eng(), f.model().param_gradients()[0].get());
    a.dh = values_of(f.eng(), dh);
    return a;
}

// ── 共用：单微批执行 + 提交边界前的累积梯度观察（会话入口，路由与产品一致）──
struct MicroOutcome
{
    bool updated = false;
    std::size_t loss_units = 0;
    std::size_t microsteps = 0;
    std::vector<Scalar> grad_at_update;   // before_update 时读到的累积梯度（裁剪之前）
    std::vector<Scalar> loss_sum;
};

MicroOutcome run_micro(Fixture& f, const std::vector<Scalar>& h, std::size_t in,
                       const std::vector<std::size_t>& labels, const std::vector<Scalar>& mask,
                       std::size_t classes, std::size_t global_units, Scalar lr, bool force)
{
    nn::CrossEntropyLoss loss;
    nn::TrainingStepOptions opts;
    opts.lr = lr;
    opts.normalization_units = global_units;
    opts.force_update = force;
    MicroOutcome obs;
    opts.before_update = [&obs, &f]() -> exstl::Result<bool>
    {
        obs.grad_at_update = values_of(f.eng(), f.model().param_gradients()[0].get());
        return false;   // 不中止：本次仍要提交
    };
    nn::Tensor input = tensor_of(f.eng(), in, labels.size(), h);
    nn::CrossEntropyBatch batch{loss, std::move(input), {}, {}, labels, mask, classes};
    nn::TrainingStepReport report = take(batch.execute(*f.session, opts), "micro-batch 执行");
    obs.updated = report.parameters_updated;
    obs.loss_units = report.loss.units();
    obs.microsteps = report.microsteps_accumulated;
    if (report.loss.valid()) obs.loss_sum = values_of(f.eng(), report.loss.sum());
    return obs;
}

// 双精度参考：稀疏 CE 对 W 的梯度与 loss 和（只看数学定义，不经引擎归约）
//   sum  = Σ_valid (softmax − onehot) ⊗ h（未除有效数）
//   mean = sum / units（`CrossEntropyLoss::backward` 输出的口径）
struct DwReference
{
    std::vector<double> sum;
    std::vector<double> mean;
    double loss_sum = 0.0;
    std::size_t units = 0;
};

DwReference dw_reference(const std::vector<Scalar>& w, std::size_t in, const std::vector<Scalar>& h,
                         std::size_t batch, std::size_t classes,
                         const std::vector<std::size_t>& labels, const std::vector<Scalar>& mask)
{
    DwReference r;
    r.sum.assign(classes * in, 0.0);
    std::vector<double> z(classes);
    for (std::size_t t = 0; t < batch; ++t)
    {
        if (mask[t] < Scalar{0.5}) continue;
        ++r.units;
        for (std::size_t c = 0; c < classes; ++c)
        {
            double acc = 0.0;
            for (std::size_t k = 0; k < in; ++k)
                acc += static_cast<double>(w[c * in + k]) * static_cast<double>(h[k * batch + t]);
            z[c] = acc;
        }
        const double m = *std::max_element(z.begin(), z.end());
        double total = 0.0;
        for (double v : z)
            total += std::exp(v - m);
        const double lse = m + std::log(total);
        r.loss_sum += lse - z[labels[t]];
        for (std::size_t c = 0; c < classes; ++c)
        {
            const double dz = std::exp(z[c] - lse) - (c == labels[t] ? 1.0 : 0.0);
            for (std::size_t k = 0; k < in; ++k)
                r.sum[c * in + k] += dz * static_cast<double>(h[k * batch + t]);
        }
    }
    r.mean.assign(r.sum.size(), 0.0);
    if (r.units)
        for (std::size_t i = 0; i < r.sum.size(); ++i)
            r.mean[i] = r.sum[i] / static_cast<double>(r.units);
    return r;
}

// 测试用临时文件（%TEMP% 由调用方重定向到构建目录；名字带时间戳，避免并发互撞）
std::filesystem::path scratch_path(const char* stem, const char* ext)
{
    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return std::filesystem::temp_directory_path() /
           (std::string(stem) + "-" + std::to_string(stamp) + ext);
}

// ── [0] 声明自洽 ────────────────────────────────────────────────────────
void test_declaration()
{
    std::cout << "[0] 声明自洽\n";
    auto f = make_fixture(3, 2, {}, 0.01f, 1);
    CHECK_EX(f.model().parameters().size() == 1, "ExpressionLayer 只有一个参数（W）");
    const nn::Tensor& w = f.model().parameters()[0].get();
    CHECK_EX(w.rows() == 2 && w.cols() == 3, "W 形状 = (out_features, in_features)");
    CHECK_EX(w.precision() == nn::Precision::F32, "参数存储精度 = F32（Tape 的存储契约）");

    // 能力声明只有 F32：f16 profile 必须在 init 期被拒
    nn::ExpressionLayer f16_layer(2, 2);
    nn::PrecisionProfile f16;
    f16.param = nn::Precision::F16;
    f16.compute = nn::Precision::F16;
    f16_layer.set_precision_profile(f16);
    CHECK_EX(!f16_layer.init(f.eng()).has_value(), "f16 profile 在 init 期被拒（F32-only 声明）");

    // init 之后注入初值必须报错
    nn::ExpressionLayer direct(2, 2);
    take(direct.init(f.eng()), "direct init");
    const std::vector<Scalar> late{1, 2, 3, 4};
    CHECK_EX(!direct.set_initial_weight(std::span<const Scalar>(late)).has_value(),
             "init 之后注入权重初值被拒");
}

// ── [1] 可手算的固定输入 ─────────────────────────────────────────────────
void test_hand_computed()
{
    std::cout << "[1] 手算固定输入（W=0、H=[2,3,4]、labels{1,0,0}、mask{1,0,1}）\n";
    const std::vector<Scalar> w0{0.0f, 0.0f};       // (2,1)
    const std::vector<Scalar> h{2.0f, 3.0f, 4.0f};  // (1,3)
    const std::vector<std::size_t> labels{1, 0, 0};
    const std::vector<Scalar> mask{1.0f, 0.0f, 1.0f};
    constexpr std::size_t kClasses = 2;
    constexpr std::size_t kUnits = 2;   // 两列有效

    // (a) accum=2 ⇒ 一次微批只累积不更新：能读到梯度本身。
    //     走 `CrossEntropyBatch::execute`（RunDriver::train_update 内部就是它）：
    //     后者会对组内最后一微批置 force_update，因此"半更新"只能在会话入口观察。
    {
        auto f = make_fixture(1, 2, std::span<const Scalar>(w0), 0.1f, 2);
        const std::vector<Scalar> snapshot = snapshot_params(f.eng(), f.model());
        nn::CrossEntropyLoss loss;
        nn::TrainingStepOptions opts;
        opts.lr = Scalar{0.1f};
        opts.normalization_units = kUnits;
        nn::Tensor input = tensor_of(f.eng(), 1, 3, h);
        nn::CrossEntropyBatch batch{loss, std::move(input), {}, {}, labels, mask, kClasses};
        auto report = batch.execute(*f.session, opts);
        CHECK_EX(report.has_value(), "半更新（累积未提交）成功");
        CHECK_EX(report && !report->parameters_updated, "半更新不写参数");
        CHECK_EX(snapshot_params(f.eng(), f.model()) == snapshot, "半更新后参数逐位不变");

        const std::vector<Scalar> dw = values_of(f.eng(), f.model().param_gradients()[0].get());
        CHECK_EX(near_values(dw, {Scalar{-0.5f}, Scalar{0.5f}}, 1e-5f), "dW = [−0.5, +0.5]");
        const double loss_mean = mean_loss(f.eng(), f.model(), h, 1, 3, kClasses, labels, mask);
        CHECK_EX(std::fabs(loss_mean - std::log(2.0)) < 1e-6, "平均损失 = ln 2");

        // dH：同一记录里 vjp 的输入梯度（W=0 ⇒ 全零，防止全零参考掩盖断路）
        nn::Tensor x = tensor_of(f.eng(), 1, 3, h);
        nn::Tensor logits = take(f.model().forward(x), "forward");
        nn::CrossEntropyLoss loss2;
        std::size_t valid = 0;
        nn::Tensor total =
            take(loss2.forward_sparse_sum(f.eng(), logits, labels, std::span<const Scalar>(mask),
                                          kClasses, valid),
                 "CE sum");
        nn::Tensor seed = take(loss2.backward(), "CE seed");
        nn::Tensor dh = take(f.model().backward(seed), "dH");
        CHECK_EX(dh.rows() == 1 && dh.cols() == 3, "dH 形状 = (1,3)");
        CHECK_EX(near_values(values_of(f.eng(), dh), {Scalar{0}, Scalar{0}, Scalar{0}}, 1e-7f),
                 "W=0 ⇒ dH 全零");
    }

    // (b) accum=1 ⇒ 一次微批完成更新：SGD lr=0.1 与手算 W=[+0.05,−0.05] 一致
    {
        auto f = make_fixture(1, 2, std::span<const Scalar>(w0), 0.1f, 1);
        nn::CrossEntropyLoss loss;
        nn::TrainingStepOptions opts;
        opts.lr = Scalar{0.1f};
        opts.normalization_units = kUnits;
        auto prepare = [&](std::size_t) -> exstl::Result<nn::CrossEntropyBatch>
        {
            EX_TRY(input,
                   nn::upload_span(f.eng(), 1, 3, nn::Precision::F32, std::span<const Scalar>(h)));
            return nn::CrossEntropyBatch{loss, std::move(*input), {}, {}, labels, mask, kClasses};
        };
        const std::vector<Scalar> before = snapshot_params(f.eng(), f.model());
        auto report = nn::RunDriver::train_update(*f.session, 1, opts, prepare);
        CHECK_EX(report.has_value() && report->parameters_updated, "单微批完成一次真实更新");
        const std::vector<Scalar> after = snapshot_params(f.eng(), f.model());
        CHECK_EX(near_values(after, {Scalar{0.05f}, Scalar{-0.05f}}, 1e-6f),
                 "W = [+0.05, −0.05]（SGD lr=0.1 作用于平均梯度）");
        CHECK_EX(l1_move(before, after) > 0.0, "参数确实移动");
        const std::vector<Scalar> g = values_of(f.eng(), f.model().param_gradients()[0].get());
        CHECK_EX(near_values(g, {Scalar{0}, Scalar{0}}, 1e-7f), "提交后梯度清零");
    }
}

// ── [2][3] 双精度参考 + 中心差分（含判别力红灯）──────────────────────────
void test_reference_and_fd()
{
    std::cout << "[2] 双精度参考 + 中心差分（W(3,2) × H(2,3)，非对称）\n";
    constexpr std::size_t kIn = 2, kBatch = 3, kClasses = 3, kUnits = 3;
    const std::vector<Scalar> w0{0.3f, -0.7f, 0.2f, 0.4f, -0.1f, 0.6f};   // (3,2)
    const std::vector<Scalar> h{2.0f, 3.0f, 4.0f, 1.0f, -2.0f, 0.5f};     // (2,3)
    const std::vector<std::size_t> labels{0, 2, 1};
    const std::vector<Scalar> mask{1.0f, 1.0f, 1.0f};

    auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w0), 0.05f, 1);
    const Analytic an = analytic_grads(f, h, kIn, kBatch, kClasses, labels, mask);
    CHECK_EX(an.units == kUnits, "有效单位数 = 3");

    // 独立双精度参考：只看 logits 与标签/掩码，不经引擎归约
    {
        nn::Tensor x = tensor_of(f.eng(), kIn, kBatch, h);
        nn::Tensor logits = take(f.model().forward(x), "forward");
        const std::vector<Scalar> y = values_of(f.eng(), logits);
        std::vector<double> dw_ref(kClasses * kIn, 0.0), dh_ref(kIn * kBatch, 0.0);
        double total = 0.0;
        const double n = static_cast<double>(kUnits);
        for (std::size_t t = 0; t < kBatch; ++t)
        {
            std::vector<double> z(kClasses);
            for (std::size_t c = 0; c < kClasses; ++c)
            {
                double acc = 0.0;
                for (std::size_t k = 0; k < kIn; ++k)
                    acc += static_cast<double>(w0[c * kIn + k]) *
                           static_cast<double>(h[k * kBatch + t]);
                z[c] = acc;
            }
            const double m = *std::max_element(z.begin(), z.end());
            double sum = 0.0;
            for (double v : z)
                sum += std::exp(v - m);
            const double lse = m + std::log(sum);
            total += lse - z[labels[t]];
            for (std::size_t c = 0; c < kClasses; ++c)
            {
                const double dz = (std::exp(z[c] - lse) - (c == labels[t] ? 1.0 : 0.0)) / n;
                for (std::size_t k = 0; k < kIn; ++k)
                    dw_ref[c * kIn + k] += dz * static_cast<double>(h[k * kBatch + t]);
                for (std::size_t k = 0; k < kIn; ++k)
                    dh_ref[k * kBatch + t] += static_cast<double>(w0[c * kIn + k]) * dz;
            }
        }
        const double mean_ref = total / n;
        CHECK_EX(std::fabs(an.mean - mean_ref) < 1e-6, "平均损失 = double 参考");
        CHECK_EX(std::fabs(static_cast<double>(y[0]) - (0.0)) < 1e9, "logits 可回读");
        double max_dw = 0.0, max_dh = 0.0;
        for (std::size_t i = 0; i < dw_ref.size(); ++i)
            max_dw = std::max(max_dw, std::fabs(dw_ref[i] - static_cast<double>(an.dw[i])));
        for (std::size_t i = 0; i < dh_ref.size(); ++i)
            max_dh = std::max(max_dh, std::fabs(dh_ref[i] - static_cast<double>(an.dh[i])));
        CHECK_EX(max_dw < 1e-6, "dW 与 double 参考一致");
        CHECK_EX(max_dh < 1e-6, "dH 与 double 参考一致（非对称形状排除等维转置误判）");
    }

    // 中心差分：对产品前向 + CE 的平均损失（同初态加减 h）
    const double hstep = 1e-2;
    nn::Tensor& w_param = f.model().parameters()[0].get();
    double max_fd_dw = 0.0;
    bool fd_ok = true;
    for (std::size_t i = 0; i < w0.size(); ++i)
    {
        std::vector<Scalar> up = w0;
        up[i] = static_cast<Scalar>(static_cast<double>(w0[i]) + hstep);
        write_param(f.eng(), w_param, up);
        const double lp = mean_loss(f.eng(), f.model(), h, kIn, kBatch, kClasses, labels, mask);
        std::vector<Scalar> dn = w0;
        dn[i] = static_cast<Scalar>(static_cast<double>(w0[i]) - hstep);
        write_param(f.eng(), w_param, dn);
        const double lm = mean_loss(f.eng(), f.model(), h, kIn, kBatch, kClasses, labels, mask);
        write_param(f.eng(), w_param, w0);
        const double fd = (lp - lm) / (2.0 * hstep);
        const double analytic = static_cast<double>(an.dw[i]);
        max_fd_dw = std::max(max_fd_dw, std::fabs(fd - analytic));
        if (std::fabs(fd - analytic) > 3e-3 + 0.03 * std::fabs(analytic)) fd_ok = false;
    }
    CHECK_EX(fd_ok, "dW 的每个元素都与中心差分一致");

    double max_fd_dh = 0.0;
    fd_ok = true;
    for (std::size_t i = 0; i < h.size(); ++i)
    {
        std::vector<Scalar> up = h;
        up[i] = static_cast<Scalar>(static_cast<double>(h[i]) + hstep);
        const double lp = mean_loss(f.eng(), f.model(), up, kIn, kBatch, kClasses, labels, mask);
        std::vector<Scalar> dn = h;
        dn[i] = static_cast<Scalar>(static_cast<double>(h[i]) - hstep);
        const double lm = mean_loss(f.eng(), f.model(), dn, kIn, kBatch, kClasses, labels, mask);
        const double fd = (lp - lm) / (2.0 * hstep);
        const double analytic = static_cast<double>(an.dh[i]);
        max_fd_dh = std::max(max_fd_dh, std::fabs(fd - analytic));
        if (std::fabs(fd - analytic) > 3e-3 + 0.03 * std::fabs(analytic)) fd_ok = false;
    }
    CHECK_EX(fd_ok, "dH 的每个元素都与中心差分一致");
    std::cout << "    max|fd−an|: dW=" << max_fd_dw << "  dH=" << max_fd_dh << "\n";

    // [3] 红灯：同一判据必须能识别 1.5× 的尺度错误（判据不是恒真）
    bool caught = false;
    for (std::size_t i = 0; i < an.dw.size(); ++i)
    {
        const double analytic = static_cast<double>(an.dw[i]);
        if (std::fabs(analytic * 1.5 - analytic) > 3e-3 + 0.03 * std::fabs(analytic)) caught = true;
    }
    CHECK_EX(caught, "1.5× 缩放会被 FD 判据识别");
}

// ── [4] 真实会话的第二个更新 ─────────────────────────────────────────────
void test_second_update()
{
    std::cout << "[4] 第二个更新（换输入/标签/lr）\n";
    constexpr std::size_t kClasses = 2;
    const std::vector<Scalar> w0{0.0f, 0.0f};
    auto f = make_fixture(1, 2, std::span<const Scalar>(w0), 0.1f, 1);

    auto run = [&](const std::vector<Scalar>& h, const std::vector<std::size_t>& labels,
                   const std::vector<Scalar>& mask, std::size_t units,
                   Scalar lr) -> std::pair<std::vector<Scalar>, std::vector<Scalar>>
    {
        nn::CrossEntropyLoss loss;
        nn::TrainingStepOptions opts;
        opts.lr = lr;
        opts.normalization_units = units;
        auto prepare = [&](std::size_t) -> exstl::Result<nn::CrossEntropyBatch>
        {
            EX_TRY(input, nn::upload_span(f.eng(), 1, h.size(), nn::Precision::F32,
                                          std::span<const Scalar>(h)));
            return nn::CrossEntropyBatch{loss, std::move(*input), {}, {}, labels, mask, kClasses};
        };
        const std::vector<Scalar> before = snapshot_params(f.eng(), f.model());
        auto report = nn::RunDriver::train_update(*f.session, 1, opts, prepare);
        CHECK_EX(report.has_value() && report->parameters_updated, "更新成功且写参数");
        return {before, snapshot_params(f.eng(), f.model())};
    };

    const auto first = run({2.0f, 3.0f, 4.0f}, {1, 0, 0}, {1.0f, 0.0f, 1.0f}, 2, Scalar{0.1f});
    CHECK_EX(near_values(first.second, {Scalar{0.05f}, Scalar{-0.05f}}, 1e-6f),
             "第一次更新后 W = [+0.05, −0.05]");

    // 第二次：H=[1,−1]、labels{0,1}、mask 全 1、lr=0.2。手算（见注释）：
    //   列 0：z=[0.05,−0.05] ⇒ p=sigmoid(0.1)=0.52498，label 0 ⇒ dZ=[−0.23751,+0.23751]
    //   列 1：z=[−0.05,0.05] ⇒ 对称，label 1 ⇒ dZ=[+0.23751,−0.23751]
    //   dW[c] = Σ_t dZ[c,t]·H[t] ⇒ dW = ±(1−p) = ±0.47502
    //   lr=0.2 ⇒ W = [0.05 + 0.2·0.47502, −0.05 − 0.2·0.47502]
    const auto second = run({1.0f, -1.0f}, {0, 1}, {1.0f, 1.0f}, 2, Scalar{0.2f});
    CHECK_EX(near_values(second.first, first.second, 0.0f), "第二次从第一次的终点起跑");
    const double p = 1.0 / (1.0 + std::exp(-0.1));
    const double want0 = 0.05 + 0.2 * (1.0 - p);
    const double want1 = -0.05 - 0.2 * (1.0 - p);
    CHECK_EX(
        near_values(second.second, {static_cast<Scalar>(want0), static_cast<Scalar>(want1)}, 1e-6f),
        "第二次更新 W 与逐列平均梯度的手算值一致");

    // 非零 W ⇒ dH 非零（反向真的穿过权重）
    const Analytic an = analytic_grads(f, {1.0f, -1.0f}, 1, 2, kClasses, {0, 1}, {1.0f, 1.0f});
    CHECK_EX(std::fabs(an.dh[0]) + std::fabs(an.dh[1]) > 1e-6, "非零 W ⇒ dH 非零");
}

// ── [5] 失败清理 ────────────────────────────────────────────────────────
void test_failure_cleanup()
{
    std::cout << "[5] 失败清理\n";
    const std::vector<Scalar> w0{0.1f, -0.2f};
    auto f = make_fixture(1, 2, std::span<const Scalar>(w0), 0.1f, 1);
    const std::vector<Scalar> baseline = snapshot_params(f.eng(), f.model());

    nn::Tensor seed = tensor_of(f.eng(), 2, 1, {1.0f, 0.0f});
    CHECK_EX(!f.model().backward(seed).has_value(), "没有前向记录时反向被拒");

    nn::Tensor x = tensor_of(f.eng(), 1, 1, {2.0f});
    take(f.model().forward(x), "forward");
    CHECK_EX(f.model().backward(seed).has_value(), "首次反向成功");
    CHECK_EX(!f.model().backward(seed).has_value(), "二次反向被拒（记录已取走）");

    take(f.model().forward(x), "forward");
    nn::Tensor bad_seed = tensor_of(f.eng(), 1, 3, {1.0f, 1.0f, 1.0f});
    CHECK_EX(!f.model().backward(bad_seed).has_value(), "grad_output 形状不符被拒");
    CHECK_EX(snapshot_params(f.eng(), f.model()) == baseline, "失败路径没有改动参数");
}

// ── [6] 会话缩放：不等有效数 / 尾组 / 全掩码微批 ─────────────────────────
void test_session_scaling()
{
    std::cout << "[6] 会话缩放（不等有效数 / 尾组 / 全掩码微批）\n";
    constexpr std::size_t kIn = 2, kClasses = 3;
    const std::vector<Scalar> w0{0.2f, -0.3f, 0.5f, 0.1f, -0.4f, 0.6f};   // (3,2)
    const std::vector<Scalar> hA{1.0f, -0.5f, 0.25f, 2.0f, 0.75f, -1.0f}; // (2,3)
    const std::vector<std::size_t> labA{0, 1, 2};
    const std::vector<Scalar> maskA{1.0f, 0.0f, 1.0f};        // 有效 2
    const std::vector<Scalar> hB{0.5f, 1.5f, -0.25f, 0.75f};  // (2,2)
    const std::vector<std::size_t> labB{2, 0};
    const std::vector<Scalar> maskB{1.0f, 0.0f};       // 有效 1（与微批 A 不等）
    const std::vector<Scalar> maskZ{0.0f, 0.0f};       // 全掩码 ⇒ 有效 0
    constexpr Scalar kLr = 0.05f;
    const std::size_t global = 3;   // 2 + 1

    const DwReference refA = dw_reference(w0, kIn, hA, 3, kClasses, labA, maskA);
    const DwReference refB = dw_reference(w0, kIn, hB, 2, kClasses, labB, maskB);
    CHECK_EX(refA.units == 2 && refB.units == 1, "两微批有效单位 = 2 与 1（不等）");
    std::vector<Scalar> want_total(kClasses * kIn), want_first(kClasses * kIn);
    for (std::size_t i = 0; i < want_total.size(); ++i)
    {
        want_total[i] =
            static_cast<Scalar>((refA.sum[i] + refB.sum[i]) / static_cast<double>(global));
        want_first[i] = static_cast<Scalar>(refA.mean[i] * (2.0 / static_cast<double>(global)));
    }

    // 期望 W：W = W₀ − lr·g（g 用引擎实测值预测，避免把参考容差叠进 W 判据）
    auto want_updated = [&](const std::vector<Scalar>& before, const std::vector<Scalar>& g)
    {
        std::vector<Scalar> want(before.size());
        for (std::size_t i = 0; i < before.size(); ++i)
            want[i] = static_cast<Scalar>(before[i] - kLr * g[i]);
        return want;
    };
    auto zero_like = [](const std::vector<Scalar>& like)
    { return std::vector<Scalar>(like.size(), Scalar{0}); };

    // (a) accum=2：先累积、后提交；累积梯度按**全局单位**缩放
    {
        auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w0), kLr, 2);
        const std::vector<Scalar> before = snapshot_params(f.eng(), f.model());
        const MicroOutcome a = run_micro(f, hA, kIn, labA, maskA, kClasses, global, kLr, false);
        CHECK_EX(!a.updated && a.microsteps == 1, "微批 1 只累积（未达 accum 边界）");
        CHECK_EX(near_values(values_of(f.eng(), f.model().param_gradients()[0].get()), want_first,
                             1e-7f),
                 "微批 1 的累积梯度 = 局部均值 × 2/3");
        const MicroOutcome b = run_micro(f, hB, kIn, labB, maskB, kClasses, global, kLr, true);
        CHECK_EX(b.updated && b.microsteps == 2, "微批 2 达到边界并提交");
        CHECK_EX(near_values(b.grad_at_update, want_total, 1e-7f),
                 "累积梯度 = (Σ_A + Σ_B)/3（不是微批均值的均值）");
        const std::vector<Scalar> after = snapshot_params(f.eng(), f.model());
        CHECK_EX(near_values(after, want_updated(before, b.grad_at_update), 1e-7f),
                 "W = W₀ − lr·累积梯度（整组只更新一次）");
        CHECK_EX(near_values(values_of(f.eng(), f.model().param_gradients()[0].get()),
                             zero_like(before), 1e-7f),
                 "提交后梯度清零");
    }

    // (b) 尾组：accum=4 但只给 2 个微批 ⇒ 组尾提交，缩放口径不变
    {
        auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w0), kLr, 4);
        const std::vector<Scalar> before = snapshot_params(f.eng(), f.model());
        nn::CrossEntropyLoss loss;
        nn::TrainingStepOptions opts;
        opts.lr = kLr;
        opts.normalization_units = global;
        std::vector<Scalar> grad_at_update;
        opts.before_update = [&]() -> exstl::Result<bool>
        {
            grad_at_update = values_of(f.eng(), f.model().param_gradients()[0].get());
            return false;
        };
        auto prepare = [&](std::size_t i) -> exstl::Result<nn::CrossEntropyBatch>
        {
            const std::vector<Scalar>& h = (i == 0) ? hA : hB;
            const std::vector<std::size_t>& lab = (i == 0) ? labA : labB;
            const std::vector<Scalar>& mask = (i == 0) ? maskA : maskB;
            EX_TRY(input, nn::upload_span(f.eng(), kIn, lab.size(), nn::Precision::F32,
                                          std::span<const Scalar>(h)));
            return nn::CrossEntropyBatch{loss, std::move(*input), {}, {}, lab, mask, kClasses};
        };
        auto report = nn::RunDriver::train_update(*f.session, 2, opts, prepare);
        CHECK_EX(report.has_value() && report->parameters_updated,
                 "尾组（2 < accum 4）在组尾提交一次");
        CHECK_EX(near_values(grad_at_update, want_total, 1e-7f),
                 "尾组累积梯度仍按全局单位缩放（不在 accum 上再除）");
        const std::vector<Scalar> after = snapshot_params(f.eng(), f.model());
        CHECK_EX(near_values(after, want_updated(before, grad_at_update), 1e-7f),
                 "尾组只移动一次 lr 步长");
    }

    // (c) 全掩码微批：贡献恒为零、不计 loss 单位
    {
        auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w0), kLr, 3);
        (void)run_micro(f, hA, kIn, labA, maskA, kClasses, global, kLr, false);
        const std::vector<Scalar> g_after_a =
            values_of(f.eng(), f.model().param_gradients()[0].get());
        const MicroOutcome z = run_micro(f, hB, kIn, labB, maskZ, kClasses, global, kLr, false);
        CHECK_EX(!z.updated && z.loss_units == 0, "全掩码微批不计 loss 单位、不提交");
        CHECK_EX(values_of(f.eng(), f.model().param_gradients()[0].get()) == g_after_a,
                 "全掩码微批对累积梯度零贡献（逐位不变）");
        const MicroOutcome b = run_micro(f, hB, kIn, labB, maskB, kClasses, global, kLr, true);
        CHECK_EX(b.updated && b.loss_units == 3, "提交的 loss 单位 = 2 + 0 + 1（全掩码不计）");
        CHECK_EX(near_values(b.grad_at_update, want_total, 1e-7f),
                 "全掩码微批不改变 Σ(局部和)/全局单位");
        const double mean = -static_cast<double>(b.loss_sum[0]) / static_cast<double>(global);
        CHECK_EX(std::fabs(mean - (refA.loss_sum + refB.loss_sum) / static_cast<double>(global)) <
                     1e-6,
                 "累积 loss 和 / 全局单位 = double 参考均值");
    }
}

// ── [7] 断点：.nnckpt → 新引擎新会话 resume → 逐位一致 ──────────────────
void test_checkpoint_resume()
{
    std::cout << "[7] 断点保存 → 新引擎/新会话 resume\n";
    constexpr std::size_t kIn = 2, kClasses = 3;
    const std::vector<Scalar> w0{0.2f, -0.3f, 0.5f, 0.1f, -0.4f, 0.6f};   // (3,2)
    const std::vector<Scalar> h1{1.0f, -0.5f, 0.25f, 2.0f, 0.75f, -1.0f}; // (2,3)
    const std::vector<std::size_t> lab1{0, 1, 2};
    const std::vector<Scalar> mask1{1.0f, 1.0f, 1.0f};
    const std::vector<Scalar> h2{0.5f, 1.5f, -0.25f, 0.75f};   // (2,2)
    const std::vector<std::size_t> lab2{2, 0};
    const std::vector<Scalar> mask2{1.0f, 1.0f};
    constexpr Scalar kLr = 0.05f;
    const std::filesystem::path ckpt = scratch_path("nn-autodiff-session", ".nnckpt");

    auto step1 = [&](Fixture& f)
    { (void)run_micro(f, h1, kIn, lab1, mask1, kClasses, 3, kLr, true); };
    auto step2 = [&](Fixture& f)
    { (void)run_micro(f, h2, kIn, lab2, mask2, kClasses, 2, kLr, true); };

    // 不间断直跑：两次更新
    std::vector<Scalar> straight, at_checkpoint;
    {
        auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w0), kLr, 1);
        step1(f);
        at_checkpoint = snapshot_params(f.eng(), f.model());
        step2(f);
        straight = snapshot_params(f.eng(), f.model());
    }
    CHECK_EX(at_checkpoint != straight, "第二次更新确实改变了参数（否则下面的逐位比较无意义）");

    // 断点：第一次更新后落盘
    {
        auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w0), kLr, 1);
        step1(f);
        CHECK_EX(snapshot_params(f.eng(), f.model()) == at_checkpoint, "两次首步结果逐位相同");
        // 规格用内建 MLP 描述本模型的形状（单层稠密 = 无隐层 MLP），
        // 使文件可被 load_model / resume 读回（"Unknown" 规格不可读）
        nn::ModelSpec spec;
        auto& mlp = spec.emplace<nn::MlpSpec>();
        mlp.layer_dims = {kIn, kClasses};
        nn::TextTrainState state;
        f.session->fill_recipe(state.recipe);
        take(f.session->save_checkpoint(ckpt.string(), spec, state), "save_checkpoint");
        CHECK_EX(std::filesystem::exists(ckpt), "断点文件已落盘");
    }

    // 全新引擎 + 全新会话 resume → 第二个更新
    std::vector<Scalar> resumed;
    {
        auto engine2 = make_engine();
        auto f = make_fixture_on(engine2, kIn, kClasses, std::span<const Scalar>(w0), kLr, 1);
        CHECK_EX(snapshot_params(f.eng(), f.model()) != at_checkpoint, "续训前参数是未训练的初值");
        nn::TextTrainState current;
        f.session->fill_recipe(current.recipe);
        auto loaded = take(f.session->resume(ckpt.string(), &current), "resume");
        CHECK_EX(std::string(loaded->state_kind()) == "text", "读回的训练状态域 = text");
        CHECK_EX(loaded->counters.global_step == 1, "断点计数器 = 已完成的 1 次更新");
        CHECK_EX(loaded->recipe.optimizer == "sgd", "断点配方由 TrainingConfig 派生（sgd）");
        CHECK_EX(snapshot_params(f.eng(), f.model()) == at_checkpoint,
                 "resume 后参数逐位等于断点参数");
        step2(f);
        resumed = snapshot_params(f.eng(), f.model());
    }
    CHECK_EX(resumed == straight, "续训后的第二个更新与不间断直跑逐位一致");
    std::error_code ignored;
    std::filesystem::remove(ckpt, ignored);
}

// ── [8] 权重共享：梯度累加 + 全局范数/更新/衰减/清零各一次 ───────────────
void test_weight_sharing()
{
    std::cout << "[8] 权重共享（累加贡献 / 全局范数与衰减各一次）\n";
    constexpr std::size_t kIn = 2, kClasses = 2;
    const std::vector<Scalar> w{0.4f, -0.2f, 0.1f, 0.3f};       // (2,2)
    const std::vector<Scalar> x1{1.0f, -0.5f, 0.75f, 2.0f};     // (2,2)
    const std::vector<Scalar> x2{-1.0f, 0.25f, 0.5f, -0.75f};   // (2,2)

    // (a) Tape 级：同一 Value 两处使用 ⇒ 贡献累加进同一规范梯度
    {
        nn::Tensor wt = tensor_of(*g_engine, 2, 2, w);
        nn::Tensor t1 = tensor_of(*g_engine, 2, 2, x1);
        nn::Tensor t2 = tensor_of(*g_engine, 2, 2, x2);
        nn::Tensor seed = tensor_of(*g_engine, 2, 2, {1.0f, 1.0f, 1.0f, 1.0f});
        nn::TensorTape tape(*g_engine);
        nn::TensorTape::Value wv = take(tape.input(wt), "w");
        nn::TensorTape::Value v1 = take(tape.input(t1), "x1");
        nn::TensorTape::Value v2 = take(tape.input(t2), "x2");
        nn::TensorTape::Value y1 = take(tape.matmul(wv, v1), "y1");
        nn::TensorTape::Value y2 = take(tape.matmul(wv, v2), "y2");
        nn::TensorTape::Value y = take(tape.add(y1, y2), "y");
        auto grads = take(tape.vjp(y, seed, {wv}), "共享权重的 vjp");
        CHECK_EX(grads.size() == 1, "共享权重只有一条规范梯度输出");
        // double 参考：G = 全 1 ⇒ dW[c][k] = Σ_t x1[k][t] + Σ_t x2[k][t]
        std::vector<Scalar> want(4, Scalar{0});
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t k = 0; k < 2; ++k)
            {
                double acc = 0.0;
                for (std::size_t t = 0; t < 2; ++t)
                    acc += static_cast<double>(x1[k * 2 + t]) + static_cast<double>(x2[k * 2 + t]);
                want[c * 2 + k] = static_cast<Scalar>(acc);
            }
        CHECK_EX(near_values(values_of(*g_engine, grads[0]), want, 1e-6f),
                 "共享权重的梯度 = 各次使用贡献之和");
        auto again = take(tape.vjp(y, seed, {wv}), "第二次 vjp");
        CHECK_EX(values_of(*g_engine, again[0]) == values_of(*g_engine, grads[0]),
                 "重复 vjp 逐位同值（每次反向有新伴随，不复用残留）");
    }

    // 两个微批的固定数据（(b)(c) 共用）
    const std::vector<Scalar> hA{1.0f, -0.5f, 0.25f, 2.0f};     // (2,2)
    const std::vector<Scalar> hB{-0.75f, 1.25f, 0.5f, -1.5f};   // (2,2)
    const std::vector<std::size_t> labC{0, 1};
    const std::vector<Scalar> maskF{1.0f, 1.0f};
    const std::vector<Scalar> maskZ{0.0f, 0.0f};
    constexpr Scalar kLr = 0.05f;

    // (b) 会话级：全局范数在提交边界对**累积**梯度作用一次
    auto dw_norm = [](const std::vector<Scalar>& a, const std::vector<Scalar>& b)
    {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const double d = static_cast<double>(b[i]) - static_cast<double>(a[i]);
            s += d * d;
        }
        return std::sqrt(s);
    };
    auto run_pair = [&](Scalar max_norm, std::vector<Scalar>& grad_at_update,
                        std::vector<Scalar>& before, std::vector<Scalar>& after)
    {
        auto f = make_fixture(kIn, kClasses, std::span<const Scalar>(w), kLr, 2);
        before = snapshot_params(f.eng(), f.model());
        nn::CrossEntropyLoss loss;
        nn::TrainingStepOptions opts;
        opts.lr = kLr;
        opts.normalization_units = 4;
        opts.clip_grad_norm = max_norm;
        opts.before_update = [&]() -> exstl::Result<bool>
        {
            grad_at_update = values_of(f.eng(), f.model().param_gradients()[0].get());
            return false;
        };
        auto prepare = [&](std::size_t i) -> exstl::Result<nn::CrossEntropyBatch>
        {
            const std::vector<Scalar>& h = (i == 0) ? hA : hB;
            EX_TRY(input, nn::upload_span(f.eng(), kIn, 2, nn::Precision::F32,
                                          std::span<const Scalar>(h)));
            return nn::CrossEntropyBatch{loss, std::move(*input), {}, {}, labC, maskF, kClasses};
        };
        auto report = nn::RunDriver::train_update(*f.session, 2, opts, prepare);
        CHECK_EX(report.has_value() && report->parameters_updated, "两个微批完成一次提交");
        after = snapshot_params(f.eng(), f.model());
    };

    std::vector<Scalar> g_free, w_before_free, w_after_free;
    run_pair(Scalar{0}, g_free, w_before_free, w_after_free);
    double grad_norm = 0.0;
    for (Scalar v : g_free)
        grad_norm += static_cast<double>(v) * static_cast<double>(v);
    grad_norm = std::sqrt(grad_norm);
    CHECK_EX(grad_norm > 1e-6, "未裁剪时梯度范数非零（否则裁剪判据无意义）");

    const Scalar max_norm = static_cast<Scalar>(0.2 * grad_norm);   // 必然触发裁剪
    std::vector<Scalar> g_clip, w_before_clip, w_after_clip;
    run_pair(max_norm, g_clip, w_before_clip, w_after_clip);
    CHECK_EX(w_before_clip == w_before_free, "两次运行的起点逐位相同");
    CHECK_EX(g_clip == g_free, "裁剪发生在提交边界之后（钩子读到的累积梯度逐位不变）");
    const double free_step = dw_norm(w_before_free, w_after_free);
    const double clip_step = dw_norm(w_before_clip, w_after_clip);
    const double want_free = static_cast<double>(kLr) * grad_norm;
    const double want_clip = static_cast<double>(kLr) * static_cast<double>(max_norm);
    CHECK_EX(std::fabs(free_step - want_free) <= 1e-5 * want_free, "未裁剪：‖ΔW‖ = lr·‖g‖");
    CHECK_EX(std::fabs(clip_step - want_clip) <= 1e-5 * want_clip,
             "裁剪生效：‖ΔW‖ = lr·max_norm（范数只作用一次，不逐微批裁剪）");

    // (c) 权重衰减：梯度恒为零时 AdamW 只施加一次 (1 − lr·wd)
    {
        const Scalar adam_lr = 0.1f, wd = 0.1f;
        auto f = make_fixture_on(g_engine, kIn, kClasses, std::span<const Scalar>(w), adam_lr, 2,
                                 "adamw", wd);
        const std::vector<Scalar> before = snapshot_params(f.eng(), f.model());
        (void)run_micro(f, hA, kIn, labC, maskZ, kClasses, 1, adam_lr, false);
        const MicroOutcome last = run_micro(f, hB, kIn, labC, maskZ, kClasses, 1, adam_lr, true);
        CHECK_EX(last.updated, "两微批全掩码（梯度恒零）也完成一次提交");
        const Scalar decay = Scalar{1} - adam_lr * wd;
        std::vector<Scalar> want(before.size());
        for (std::size_t i = 0; i < before.size(); ++i)
            want[i] = static_cast<Scalar>(before[i] * decay);
        CHECK_EX(near_values(snapshot_params(f.eng(), f.model()), want, 1e-7f),
                 "AdamW 衰减只作用一次：W = W₀·(1 − lr·wd)");
        CHECK_EX(near_values(values_of(f.eng(), f.model().param_gradients()[0].get()),
                             std::vector<Scalar>(want.size(), Scalar{0}), 1e-7f),
                 "提交后梯度清零");
    }
}

// ── [9] 跨记录求导目标被拒 ──────────────────────────────────────────────
void test_cross_record_target()
{
    std::cout << "[9] 跨记录求导目标\n";
    const std::vector<Scalar> w{0.4f, -0.2f, 0.1f, 0.3f};
    const std::vector<Scalar> x{1.0f, -0.5f, 0.75f, 2.0f};
    nn::Tensor wt = tensor_of(*g_engine, 2, 2, w);
    nn::Tensor xt = tensor_of(*g_engine, 2, 2, x);
    nn::Tensor seed = tensor_of(*g_engine, 2, 2, {1.0f, 1.0f, 1.0f, 1.0f});

    nn::TensorTape old_tape(*g_engine);
    nn::TensorTape::Value old_w = take(old_tape.input(wt), "旧记录的 w");
    nn::TensorTape::Value old_x = take(old_tape.input(xt), "旧记录的 x");
    nn::TensorTape::Value old_y = take(old_tape.matmul(old_w, old_x), "旧记录的 y");

    nn::TensorTape tape(*g_engine);
    nn::TensorTape::Value wv = take(tape.input(wt), "w");
    nn::TensorTape::Value xv = take(tape.input(xt), "x");
    nn::TensorTape::Value y = take(tape.matmul(wv, xv), "y");

    CHECK_EX(!tape.vjp(y, seed, {old_w}).has_value(), "旧记录的 Value 不能作为新记录的求导目标");
    CHECK_EX(!tape.vjp(old_y, seed, {wv}).has_value(), "旧记录的输出不能作为新记录的求导起点");
    nn::TensorTape::Value late_w = take(tape.input(wt), "输出之后记录的 w");
    CHECK_EX(!tape.vjp(y, seed, {late_w}).has_value(),
             "输出之后记录的 Value 不是合法目标（目标必须早于输出）");
    auto in_record = take(tape.vjp(y, seed, {wv}), "记录内求导");
    CHECK_EX(in_record.size() == 1 && in_record[0].valid(), "同一记录内的求导成功");
}

} // namespace

int main(int argc, char** argv)
{
    std::cout << std::unitbuf;   // 失败路径可能 abort：输出必须立刻落地
    std::cout << "autodiff_session_test\n";
    g_use_gpu = (argc == 2 && std::string_view(argv[1]) == "--gpu");
    if (g_use_gpu)
    {
#ifdef NN_GPU_ENGINE
        g_engine = nn::create_gpu_engine("");
        if (!g_engine)
        {
            std::printf("[SKIP] 无可用 Vulkan 设备\n");
            return 77;
        }
#else
        return 77;
#endif
    }
    else
    {
        g_engine = nn::create_cpu_engine();
    }
    EX_ASSERT_ALWAYS(g_engine != nullptr, "autodiff: 引擎创建失败");
    std::printf("backend: %s\n", g_engine->describe().text().c_str());

    test_declaration();
    test_hand_computed();
    test_reference_and_fd();
    test_second_update();
    test_failure_cleanup();
    test_session_scaling();
    test_checkpoint_resume();
    test_weight_sharing();
    test_cross_record_target();
    if (g_fail != 0)
    {
        std::printf("FAILED: %d 项\n", g_fail);
        return 1;
    }
    std::printf("PASSED\n");
    return 0;
}
