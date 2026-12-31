// ── update_recipe_test — 更新配方声明 / 帧内系数 / 断点载入（B02）────────────
//
// 待证命题（42 号 §6 B02）：
//   [1] 声明与实现同源：`kOptimizerTable` 的 kind ↔ 名字一致；每个优化器的
//       `recipe()` 槽表 × 参数数 = `state_slots()` 的展开数；系数顺序与
//       step/decay 规则自洽；不可捕获的算法必须给出原因。
//   [2] **声明不受首次调用顺序影响**：Momentum/Adam 在前一次用 FP32 调过
//       `recipe()` 之后，FP16 实例必须仍然声明 F16（槽表若放在函数内 static，
//       第一次的精度会被钉死）。
//   [3] 断点载入两阶段：多参数不越界（槽名按每参数表取）；数量/形状不符在
//       **任何写之前**报错（参数与状态零改动）。
//   [4] 帧内系数的唯一推导点：偏置修正用**将要提交**的步号；无状态算法不消费
//       步号；AdamW 的衰减因子 = 1 − lr·wd。
//   [5] 独立标量参考（double，测试侧自算，不调用产品数学）：SGD / Momentum /
//       Adam / AdamW 两步、动态 lr、wd 开关、零梯度只衰减。AdamW 的衰减
//       **直接作用于参数**（不混进矩），且顺序是先衰减后更新。
//
// 退出码：0 = 通过，1 = 失败。
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#define NN_TEST_COUNTER g_fail
#include "test_common.hpp"
import nn.core;
import nn.engine;
import nn.opt;

namespace
{
int g_fail = 0;
bool g_gpu = false;

using Vec = std::vector<double>;

// 设备由 `--gpu` 决定（GPU 变体必须真的在 Vulkan 上跑；不可用返回 77 = SKIP，
// 与其余测试同一口径）。声明/断点语义与设备无关，但优化器数学经引擎执行。
[[nodiscard]] std::shared_ptr<nn::ComputeEngine> make_engine()
{
    if (!g_gpu) return nn::create_cpu_engine();
    auto gpu = nn::create_gpu_engine("");
    if (!gpu)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", nn::last_error());
        std::exit(77);
    }
    return gpu;
}

// ── 宿主往返（测试侧 I/O）────────────────────────────────────────────────
nn::Tensor upload(nn::ComputeEngine& e, std::size_t rows, std::size_t cols, const Vec& values)
{
    auto t = e.create_tensor(rows, cols, nn::Precision::F32, nn::InitSpec::zero());
    EX_ASSERT_ALWAYS(t.valid(), "create_tensor");
    nn::Matrix m(rows, cols);
    EX_ASSERT_ALWAYS(m.span().size() == values.size(), "upload size");
    for (std::size_t i = 0; i < values.size(); ++i)
        m.span()[i] = static_cast<nn::Scalar>(values[i]);
    EX_ASSERT_ALWAYS(e.copy_from(t, m), "copy_from");
    return t;
}

Vec download(nn::ComputeEngine& e, const nn::Tensor& t)
{
    auto v = nn::download_vector(e, t);
    EX_ASSERT_ALWAYS(v, "download_vector");
    Vec out(v->size());
    for (std::size_t i = 0; i < v->size(); ++i)
        out[i] = static_cast<double>((*v)[i]);
    return out;
}

bool same_exact(const Vec& a, const Vec& b)
{ return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0; }

// ── 固定夹具：三个参数张量（含 (n,1)/(1,n)），正负混合，部分梯度为 0 ──────
struct Fixture
{
    std::shared_ptr<nn::ComputeEngine> owner = make_engine();
    nn::ComputeEngine& engine = *owner;
    std::vector<nn::Tensor> params, grads;
    std::vector<nn::TensorRef> pref, gref;

    void build()
    {
        const std::size_t shapes[][2] = {{2, 2}, {3, 1}, {1, 4}};
        for (std::size_t k = 0; k < 3; ++k)
        {
            const std::size_t r = shapes[k][0], c = shapes[k][1];
            Vec p(r * c), g(r * c);
            for (std::size_t i = 0; i < r * c; ++i)
            {
                // 正负交替、非零；梯度按位置交替（每 3 个留一个 0）
                p[i] = 0.3 - 0.11 * static_cast<double>((i * 5 + k * 3) % 7);
                g[i] = ((i + k) % 3 == 0) ? 0.0 : 0.05 * static_cast<double>((i * 3 + k) % 5 - 2);
            }
            params.push_back(upload(engine, r, c, p));
            grads.push_back(upload(engine, r, c, g));
        }
        for (auto& p : params)
            pref.emplace_back(p);
        for (auto& g : grads)
            gref.emplace_back(g);
    }

    [[nodiscard]] std::vector<Vec> snapshot_params() const
    {
        std::vector<Vec> out;
        for (const auto& p : params)
            out.push_back(download(engine, p));
        return out;
    }
    [[nodiscard]] std::vector<Vec> snapshot_state(nn::Optimizer& opt)
    {
        std::vector<nn::Tensor> slots;
        EX_ASSERT_ALWAYS(opt.save_state(slots), "save_state");
        std::vector<Vec> out;
        for (const auto& s : slots)
            out.push_back(download(engine, s));
        return out;
    }
};

[[nodiscard]] std::unique_ptr<nn::Optimizer> make(Fixture& f, const char* name, nn::Scalar lr,
                                                  nn::Scalar wd = 0,
                                                  nn::Precision state = nn::Precision::F32)
{
    nn::PrecisionProfile profile;
    profile.optimizer = state;
    auto opt = nn::create_optimizer(name, f.engine, f.pref, f.gref, lr, wd, profile, 0.9f, 0.999f);
    EX_ASSERT_ALWAYS(opt, "create_optimizer");
    return std::move(*opt);
}

// ══════════════════════════════════════════════════════════════════════════
// [1] 声明与实现同源
// ══════════════════════════════════════════════════════════════════════════
void test_declaration_matches_implementation()
{
    std::cout << "[1] kOptimizerTable ↔ recipe / state_slots\n";
    Fixture f;
    f.build();
    for (const auto& meta : nn::optimizer_table())
    {
        CHECK(nn::optimizer_kind_name(meta.kind) == meta.name,
              ("kind 与名字一致: " + std::string(meta.name)).c_str());
        auto opt = make(f, std::string(meta.name).c_str(), 0.01f, 0.01f);
        const nn::UpdateRecipe r = opt->recipe();
        std::vector<nn::Tensor> slots;
        EX_ASSERT_ALWAYS(opt->state_slots(slots), "state_slots");
        CHECK(slots.size() == r.slots().size() * f.params.size(),
              ("槽数 = 每参数槽 × 参数数: " + std::string(meta.name)).c_str());
        CHECK(r.coefficient(nn::Coefficient::Lr).has_value(), "每个算法都消费 lr 系数");
        // bias-corrected ⇔ 有 m/v；无状态算法不得有步号语义
        if (r.step == nn::StepRule::BiasCorrected)
            CHECK(opt->state_step() == 0 && r.eps == nn::EpsPlacement::OutsideSqrt,
                  "自适应家族：t 从 0 起且 eps 在根号外");
        else CHECK(opt->state_step() == 0, "无状态家族：state_step 恒 0");
        if (!r.captured) CHECK(!r.capture_disabled_reason.empty(), "不可捕获必须说明原因");
        if (!r.vendor_kernel.empty())
            CHECK(std::string(r.vendor_kernel) == "quantized_adamw_step", "厂商内核名随声明披露");
    }
}

// ══════════════════════════════════════════════════════════════════════════
// [2] 精度声明不受调用顺序影响（P1 回归：函数内 static 会把首次精度钉死）
// ══════════════════════════════════════════════════════════════════════════
void test_precision_is_not_latched()
{
    std::cout << "[2] 槽表精度不受首次调用顺序影响\n";
    Fixture f;
    f.build();
    for (const char* name : {"sgd_momentum", "adam", "muon"})
    {
        auto f32 = make(f, name, 0.01f, 0.0f, nn::Precision::F32);
        auto f16 = make(f, name, 0.01f, 0.0f, nn::Precision::F16);
        CHECK(f32->recipe().slots()[0].precision == nn::Precision::F32,
              (std::string(name) + ": FP32 实例声明 F32").c_str());
        CHECK(f16->recipe().slots()[0].precision == nn::Precision::F16,
              (std::string(name) + ": 随后建的 FP16 实例必须声明 F16（不得沿用 FP32）").c_str());
        // 再回到 FP32：两个方向都不许被前一次调用污染
        auto f32_again = make(f, name, 0.01f, 0.0f, nn::Precision::F32);
        CHECK(f32_again->recipe().slots()[0].precision == nn::Precision::F32,
              (std::string(name) + ": 回到 FP32 仍是 F32").c_str());
    }
}

// ══════════════════════════════════════════════════════════════════════════
// [3] 断点载入：多参数不越界；错误发生在任何写之前（P1 回归）
// ══════════════════════════════════════════════════════════════════════════
void test_load_state_two_phase()
{
    std::cout << "[3] load_state：多参数槽名与\"先校验后写\"\n";
    Fixture f;
    f.build();
    auto opt = make(f, "adam", 0.01f);
    EX_ASSERT_ALWAYS(opt->step(), "step");   // 让 m/v 非零，便于断言"未被改写"
    std::vector<nn::Tensor> blobs;
    EX_ASSERT_ALWAYS(opt->save_state(blobs), "save_state");
    CHECK(blobs.size() == 6, "3 参数 Adam 的槽数 = 6（每参数 m/v）");

    const auto params_before = f.snapshot_params();
    const auto state_before = f.snapshot_state(*opt);

    // (a) 数量不符 → 报错，且零写
    {
        auto fewer = std::span<const nn::Tensor>(blobs.data(), blobs.size() - 1);
        auto r = opt->load_state(fewer);
        CHECK(!r.has_value(), "数量不符 → 报错");
        CHECK(same_exact(params_before[0], f.snapshot_params()[0]), "数量不符：参数零写");
        const auto after = f.snapshot_state(*opt);
        bool untouched = true;
        for (std::size_t i = 0; i < after.size(); ++i)
            untouched = untouched && same_exact(state_before[i], after[i]);
        CHECK(untouched, "数量不符：状态零写");
    }

    // (b) 第 4 个槽（i=3 → 每参数表下标 1 = "v"）形状不符 → 报错在写之前，
    //     且槽名取自**每参数**表（旧实现用展开下标索引会越界/取到错名字）
    {
        std::vector<nn::Tensor> bad = blobs;
        bad[3] = upload(f.engine, 1, 1, Vec(1, 0.0));
        auto r = opt->load_state(bad);
        CHECK(!r.has_value(), "形状不符 → 报错");
        if (!r)
        {
            const std::string msg = r.error().message;
            CHECK(msg.find("（v）") != std::string::npos,
                  ("错误消息按每参数槽名报 v（实际: " + msg + "）").c_str());
        }
        const auto after = f.snapshot_state(*opt);
        bool untouched = true;
        for (std::size_t i = 0; i < after.size(); ++i)
            untouched = untouched && same_exact(state_before[i], after[i]);
        CHECK(untouched, "形状不符：前序槽不得被部分改写（两阶段载入）");
    }

    // (c) 合法载入：回填到另一实例后状态逐位一致
    {
        auto copy = make(f, "adam", 0.01f);
        std::vector<Vec> host;
        for (const auto& b : blobs)
            host.push_back(download(f.engine, b));
        std::vector<nn::Tensor> fresh;
        for (std::size_t i = 0; i < blobs.size(); ++i)
            fresh.push_back(upload(f.engine, blobs[i].rows(), blobs[i].cols(), host[i]));
        auto r = copy->load_state(fresh);
        CHECK(r.has_value(), "合法状态载入成功");
        const auto got = f.snapshot_state(*copy);
        bool same = got.size() == state_before.size();
        for (std::size_t i = 0; same && i < got.size(); ++i)
            same = same_exact(state_before[i], got[i]);
        CHECK(same, "载入后状态逐位一致");
    }
}

// ══════════════════════════════════════════════════════════════════════════
// [4] 帧内系数：唯一推导点
// ══════════════════════════════════════════════════════════════════════════
void test_coefficients()
{
    std::cout << "[4] coefficients_for：偏置修正用将要提交的步号\n";
    const nn::Scalar lr = 0.0125f;
    // 参考侧用**产品同精度的 β**（β 存在 f32）：差异必须来自公式/步号，而不是
    // double↔float 的表示误差（1−0.999f 与 1−0.999 相对差 4.7e-5）。
    const double b1 = static_cast<double>(nn::Scalar{0.9f});
    const double b2 = static_cast<double>(nn::Scalar{0.999f});

    const auto adam = nn::make_recipe(nn::OptimizerKind::Adam,
                                      nn::UpdateMath{0.9f, 0.999f, 1e-8f, nn::Scalar{0}});
    for (std::uint64_t t : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{7}})
    {
        const auto c = nn::coefficients_for(adam, lr, t);
        // 比较 bc = 1/inv（**不比较 inv 本身**）：inv 在 t 小时是 1/(1e-3) 量级，
        // 1−β^t 的 f32 舍入（~1e-7 绝对）经倒数放大成 1e-4 相对误差，判据会被
        // 表示误差而非公式错误触发。bc 的绝对误差恒在 f32 eps 量级 ⇒ 5e-7 绝对判据；
        // 步号写错（t→t+1）在 bc 上差 1e-3 以上，判别力不受影响。
        const double got1 = 1.0 / static_cast<double>(c.inv_bias1);
        const double got2 = 1.0 / static_cast<double>(c.inv_bias2);
        const double want1 = 1.0 - std::pow(b1, static_cast<double>(t));
        const double want2 = 1.0 - std::pow(b2, static_cast<double>(t));
        CHECK(std::fabs(got1 - want1) < 5e-7, "1/inv_bias1 = 1−β₁^t，t = 将要提交的步号");
        CHECK(std::fabs(got2 - want2) < 5e-7, "1/inv_bias2 = 1−β₂^t");
        CHECK(c.decay == nn::Scalar{1}, "Adam 无衰减系数");
    }

    const auto sgd = nn::make_recipe(nn::OptimizerKind::Sgd, nn::UpdateMath{});
    const auto sc = nn::coefficients_for(sgd, lr, 9);
    CHECK(sc.lr == lr && sc.inv_bias1 == nn::Scalar{1} && sc.inv_bias2 == nn::Scalar{1},
          "无状态算法：步号不参与任何系数");

    const auto adamw =
        nn::make_recipe(nn::OptimizerKind::AdamW, nn::UpdateMath{0.9f, 0.999f, 1e-8f, 0.1f});
    CHECK(adamw.decay == nn::DecayRule::Decoupled, "wd ≠ 0 ⇒ 解耦衰减进计划身份");
    const auto wc = nn::coefficients_for(adamw, lr, 1);
    CHECK(std::fabs(static_cast<double>(wc.decay) - (1.0 - 0.0125 * 0.1)) < 1e-7,
          "衰减因子 = 1 − lr·wd");
    const auto adamw0 =
        nn::make_recipe(nn::OptimizerKind::AdamW, nn::UpdateMath{0.9f, 0.999f, 1e-8f, 0.0f});
    CHECK(adamw0.decay == nn::DecayRule::None, "wd = 0 ⇒ 不建衰减节点（配方退化）");
    CHECK(!nn::same_update_plan(adamw, adamw0), "wd 有无属计划身份：换它必须重录");
}

// ══════════════════════════════════════════════════════════════════════════
// [5] 独立标量参考（测试侧 double 自算）
// ══════════════════════════════════════════════════════════════════════════
struct Ref
{
    Vec p;
    Vec m, v;
};

void ref_step(Ref& s, const Vec& g, double lr, double b1, double b2, double eps, double wd,
              std::uint64_t t, bool momentum, bool adam, bool decay_first)
{
    if (momentum)
    {
        for (std::size_t i = 0; i < s.p.size(); ++i)
        {
            s.m[i] = b1 * s.m[i] + (1.0 - b1) * g[i];
            s.p[i] -= lr * s.m[i];
        }
        return;
    }
    if (adam)
    {
        if (decay_first && wd != 0)
            for (auto& p : s.p)
                p *= (1.0 - lr * wd);
        const double bc1 = 1.0 - std::pow(b1, static_cast<double>(t));
        const double bc2 = 1.0 - std::pow(b2, static_cast<double>(t));
        for (std::size_t i = 0; i < s.p.size(); ++i)
        {
            s.m[i] = b1 * s.m[i] + (1.0 - b1) * g[i];
            s.v[i] = b2 * s.v[i] + (1.0 - b2) * g[i] * g[i];
            const double mh = s.m[i] / bc1;
            const double vh = s.v[i] / bc2;
            s.p[i] -= lr * mh / (std::sqrt(vh) + eps);
        }
        return;
    }
    for (std::size_t i = 0; i < s.p.size(); ++i)
        s.p[i] -= lr * g[i];
}

void test_independent_reference()
{
    std::cout << "[5] 独立 double 参考：SGD / Momentum / Adam / AdamW\n";
    const std::size_t rows = 2, cols = 3;
    Vec p0 = {0.4, -0.25, 0.1, -0.6, 0.35, -0.05};
    Vec g1 = {0.2, -0.1, 0.0, 0.05, -0.3, 0.15};
    Vec g2 = {-0.05, 0.2, 0.1, 0.0, 0.25, -0.1};
    const double lr1 = 0.01, lr2 = 0.004;   // 第二步换 lr（动态调度）
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0.1;

    auto run = [&](const char* name, bool momentum, bool adam, bool decay_first, bool use_wd)
    {
        auto owner = make_engine();
        nn::ComputeEngine& e = *owner;
        auto param = upload(e, rows, cols, p0);
        auto grad = upload(e, rows, cols, g1);
        std::vector<nn::TensorRef> pref{param}, gref{grad};
        const nn::Scalar wd_arg = use_wd ? static_cast<nn::Scalar>(wd) : nn::Scalar{0};
        auto opt = nn::create_optimizer(name, e, pref, gref, static_cast<nn::Scalar>(lr1), wd_arg,
                                        nn::PrecisionProfile{}, 0.9f, 0.999f);
        EX_ASSERT_ALWAYS(opt, "create_optimizer");

        Ref ref{p0, Vec(p0.size(), 0.0), Vec(p0.size(), 0.0)};
        EX_ASSERT_ALWAYS((*opt)->step(), "step 1");
        ref_step(ref, g1, lr1, b1, b2, eps, use_wd ? wd : 0.0, 1, momentum, adam, decay_first);

        auto g2t = upload(e, rows, cols, g2);
        EX_ASSERT_ALWAYS(e.copy_into(grad, g2t), "copy g2");
        (*opt)->set_lr(static_cast<nn::Scalar>(lr2));
        EX_ASSERT_ALWAYS((*opt)->step(), "step 2");
        ref_step(ref, g2, lr2, b1, b2, eps, use_wd ? wd : 0.0, 2, momentum, adam, decay_first);

        const Vec got = download(e, param);
        double worst = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
            worst = std::max(worst, std::fabs(got[i] - ref.p[i]));
        // 判据：f32 运算两步（≈6 次舍入/元素，量级 0.6）⇒ 5e-7 绝对差。
        // 任一顺序/符号/系数错误都在 1e-3 以上（见下条顺序敏感性），故判据有判别力。
        CHECK(worst < 5e-7, (std::string(name) + "：两步参数 vs 独立 double 参考").c_str());
    };

    run("sgd", false, false, false, false);
    run("sgd_momentum", true, false, false, false);
    run("adam", false, true, false, false);
    run("adamw", false, true, true, true);
    // 顺序敏感性：把衰减放到更新之后必须产生不同结果（证明"先衰减"不是形式主义）
    {
        Vec after{p0};
        Ref wrong{p0, Vec(p0.size(), 0.0), Vec(p0.size(), 0.0)};
        Ref right{p0, Vec(p0.size(), 0.0), Vec(p0.size(), 0.0)};
        ref_step(right, g1, lr1, b1, b2, eps, wd, 1, false, true, true);
        // 错误顺序：先做自适应更新，再衰减（仅用于证明判据有判别力）
        ref_step(wrong, g1, lr1, b1, b2, eps, 0.0, 1, false, true, true);
        for (auto& p : wrong.p)
            p *= (1.0 - lr1 * wd);
        double diff = 0.0;
        for (std::size_t i = 0; i < p0.size(); ++i)
            diff = std::max(diff, std::fabs(right.p[i] - wrong.p[i]));
        CHECK(diff > 1e-6, "AdamW 的衰减顺序影响数值（先衰减 ≠ 后衰减）");
    }
    // 零梯度 + 零矩 ⇒ 只有衰减（AdamW）
    {
        auto owner = make_engine();
        nn::ComputeEngine& e = *owner;
        auto param = upload(e, rows, cols, p0);
        auto grad = upload(e, rows, cols, Vec(p0.size(), 0.0));
        std::vector<nn::TensorRef> pref{param}, gref{grad};
        auto opt = nn::create_optimizer("adamw", e, pref, gref, static_cast<nn::Scalar>(lr1),
                                        static_cast<nn::Scalar>(wd), nn::PrecisionProfile{});
        EX_ASSERT_ALWAYS(opt, "create_optimizer");
        EX_ASSERT_ALWAYS((*opt)->step(), "step");
        const Vec got = download(e, param);
        double worst = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
            worst = std::max(worst, std::fabs(got[i] - p0[i] * (1.0 - lr1 * wd)));
        // f32 存储的 p 与 f32 舍入过的衰减因子：绝对差在 1e-8 量级；判据取 1e-6，
        // 仍能识别"衰减漏了(差 4e-4)/做了两次(差 4e-4)"这两种真错误。
        CHECK(worst < 1e-6, "零梯度 + 零矩 ⇒ 参数只被衰减（不产生自适应更新）");
    }
}

} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--gpu") g_gpu = true;
        else return 2;
    }
    std::cout << "update_recipe_test（B02：更新配方声明 / 帧内系数 / 断点载入）"
              << (g_gpu ? " [gpu]" : " [cpu]") << "\n";
    test_declaration_matches_implementation();
    test_precision_is_not_latched();
    test_load_state_two_phase();
    test_coefficients();
    test_independent_reference();
    if (g_fail == 0)
    {
        std::cout << "[结果] 全部通过\n";
        return 0;
    }
    std::cout << "[结果] " << g_fail << " 项失败\n";
    return 1;
}
