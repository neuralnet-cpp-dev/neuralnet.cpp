// ── loss_definition_test.cpp — B01：声明的损失产生同一份数值结果和种子 ────────
//
// 待证命题（42 号 §6 B01 / §11.2 V02·V06·V08·V10）：
//   1. 一份声明（kind × 目标格式 × 分母规则 × 符号朝向）决定全系统的单位与符号；
//      稠密/稀疏两种 CE 承载在「一热 + 全有效」时数学等价，掩码下按**声明**不同。
//   2. 分子（兼容符号）与反向种子出自同一数学节点；正损失只在 LossObjective 换算。
//   3. MSE 是可声明的第二种损失（单位 = 元素数），与 CE 共用票据，不是另一种布局。
//   4. 多目标 λ₁L₁+λ₂L₂ 各自分母独立：逐头梯度、共同输入导数、共享参数总导数线性叠加。
// 独立参考 = 纯 double 手写前向/解析梯度（不链接被测实现）；判据先于测量固定：
//   相对 2e-5（多目标 3e-5），绝对下限 1e-6；
//   极端 logits（|z| ≈ 1e4）：z − lse 的 f32 分辨率 ≈ ulp(1e4) = 9.8e-4，故本节
//   判据 = **绝对 5e-3**（双精度参考无法与 f32 消去误差对齐，属表示极限而非缺陷）；
//   MSE 的有限差分用 h = 1e-2：目标对参数**精确二次**，中心差分无截断项，h 越大
//   只减少 f32 量化噪声；判据仍是绝对差 < 2e-5。
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <string_view>
#include <tuple>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

import nn.expr;
import nn.engine;
import nn.loss;

namespace
{
int g_fail = 0;

// ── 确定性随机（不用 STL 分布，避免实现差异）────────────────────────────
struct Rng
{
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uniform(double lo, double hi)
    { return lo + (hi - lo) * (static_cast<double>(next() >> 11) / 9007199254740992.0); }
};

// ── 独立参考：double 稠密矩阵（行主序）───────────────────────────────────
struct DMat
{
    std::size_t r = 0, c = 0;
    std::vector<double> v;
    DMat() = default;
    DMat(std::size_t rows, std::size_t cols, double fill = 0.0)
        : r(rows), c(cols), v(rows * cols, fill)
    {
    }
    double& operator()(std::size_t i, std::size_t j) { return v[i * c + j]; }
    double operator()(std::size_t i, std::size_t j) const { return v[i * c + j]; }
};

DMat mul(const DMat& a, const DMat& b)
{
    EX_ASSERT_ALWAYS(a.c == b.r, "reference matmul shape");
    DMat o(a.r, b.c, 0.0);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t k = 0; k < a.c; ++k)
        {
            const double x = a(i, k);
            if (x == 0.0) continue;
            for (std::size_t j = 0; j < b.c; ++j)
                o(i, j) += x * b(k, j);
        }
    return o;
}

// aᵀ·b → (a.c × b.c)
DMat mul_tn(const DMat& a, const DMat& b)
{
    EX_ASSERT_ALWAYS(a.r == b.r, "reference tn shape");
    DMat o(a.c, b.c, 0.0);
    for (std::size_t k = 0; k < a.r; ++k)
        for (std::size_t i = 0; i < a.c; ++i)
        {
            const double x = a(k, i);
            if (x == 0.0) continue;
            for (std::size_t j = 0; j < b.c; ++j)
                o(i, j) += x * b(k, j);
        }
    return o;
}

// a·bᵀ → (a.r × b.r)
DMat mul_nt(const DMat& a, const DMat& b)
{
    EX_ASSERT_ALWAYS(a.c == b.c, "reference nt shape");
    DMat o(a.r, b.r, 0.0);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < b.r; ++j)
        {
            double s = 0.0;
            for (std::size_t k = 0; k < a.c; ++k)
                s += a(i, k) * b(j, k);
            o(i, j) = s;
        }
    return o;
}

DMat scaled(const DMat& a, double f)
{
    DMat o = a;
    for (auto& x : o.v)
        x *= f;
    return o;
}

DMat added(const DMat& a, const DMat& b)
{
    EX_ASSERT_ALWAYS(a.r == b.r && a.c == b.c, "reference add shape");
    DMat o = a;
    for (std::size_t i = 0; i < o.v.size(); ++i)
        o.v[i] += b.v[i];
    return o;
}

// ── 参考：交叉熵（分子 = Σ 目标对数概率 ≤ 0；种子 = ∂正损失均值/∂z）────────
struct CeRef
{
    DMat seed;               // (classes, cols)
    std::vector<double> per_col;   // 每列对分子的贡献（被屏蔽列为 0）
    double sum = 0.0;        // 分子（兼容符号）
    std::size_t units = 0;
    double mean = 0.0;       // 正损失 = -sum/units（units==0 → 0）
};

CeRef ce_sparse_ref(const DMat& z, const std::vector<std::size_t>& labels,
                    const std::vector<float>& mask, std::size_t vocab)
{
    CeRef o;
    o.seed = DMat(z.r, z.c, 0.0);
    o.per_col.assign(z.c, 0.0);
    std::vector<double> keep(z.c, 0.0);
    for (std::size_t t = 0; t < z.c; ++t)
    {
        const bool valid = labels[t] < vocab && (mask.empty() || mask[t] >= 0.5f);
        keep[t] = valid ? 1.0 : 0.0;
        if (valid) ++o.units;
    }
    for (std::size_t t = 0; t < z.c; ++t)
    {
        double m = z(0, t);
        for (std::size_t r = 1; r < z.r; ++r)
            m = std::max(m, z(r, t));
        double total = 0.0;
        for (std::size_t r = 0; r < z.r; ++r)
            total += std::exp(z(r, t) - m);
        const double lse = m + std::log(total);
        if (keep[t] != 0.0)
        {
            o.per_col[t] = z(labels[t], t) - lse;
            o.sum += o.per_col[t];
        }
        for (std::size_t r = 0; r < z.r; ++r)
            o.seed(r, t) = (std::exp(z(r, t) - lse) - (r == labels[t] ? 1.0 : 0.0)) * keep[t];
    }
    if (o.units)
    {
        const double inv = 1.0 / static_cast<double>(o.units);
        for (auto& x : o.seed.v)
            x *= inv;
        o.mean = -o.sum * inv;
    }
    else
    {
        for (auto& x : o.seed.v)
            x = 0.0;
    }
    return o;
}

CeRef ce_dense_ref(const DMat& z, const DMat& t)
{
    CeRef o;
    o.units = z.c;   // 稠密分母恒为列数（软标签不重归一化）
    o.seed = DMat(z.r, z.c, 0.0);
    o.per_col.assign(z.c, 0.0);
    for (std::size_t c = 0; c < z.c; ++c)
    {
        double m = z(0, c);
        for (std::size_t r = 1; r < z.r; ++r)
            m = std::max(m, z(r, c));
        double total = 0.0;
        for (std::size_t r = 0; r < z.r; ++r)
            total += std::exp(z(r, c) - m);
        const double lse = m + std::log(total);
        // 逐列目标质量 ΣT：软标签列和 ≠ 1 时梯度是 p·ΣT − T（不是 p − T）。
        double mass = 0.0;
        for (std::size_t r = 0; r < z.r; ++r)
        {
            o.per_col[c] += t(r, c) * (z(r, c) - lse);
            mass += t(r, c);
        }
        for (std::size_t r = 0; r < z.r; ++r)
            o.seed(r, c) = std::exp(z(r, c) - lse);
        for (std::size_t r = 0; r < z.r; ++r)
            o.seed(r, c) = (o.seed(r, c) * mass - t(r, c)) / double(o.units);
        o.sum += o.per_col[c];
    }
    o.mean = -o.sum / static_cast<double>(o.units);
    return o;
}

// ── 参考：平方差（单位 = 元素数）──────────────────────────────────────────
struct MseRef
{
    DMat seed;
    double sum = 0.0;
    std::size_t units = 0;
    double mean = 0.0;
};

MseRef mse_ref(const DMat& p, const DMat& t)
{
    MseRef o;
    o.units = p.r * p.c;
    o.seed = DMat(p.r, p.c, 0.0);
    for (std::size_t i = 0; i < p.r; ++i)
        for (std::size_t j = 0; j < p.c; ++j)
        {
            const double d = p(i, j) - t(i, j);
            o.sum += d * d;
            o.seed(i, j) = 2.0 * d / static_cast<double>(o.units);
        }
    o.mean = o.sum / static_cast<double>(o.units);
    return o;
}

// ── 张量/宿主桥（测试侧唯一 I/O 路径）────────────────────────────────────
nn::Tensor upload_mat(nn::ComputeEngine& e, const DMat& m)
{
    std::vector<float> f(m.v.size());
    for (std::size_t i = 0; i < m.v.size(); ++i)
        f[i] = static_cast<float>(m.v[i]);
    return EX_UNWRAP(nn::upload_span(e, m.r, m.c, nn::Precision::F32, std::span<const float>(f)));
}

DMat to_dmat(nn::ComputeEngine& e, const nn::Tensor& t)
{
    DMat o(t.rows(), t.cols());
    const auto m = download(e, t);
    for (std::size_t i = 0; i < o.v.size(); ++i)
        o.v[i] = static_cast<double>(m.span()[i]);
    return o;
}

bool close_dmat(const DMat& got, const DMat& want, double tol, const char* what)
{
    if (got.r != want.r || got.c != want.c)
    {
        std::printf("[FAIL] %s: shape %zux%zu vs %zux%zu\n", what, got.r, got.c, want.r, want.c);
        return false;
    }
    double max_abs = 0.0, max_rel = 0.0;
    for (std::size_t i = 0; i < got.v.size(); ++i)
    {
        if (!std::isfinite(got.v[i]))
        {
            std::printf("[FAIL] %s: non-finite at %zu\n", what, i);
            return false;
        }
        const double d = std::fabs(got.v[i] - want.v[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / (1e-30 + std::fabs(want.v[i])));
    }
    const bool ok = (max_abs <= tol) || (max_rel <= tol);
    std::printf("    %s max_abs=%.3e max_rel=%.3e %s\n", what, max_abs, max_rel,
                ok ? "OK" : "FAIL");
    return ok;
}

// 单标量近等（相对 tol，绝对下限 1）
bool close_scalar(double got, double want, double tol, const char* what)
{
    const double d = std::fabs(got - want);
    const bool ok = std::isfinite(got) && d <= tol * (1.0 + std::fabs(want));
    std::printf("    %s got=%.9g want=%.9g |d|=%.3e %s\n", what, got, want, d, ok ? "OK" : "FAIL");
    return ok;
}

// ── 夹具：固定形状/固定数据的 logits + 标签 + 掩码 ───────────────────────
struct Fixture
{
    std::size_t classes = 7, cols = 11;
    DMat logits;
    std::vector<std::size_t> labels;
    std::vector<float> mask;
    DMat one_hot;

    Fixture(std::uint64_t seed, bool masked)
    {
        Rng rng(seed);
        logits = DMat(classes, cols);
        for (auto& x : logits.v)
            x = rng.uniform(-3.0, 3.0);
        one_hot = DMat(classes, cols, 0.0);
        for (std::size_t t = 0; t < cols; ++t)
        {
            labels.push_back(static_cast<std::size_t>(rng.next() % classes));
            one_hot(labels.back(), t) = 1.0;
            mask.push_back((masked && (t % 3) == 1) ? 0.f : 1.f);
        }
    }
};

nn::Scalar host_mean(nn::ComputeEngine& e, const nn::LossObjective& obj)
{ return EX_UNWRAP(obj.mean_value(e)); }

nn::Tensor seed_of(nn::CrossEntropyLoss& loss)
{ return EX_UNWRAP(loss.backward()); }

// ══════════════════════════════════════════════════════════════════════════
// [1] 一热稠密 ↔ 稀疏：同一批数据、同一组权重
// ══════════════════════════════════════════════════════════════════════════
void test_dense_sparse_equivalence(nn::ComputeEngine& e)
{
    std::cout << "[1] 一热稠密 ↔ 稀疏（全有效）\n";
    Fixture f(0x9e3779b97f4a7c15ull, /*masked=*/false);
    auto logits = upload_mat(e, f.logits);
    auto dense = upload_mat(e, f.one_hot);
    const auto ref = ce_sparse_ref(f.logits, f.labels, f.mask, f.classes);

    nn::CrossEntropyLoss dense_loss;
    std::ignore = EX_UNWRAP(dense_loss.forward_dense_sum(e, logits, dense));
    const auto dense_seed = seed_of(dense_loss);
    const auto dense_obj = dense_loss.objective();

    nn::CrossEntropyLoss sparse_loss;
    std::size_t sparse_units = 0;
    std::ignore = EX_UNWRAP(
        sparse_loss.forward_sparse_sum(e, logits, f.labels, f.mask, f.classes, sparse_units));
    const auto sparse_seed = seed_of(sparse_loss);
    const auto sparse_obj = sparse_loss.objective();

    CHECK(dense_obj.sign() == nn::NumeratorSign::NegativeIsLoss, "CE 分子符号 = NegativeIsLoss");
    CHECK(dense_obj.units() == f.cols, "稠密分母 = 列数");
    CHECK(sparse_obj.units() == sparse_units && sparse_units == f.cols,
          "稀疏分母 = 有效目标数（全有效时 = 列数）");
    CHECK(close_dmat(to_dmat(e, dense_obj.sum()), to_dmat(e, sparse_obj.sum()), 1e-5,
                     "稠密/稀疏分子一致"),
          "稠密与稀疏的分子在容差内一致");
    CHECK(close_dmat(to_dmat(e, dense_seed), ref.seed, 2e-5, "稠密种子 vs 参考"),
          "稠密种子 = (softmax − T)/units");
    CHECK(close_dmat(to_dmat(e, sparse_seed), ref.seed, 2e-5, "稀疏种子 vs 参考"),
          "稀疏种子 = (softmax − onehot)/units");
    const double dense_mean = host_mean(e, dense_obj);
    const double sparse_mean = host_mean(e, sparse_obj);
    CHECK(close_scalar(dense_mean, ref.mean, 2e-5, "稠密正损失"), "稠密正损失 = −分子/列数");
    CHECK(close_scalar(sparse_mean, ref.mean, 2e-5, "稀疏正损失"), "稀疏正损失 = −分子/有效数");
    CHECK(std::fabs(dense_mean - sparse_mean) <= 2e-5 * (1.0 + std::fabs(dense_mean)),
          "一热 + 全有效时两种承载给出同一正损失");
}

// ══════════════════════════════════════════════════════════════════════════
// [2] 软标签 + 声明分母（稠密不重归一化；掩码只改变稀疏声明的分母）
// ══════════════════════════════════════════════════════════════════════════
void test_soft_labels_and_mask(nn::ComputeEngine& e)
{
    std::cout << "[2] 软标签（列和 ≠ 1）与部分掩码\n";
    Fixture f(0x123456789abcdef1ull, /*masked=*/true);
    DMat soft(f.classes, f.cols, 0.0);
    for (std::size_t t = 0; t < f.cols; ++t)
    {
        const double mass = (t % 2) ? 1.3 : 0.7;   // 列和刻意不为 1
        for (std::size_t r = 0; r < f.classes; ++r)
            soft(r, t) = mass * (0.5 / double(f.classes)) + (r == f.labels[t] ? 0.5 * mass : 0.0);
    }
    auto logits = upload_mat(e, f.logits);

    nn::CrossEntropyLoss dense_loss;
    std::ignore = EX_UNWRAP(dense_loss.forward_dense_sum(e, logits, upload_mat(e, soft)));
    const auto dense_seed = seed_of(dense_loss);
    const auto dense_obj = dense_loss.objective();
    const auto dense_ref = ce_dense_ref(f.logits, soft);
    CHECK(close_dmat(to_dmat(e, dense_seed), dense_ref.seed, 2e-5, "软标签种子 vs 参考"),
          "软标签种子 = (softmax·ΣT − T)/列数（不重归一化、不假设 ΣT=1）");
    CHECK(close_scalar(host_mean(e, dense_obj), dense_ref.mean, 2e-5, "软标签正损失"),
          "软标签正损失 = −Σ T·log_softmax/列数");

    // 独立判据（**不共用**上面的参考推导）：分子对 logits 的中心差分必须等于
    // −units·seed。列和取 0.7/1.3，任何漏乘 ΣT 的写法在这里差 ~30%。
    {
        // h 的取值由 f32 噪声预算决定：分子的 f32 舍入 ~2e-7，中心差分把它放大成
        // 2e-7/(2h)。h=1e-3 时噪声 ~1e-4（实测 1.1e-4）已经不判据；h=1e-2 时噪声
        // ~1e-5、截断项 ~h²/6·|∂³| ≲ 2e-5 ⇒ 判据 5e-5。而被测缺陷（漏乘 ΣT）在
        // 这些坐标上是 3e-3 ~ 1e-2 量级，判别力有 100 倍余量。
        constexpr double h = 1e-2;
        auto fd_seed = [&](std::size_t row, std::size_t col)
        {
            auto numer = [&](double delta)
            {
                DMat z = f.logits;
                z(row, col) += delta;
                nn::CrossEntropyLoss probe;
                std::ignore =
                    EX_UNWRAP(probe.forward_dense_sum(e, upload_mat(e, z), upload_mat(e, soft)));
                return static_cast<double>(to_dmat(e, probe.objective().sum())(0, 0));
            };
            return -(numer(h) - numer(-h)) / (2 * h) / static_cast<double>(f.cols);
        };
        const DMat got = to_dmat(e, dense_seed);
        double worst = 0.0;
        for (std::size_t col : {std::size_t{0}, std::size_t{1}})
            for (std::size_t row : {std::size_t{0}, f.labels[col], f.classes - 1})
                worst = std::max(worst, std::fabs(fd_seed(row, col) - got(row, col)));
        CHECK(worst < 5e-5, "软标签种子对分子中心差分（独立于参考实现）");
    }

    nn::CrossEntropyLoss sparse_loss;
    std::size_t units = 0;
    std::ignore = std::ignore =
        EX_UNWRAP(sparse_loss.forward_sparse_sum(e, logits, f.labels, f.mask, f.classes, units));
    const auto sparse_seed = seed_of(sparse_loss);
    const auto sparse_obj = sparse_loss.objective();
    const auto sparse_ref = ce_sparse_ref(f.logits, f.labels, f.mask, f.classes);
    CHECK(units == sparse_ref.units && units < f.cols, "掩码后分母 = 有效目标数");
    CHECK(close_dmat(to_dmat(e, sparse_seed), sparse_ref.seed, 2e-5, "掩码种子 vs 参考"),
          "被掩码列的种子恒为 0");
    CHECK(close_scalar(host_mean(e, sparse_obj), sparse_ref.mean, 2e-5, "掩码正损失"),
          "掩码正损失 = −Σ_valid/有效数");
    CHECK(std::fabs(host_mean(e, dense_obj) - host_mean(e, sparse_obj)) > 1e-3,
          "掩码只改变稀疏声明的分母（两种声明的正损失不同）");
    const auto masked_seed = to_dmat(e, sparse_seed);
    bool zero_on_masked = true;
    for (std::size_t r = 0; r < f.classes; ++r)
        for (std::size_t t = 0; t < f.cols; ++t)
            if (f.mask[t] < 0.5f && std::fabs(masked_seed(r, t)) != 0.0) zero_on_masked = false;
    CHECK(zero_on_masked, "被掩码列的种子逐位为 0");
}

// ══════════════════════════════════════════════════════════════════════════
// [3] 越界标签：不贡献、不越界 gather、不改写成有效类别
// ══════════════════════════════════════════════════════════════════════════
void test_out_of_range_labels(nn::ComputeEngine& e)
{
    std::cout << "[3] 越界标签（= classes 与巨大 id）\n";
    Fixture f(0xfeedfacecafebeefull, /*masked=*/false);
    auto logits = upload_mat(e, f.logits);
    const auto ref = ce_sparse_ref(f.logits, f.labels, f.mask, f.classes);

    nn::CrossEntropyLoss baseline;
    std::size_t base_units = 0;
    std::ignore =
        EX_UNWRAP(baseline.forward_sparse_sum(e, logits, f.labels, f.mask, f.classes, base_units));
    const auto base_sum = to_dmat(e, baseline.objective().sum());
    const double base_mean = host_mean(e, baseline.objective());
    CHECK(base_units == f.cols, "基线有效数 = 列数");

    auto labels = f.labels;
    labels[4] = f.classes;                 // 越界 1
    labels[7] = std::size_t{1} << 30;      // 远越界（f32 仍可精确表示）
    nn::CrossEntropyLoss loss;
    std::size_t units = 0;
    std::ignore = EX_UNWRAP(loss.forward_sparse_sum(e, logits, labels, f.mask, f.classes, units));
    const auto seed = to_dmat(e, seed_of(loss));
    CHECK(units + 2 == base_units, "越界标签不计有效单位");
    bool zero_cols = true;
    for (std::size_t r = 0; r < f.classes; ++r)
        if (seed(r, 4) != 0.0 || seed(r, 7) != 0.0) zero_cols = false;
    CHECK(zero_cols, "越界标签所在列的种子逐位为 0（不越界 gather、不改写成有效类别）");
    // per_col 是每列对分子的**带符号**贡献（≤ 0），被屏蔽后分子应正好少掉它们之和
    const double dropped = -(ref.per_col[4] + ref.per_col[7]);
    const double got_delta = to_dmat(e, loss.objective().sum())(0, 0) - base_sum(0, 0);
    CHECK(close_scalar(got_delta, dropped, 2e-5, "越界列对分子的贡献"),
          "越界列的贡献从分子中精确扣除");
    CHECK(std::isfinite(host_mean(e, loss.objective())), "越界标签不产生非有限值");
    // 分母随之变小（同一批数据、同一掩码，只多了两个无效标签）
    const double want_mean =
        -(ref.sum - (ref.per_col[4] + ref.per_col[7])) / static_cast<double>(base_units - 2);
    CHECK(close_scalar(host_mean(e, loss.objective()), want_mean, 2e-5, "越界后的正损失"),
          "正损失按新的有效数归一（不是按列数）");
    (void)base_mean;
}

// ══════════════════════════════════════════════════════════════════════════
// [4] 错误输入：目标错长 / 类别数不符 / vocab 越界 / MSE 形状
// ══════════════════════════════════════════════════════════════════════════
void test_rejections(nn::ComputeEngine& e)
{
    std::cout << "[4] 错误输入的分类\n";
    Fixture f(0xabcdef0123456789ull, false);
    auto logits = upload_mat(e, f.logits);
    auto one_hot = upload_mat(e, f.one_hot);
    nn::CrossEntropyLoss loss;
    std::size_t units = 0;

    // 先取一份成功的票，随后所有失败都不得改写它
    std::ignore = EX_UNWRAP(loss.forward_dense_sum(e, logits, one_hot));
    const double before = host_mean(e, loss.objective());

    auto short_labels = f.labels;
    short_labels.pop_back();
    CHECK(!loss.forward_sparse_sum(e, logits, short_labels, f.mask, f.classes, units).has_value(),
          "目标错长被拒绝");
    auto short_mask = f.mask;
    short_mask.pop_back();
    CHECK(!loss.forward_sparse_sum(e, logits, f.labels, short_mask, f.classes, units).has_value(),
          "掩码错长被拒绝");
    CHECK(!loss.forward_sparse_sum(e, logits, f.labels, f.mask, f.classes + 1, units).has_value(),
          "vocab 超过类别轴被拒绝");

    DMat wrong_rows(f.classes + 1, f.cols, 0.0);
    auto bad_rows = upload_mat(e, wrong_rows);
    CHECK(!loss.forward_dense_sum(e, logits, bad_rows).has_value(), "稠密目标行数不符被拒绝");
    DMat wrong_cols(f.classes, f.cols - 1, 0.0);
    auto bad_cols = upload_mat(e, wrong_cols);
    CHECK(!loss.forward_dense_sum(e, logits, bad_cols).has_value(), "稠密目标列数不符被拒绝");

    nn::MSELoss mse;
    auto mse_result = mse.forward_sum(e, logits, bad_cols);
    CHECK(!mse_result.has_value(), "MSE 形状不符被拒绝（不做广播）");
    CHECK(close_scalar(host_mean(e, loss.objective()), before, 1e-6, "错误后票据不变"),
          "失败的求值不改写上一次的规范量");
}

// ══════════════════════════════════════════════════════════════════════════
// [5] 零有效单位：分子 0、种子 0、正损失 0（无 0/0）
// ══════════════════════════════════════════════════════════════════════════
void test_zero_units(nn::ComputeEngine& e)
{
    std::cout << "[5] 零有效单位（全掩码）\n";
    Fixture f(0x5555aaaa3333ccccull, /*masked=*/true);
    auto logits = upload_mat(e, f.logits);
    std::vector<float> none(f.cols, 0.f);
    nn::CrossEntropyLoss loss;
    std::size_t units = 12345;
    std::ignore = EX_UNWRAP(loss.forward_sparse_sum(e, logits, f.labels, none, f.classes, units));
    const auto seed = to_dmat(e, seed_of(loss));
    const auto obj = loss.objective();
    CHECK(units == 0 && obj.units() == 0, "全掩码 ⇒ 单位 0");
    bool all_zero = true;
    for (double x : seed.v)
        if (x != 0.0) all_zero = false;
    CHECK(all_zero, "全掩码 ⇒ 种子逐位为 0");
    CHECK(obj.sum().valid(), "全掩码仍然给出（零）分子，供会话累加");
    CHECK(close_scalar(host_mean(e, obj), 0.0, 1e-12, "零单位正损失"),
          "零单位 ⇒ 正损失 0（不出现 0/0）");
    CHECK(std::isfinite(static_cast<double>(obj.mean_from_host(nn::Scalar{0}))),
          "mean_from_host 不除零");
}

// ══════════════════════════════════════════════════════════════════════════
// [6] 极端但有限的 logits：稳定形式不溢出
// ══════════════════════════════════════════════════════════════════════════
void test_extreme_logits(nn::ComputeEngine& e)
{
    std::cout << "[6] 极端有限 logits（±1e4）\n";
    Fixture f(0x0f0f0f0f0f0f0f0full, /*masked=*/false);
    DMat extreme = f.logits;
    for (std::size_t t = 0; t < extreme.c; ++t)
        for (std::size_t r = 0; r < extreme.r; ++r)
            extreme(r, t) = (t % 2) ? 1e4 : ((r == f.labels[t]) ? 1e4 : -1e4);
    auto logits = upload_mat(e, extreme);

    nn::CrossEntropyLoss sparse_loss;
    std::size_t units = 0;
    std::ignore = std::ignore =
        EX_UNWRAP(sparse_loss.forward_sparse_sum(e, logits, f.labels, f.mask, f.classes, units));
    const auto sparse_seed = seed_of(sparse_loss);
    const auto sparse_ref = ce_sparse_ref(extreme, f.labels, f.mask, f.classes);
    CHECK(close_scalar(host_mean(e, sparse_loss.objective()), sparse_ref.mean, 5e-3,
                       "极端 logits 正损失"),
          "稀疏稳定形式在 ±1e4 下给出有限正损失");
    CHECK(close_dmat(to_dmat(e, sparse_seed), sparse_ref.seed, 2e-5, "极端 logits 种子"),
          "极端 logits 下的种子有限且正确");

    nn::CrossEntropyLoss dense_loss;
    std::ignore = EX_UNWRAP(dense_loss.forward_dense_sum(e, logits, upload_mat(e, f.one_hot)));
    const auto dense_seed = seed_of(dense_loss);
    const auto dense_ref = ce_dense_ref(extreme, f.one_hot);
    CHECK(close_scalar(host_mean(e, dense_loss.objective()), dense_ref.mean, 5e-3,
                       "稠密极端 logits 正损失"),
          "稠密稳定形式（shifted − log(col_sum)）不产生 0·(−inf)");
    CHECK(close_dmat(to_dmat(e, dense_seed), dense_ref.seed, 2e-5, "稠密极端 logits 种子"),
          "稠密极端 logits 的种子有限");
}

// ══════════════════════════════════════════════════════════════════════════
// [7] 第二种损失（MSE）：单位 = 元素数，与 CE 同一票据
// ══════════════════════════════════════════════════════════════════════════
void test_squared_error(nn::ComputeEngine& e)
{
    std::cout << "[7] MSE（元素为单位）\n";
    constexpr std::size_t rows = 3, cols = 4;
    Rng rng(0x1111222233334444ull);
    DMat p(rows, cols), t(rows, cols);
    for (auto& x : p.v)
        x = rng.uniform(-1.5, 1.5);
    for (auto& x : t.v)
        x = rng.uniform(-1.0, 1.0);
    auto pred = upload_mat(e, p);
    auto target = upload_mat(e, t);

    nn::MSELoss mse;
    std::ignore = EX_UNWRAP(mse.forward_sum(e, pred, target));
    const auto obj = mse.objective();
    const auto ref = mse_ref(p, t);
    const auto mse_seed = EX_UNWRAP(mse.backward());
    const auto seed = to_dmat(e, mse_seed);
    CHECK(obj.sign() == nn::NumeratorSign::PositiveIsLoss, "MSE 分子符号 = PositiveIsLoss");
    CHECK(obj.units() == rows * cols, "MSE 分母 = 元素数");
    CHECK(obj.units() != cols && obj.units() != std::max(rows, cols), "MSE 分母 ≠ 批数/列数");
    CHECK(close_dmat(seed, ref.seed, 2e-5, "MSE 种子 vs 参考"), "MSE 种子 = 2(pred − T)/元素数");
    CHECK(close_scalar(host_mean(e, obj), ref.mean, 2e-5, "MSE 正损失"),
          "MSE 正损失 = +Σdiff²/元素数（同一换算的不同符号朝向）");
    const double compat = static_cast<double>(EX_UNWRAP(mse.forward(e, pred, target)));
    CHECK(close_scalar(compat, ref.mean, 2e-5, "MSE forward 兼容面"),
          "MSELoss::forward 与票据换算同一个数");
}

// ══════════════════════════════════════════════════════════════════════════
// [8] Tape：与损失接口同一份数值/单位；MSE 的 tape 入口对中心差分
// ══════════════════════════════════════════════════════════════════════════
void test_tape_parity(nn::ComputeEngine& e)
{
    std::cout << "[8] Tape 委托同一节点\n";
    Fixture f(0xdeadbeefcafe1234ull, /*masked=*/true);
    auto logits = upload_mat(e, f.logits);

    nn::CrossEntropyLoss loss;
    std::size_t units = 0;
    auto direct_sum =
        EX_UNWRAP(loss.forward_sparse_sum(e, logits, f.labels, f.mask, f.classes, units));
    (void)direct_sum;
    const double direct_mean = host_mean(e, loss.objective());

    // 恒等权重：h = I·logits 与 logits 逐位相同 ⇒ Tape 的正损失必须与直调一致
    DMat eye(f.classes, f.classes, 0.0);
    for (std::size_t i = 0; i < f.classes; ++i)
        eye(i, i) = 1.0;
    nn::TensorTape tape(e);
    auto xv = EX_UNWRAP(tape.input(logits));
    auto wv = EX_UNWRAP(tape.input(upload_mat(e, eye)));
    auto hv = EX_UNWRAP(tape.matmul(wv, xv));
    const auto objective = EX_UNWRAP(tape.sparse_cross_entropy(hv, f.labels, f.mask, {wv, xv}));
    CHECK(objective.units == units, "Tape 与损失接口的有效数相同");
    CHECK(close_scalar(to_dmat(e, objective.mean)(0, 0), direct_mean, 2e-5, "Tape 正损失"),
          "Tape 的正损失与损失接口同一份数值");
    const auto ref = ce_sparse_ref(f.logits, f.labels, f.mask, f.classes);
    CHECK(close_dmat(to_dmat(e, objective.gradients[0]), mul_nt(ref.seed, f.logits), 2e-5,
                     "Tape dW vs 参考"),
          "Tape 的 dW = 种子·xᵀ（共享参数只反传一次）");

    // MSE tape：与 CE 同一张票据、同一符号边界；dW 对中心差分
    constexpr std::size_t rows = 3, cols = 4, hidden = 5;
    DMat wm(rows, hidden), xm(hidden, cols), tm(rows, cols);
    Rng rng(0x9999aaaabbbbccccull);
    for (auto& v : wm.v)
        v = rng.uniform(-0.8, 0.8);
    for (auto& v : xm.v)
        v = rng.uniform(-1.2, 1.2);
    for (auto& v : tm.v)
        v = rng.uniform(-0.9, 0.9);
    const auto mse_ref_val = mse_ref(mul(wm, xm), tm);

    auto run_mse = [&](const DMat& wmat) -> std::pair<double, DMat>
    {
        nn::TensorTape t2(e);
        auto w2 = EX_UNWRAP(t2.input(upload_mat(e, wmat)));
        auto x2 = EX_UNWRAP(t2.input(upload_mat(e, xm)));
        auto y2 = EX_UNWRAP(t2.matmul(w2, x2));
        auto target = upload_mat(e, tm);
        auto obj2 = EX_UNWRAP(t2.squared_error(y2, target, {w2, x2}));
        return {to_dmat(e, obj2.mean)(0, 0), to_dmat(e, obj2.gradients[0])};
    };
    const auto mse_run = run_mse(wm);
    CHECK(close_scalar(mse_run.first, mse_ref_val.mean, 2e-5, "MSE tape 正损失"),
          "MSE tape 与解析参考同一个正损失");
    CHECK(close_dmat(mse_run.second, mul_nt(mse_ref_val.seed, xm), 2e-5, "MSE tape dW vs 参考"),
          "MSE tape 的 dW = 种子·xᵀ");
    double worst_diff = 0.0;
    std::size_t worst = 0;
    constexpr double h = 1e-2;   // 二次目标 ⇒ 无截断项，放大 h 只降 f32 量化噪声
    for (std::size_t i = 0; i < wm.v.size(); ++i)
    {
        DMat up = wm, down = wm;
        up.v[i] += h;
        down.v[i] -= h;
        const double fd = (run_mse(up).first - run_mse(down).first) / (2 * h);
        const double diff = std::fabs(fd - mse_run.second.v[i]);
        if (diff > worst_diff)
        {
            worst_diff = diff;
            worst = i;
        }
    }
    std::printf("    MSE tape dW 最大绝对差 = %.3e (i=%zu)\n", worst_diff, worst);
    CHECK(worst_diff < 2e-5, "MSE tape 的 dW 对中心差分");
}

// ══════════════════════════════════════════════════════════════════════════
// [9] 多目标 λ₁L₁ + λ₂L₂：各自分母独立，梯度线性叠加
// ══════════════════════════════════════════════════════════════════════════
void test_multi_objective(nn::ComputeEngine& e)
{
    std::cout << "[9] 多目标（λ₁L₁ + λ₂L₂，分母独立）\n";
    constexpr std::size_t d = 3, pos = 5;
    constexpr std::size_t cA = 4, cB = 5;
    const double lambda1 = 1.5, lambda2 = 0.25;
    Rng rng(0x777788889999aaaauLL);
    DMat x(d, pos), w1(d, d), w2a(cA, d), w2b(cB, d);
    for (auto& v : x.v)
        v = rng.uniform(-1.0, 1.0);
    for (auto& v : w1.v)
        v = rng.uniform(-0.6, 0.6);
    for (auto& v : w2a.v)
        v = rng.uniform(-0.7, 0.7);
    for (auto& v : w2b.v)
        v = rng.uniform(-0.7, 0.7);

    std::vector<std::size_t> labelsA{0, 3, 1, 2, 3};
    std::vector<std::size_t> labelsB{4, 0, 2, 1, 3};
    std::vector<float> maskA(pos, 0.f), maskB(pos, 0.f);
    maskA[0] = maskA[2] = maskA[4] = 1.f;   // 头 A：三个有效位置
    maskB[3] = 1.f;                         // 头 B：一个有效位置

    const DMat h = mul(w1, x);
    const DMat za = mul(w2a, h);
    const DMat zb = mul(w2b, h);
    const auto refA = ce_sparse_ref(za, labelsA, maskA, cA);
    const auto refB = ce_sparse_ref(zb, labelsB, maskB, cB);
    const double ref_total = lambda1 * refA.mean + lambda2 * refB.mean;
    const DMat dh =
        added(mul_tn(w2a, scaled(refA.seed, lambda1)), mul_tn(w2b, scaled(refB.seed, lambda2)));
    const DMat ref_dw2a = mul_nt(scaled(refA.seed, lambda1), h);
    const DMat ref_dw2b = mul_nt(scaled(refB.seed, lambda2), h);
    const DMat ref_dw1 = mul_nt(dh, x);

    nn::TensorTape tape(e);
    auto xv = EX_UNWRAP(tape.input(upload_mat(e, x)));
    auto w1v = EX_UNWRAP(tape.input(upload_mat(e, w1)));
    auto w2av = EX_UNWRAP(tape.input(upload_mat(e, w2a)));
    auto w2bv = EX_UNWRAP(tape.input(upload_mat(e, w2b)));
    auto hv = EX_UNWRAP(tape.matmul(w1v, xv));
    auto zav = EX_UNWRAP(tape.matmul(w2av, hv));
    auto zbv = EX_UNWRAP(tape.matmul(w2bv, hv));
    const auto objA = EX_UNWRAP(tape.sparse_cross_entropy(zav, labelsA, maskA, {hv, w2av}));
    const auto objB = EX_UNWRAP(tape.sparse_cross_entropy(zbv, labelsB, maskB, {hv, w2bv}));
    CHECK(objA.units == 3 && objB.units == 1, "两头各自的有效数 = 3 / 1");

    const double total =
        lambda1 * to_dmat(e, objA.mean)(0, 0) + lambda2 * to_dmat(e, objB.mean)(0, 0);
    CHECK(close_scalar(total, ref_total, 3e-5, "组合目标"), "λ₁L₁ + λ₂L₂ 各项分母独立");

    auto weighted = [&](const nn::Tensor& t, double f) -> nn::Tensor
    {
        auto c = EX_UNWRAP(e.clone(t));
        EX_UNWRAP(e.scale_inplace(c, static_cast<nn::Scalar>(f)));
        return c;
    };
    auto dhv = weighted(objA.gradients[0], lambda1);
    EX_UNWRAP(e.accumulate(dhv, weighted(objB.gradients[0], lambda2)));
    CHECK(close_dmat(to_dmat(e, dhv), dh, 3e-5, "共同输入导数"), "共同输入 h 的导数 = Σ λᵢ·∂Lᵢ/∂h");
    CHECK(
        close_dmat(to_dmat(e, weighted(objA.gradients[1], lambda1)), ref_dw2a, 3e-5, "头 A 的 dW2"),
        "逐头梯度只受本头 λ 加权");
    CHECK(
        close_dmat(to_dmat(e, weighted(objB.gradients[1], lambda2)), ref_dw2b, 3e-5, "头 B 的 dW2"),
        "第二头只有 1 个有效位置也按自己的分母归一");
    const auto dw1andx = EX_UNWRAP(tape.vjp(hv, dhv, {w1v, xv}));
    CHECK(close_dmat(to_dmat(e, dw1andx[0]), ref_dw1, 3e-5, "共享参数总导数"),
          "共享参数 W1 的总导数 = (Σ λᵢ·∂Lᵢ/∂h)·xᵀ");

    nn::TensorTape zero_tape(e);
    auto xz = EX_UNWRAP(zero_tape.input(upload_mat(e, x)));
    auto wz = EX_UNWRAP(zero_tape.input(upload_mat(e, w1)));
    auto hz = EX_UNWRAP(zero_tape.matmul(wz, xz));
    auto wbz = EX_UNWRAP(zero_tape.input(upload_mat(e, w2b)));
    auto zz = EX_UNWRAP(zero_tape.matmul(wbz, hz));
    std::vector<float> no_valid(pos, 0.f);
    const auto empty_obj = EX_UNWRAP(zero_tape.sparse_cross_entropy(zz, labelsB, no_valid, {hz}));
    CHECK(empty_obj.units == 0 && std::fabs(to_dmat(e, empty_obj.mean)(0, 0)) < 1e-12,
          "无有效位置的项贡献 0（不改变其他项）");
}

// ══════════════════════════════════════════════════════════════════════════
// [10] 票据的累积与回读：单位相加、均值不依赖回读槽
// ══════════════════════════════════════════════════════════════════════════
void test_accumulate_and_readback(nn::ComputeEngine& e)
{
    std::cout << "[10] 票据累积与回读独立性\n";
    Fixture a(0x1a2b3c4d5e6f7081ull, /*masked=*/false);
    Fixture b(0x1122334455667788ull, /*masked=*/true);
    auto la = upload_mat(e, a.logits);
    auto lb = upload_mat(e, b.logits);
    std::vector<float> mask_b(b.cols, 0.f);
    mask_b[0] = mask_b[1] = mask_b[4] = 1.f;   // 第二个微批：3 个有效位置

    nn::CrossEntropyLoss loss_a;
    std::size_t ua = 0;
    auto sum_a = EX_UNWRAP(loss_a.forward_sparse_sum(e, la, a.labels, a.mask, a.classes, ua));
    (void)sum_a;
    const auto obj_a = loss_a.objective();
    nn::CrossEntropyLoss loss_b;
    std::size_t ub = 0;
    auto sum_b = EX_UNWRAP(loss_b.forward_sparse_sum(e, lb, b.labels, mask_b, b.classes, ub));
    (void)sum_b;
    const auto obj_b = loss_b.objective();
    CHECK(ua == a.cols && ub == 3, "两个微批的有效数 = 列数 / 3");

    auto acc = obj_a;
    EX_UNWRAP(acc.accumulate(e, obj_b));
    CHECK(acc.units() == ua + ub, "累积后单位相加");
    const auto ref_a = ce_sparse_ref(a.logits, a.labels, a.mask, a.classes);
    const auto ref_b = ce_sparse_ref(b.logits, b.labels, mask_b, b.classes);
    const double want = -(ref_a.sum + ref_b.sum) / static_cast<double>(ua + ub);
    CHECK(close_scalar(host_mean(e, acc), want, 2e-5, "累积正损失"),
          "累积票据正损失 = −(Σ分子)/(Σ单位)（不是微批均值的均值）");

    auto f32 = EX_UNWRAP(e.cast(acc.sum(), nn::Precision::F32));
    EX_UNWRAP(e.submit_scalar_readback(0, f32));
    const double direct = host_mean(e, acc);   // 槽还没轮询
    CHECK(close_scalar(direct, want, 2e-5, "未回读时的均值"), "回读槽未取回时均值由票据给出");
    nn::Scalar polled = nn::Scalar{0};
    bool ready = false;
    for (int i = 0; i < 100000 && !ready; ++i)
        ready = EX_UNWRAP(e.poll_scalar_readback(0, polled));
    CHECK(ready, "回读最终就绪");
    CHECK(close_scalar(static_cast<double>(acc.mean_from_host(polled)), want, 2e-5, "回读后均值"),
          "回读值与票据换算一致（同一符号边界）");
}
} // namespace

int main(int argc, char** argv)
{
    std::cout << std::unitbuf;
    // --gpu：Vulkan 不可用（未编译/初始化失败）→ 77，按 ctest SKIP 约定记 Skipped。
    bool gpu = false;
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--gpu") gpu = true;
    std::shared_ptr<nn::ComputeEngine> engine;
    if (gpu)
    {
#ifdef NN_GPU_ENGINE
        engine = nn::create_gpu_engine("");
#endif
        if (!engine)
        {
            std::printf("SKIP: Vulkan unavailable\n");
            return 77;
        }
    }
    else engine = nn::create_cpu_engine();
    EX_ASSERT_ALWAYS(engine != nullptr, "loss_definition_test: no engine");
    std::printf("device %s\n", engine->describe().text().c_str());
    std::cout << "[run] 1 dense/sparse equivalence\n";
    test_dense_sparse_equivalence(*engine);
    std::cout << "[run] 2 soft labels and masks\n";
    test_soft_labels_and_mask(*engine);
    std::cout << "[run] 3 out-of-range labels\n";
    test_out_of_range_labels(*engine);
    std::cout << "[run] 4 rejections\n";
    test_rejections(*engine);
    std::cout << "[run] 5 zero units\n";
    test_zero_units(*engine);
    std::cout << "[run] 6 extreme logits\n";
    test_extreme_logits(*engine);
    std::cout << "[run] 7 squared error\n";
    test_squared_error(*engine);
    std::cout << "[run] 8 tape parity\n";
    test_tape_parity(*engine);
    std::cout << "[run] 9 multi objective\n";
    test_multi_objective(*engine);
    std::cout << "[run] 10 accumulate and readback\n";
    test_accumulate_and_readback(*engine);
    if (g_fail)
    {
        std::printf("[FAIL] %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] loss_definition_test\n");
    return 0;
}
