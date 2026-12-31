// SPDX-License-Identifier: MIT
#pragma once

// ── loss_definition.hpp — 损失的规范定义：声明 + 唯一数学节点 + 唯一符号边界 ──
//
// 三层，缺一不可（B01）：：
//   1. 声明（LossDefinition）—— 损失是哪种、吃哪个命名输出、目标什么格式、分母按
//      什么规则数、稳定计算精度、哪些输出必须保真。全部是**数学身份**，不含内核名、
//      设备、融合或执行计划。
//   2. 唯一数学节点（loss::detail::evaluate）—— 给定声明与已绑定目标，一次求出
//      「规范量（分子 + 逻辑单位）+ 反向种子」。常规（真实引擎）与捕获
//      （ModelRecorder，也是 ComputeEngine）都只走这里；CE 的稠密/稀疏两种布局是
//      同一原语的两种合法实现（规则 B01-E1/E2），不是两种损失。
//   3. 唯一符号边界（LossObjective::mean_from_host / mean_value / mean_tensor）——
//      「分子 → 正损失」的换算只在这里；`units == 0` 先判、绝不除零。图内的分子、
//      单位、回读票据与日志均值都不再各自维护一份换算。
//
// 兼容契约（不得改）：`CrossEntropyLoss::forward_dense_sum` / `forward_sparse_sum`
// 返回**分子原符号**（CE = Σ 目标对数和 ≤ 0），`MSELoss::forward` 返回 Σdiff²/N。
// 符号朝向由声明的 `NumeratorSign` 承载（CE = NegativeIsLoss，MSE = PositiveIsLoss）。
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "compute_engine.hpp"
#include "compute_tensor.hpp"
#include "expr_dsl.hpp"
#include "expr_fold.hpp"

namespace nn
{
// 分子的符号朝向：CE 的分子是目标对数概率和（≤ 0），MSE 的分子是平方差和（≥ 0）。
enum class NumeratorSign : std::uint8_t
{
    NegativeIsLoss,
    PositiveIsLoss,
};

// 分母从哪来。**每份声明只能选一个**，不允许调用方各自再算一遍。
enum class DenominatorRule : std::uint8_t
{
    ValidTargets, // 有效目标数（越界标签与被掩码位置不计）
    Columns,      // 位置（列）数
    Elements,     // 元素数 = rows·columns
};

// 目标布局。唯一允许的合法特化依据（R01）：布局不同 ⇒ 内核不同，语义仍由声明唯一确定。
enum class TargetFormat : std::uint8_t
{
    SparseLabels,  // (1,columns) 整数标签按 f32 打包 + (1,columns) 掩码
    DenseTargets,  // (classes,columns) 权重矩阵（软标签直接写在权重里）
};

enum class LossKind : std::uint8_t
{
    CrossEntropy,
    SquaredError,
};

// ── 规范量：分子 + 逻辑单位 + 符号朝向 ────────────────────────────────────
// 分子保留各自历史的符号（兼容契约），正损失只在下面三个换算里出现。
class LossObjective
{
public:
    LossObjective() = default;
    LossObjective(Tensor sum, std::size_t units, NumeratorSign sign)
        : sum_(std::move(sum)), units_(units), sign_(sign)
    {
    }

    [[nodiscard]] bool valid() const noexcept { return sum_.valid(); }
    [[nodiscard]] const Tensor& sum() const noexcept { return sum_; }
    [[nodiscard]] std::size_t units() const noexcept { return units_; }
    [[nodiscard]] NumeratorSign sign() const noexcept { return sign_; }

    // 正损失。分母为 0 时**先返回 0**（全掩码微批：零单位、零损失，绝不 0/0）。
    [[nodiscard]] Scalar mean_from_host(Scalar numerator) const noexcept
    {
        if (units_ == 0) return Scalar{0};
        const Scalar value = numerator / static_cast<Scalar>(units_);
        return sign_ == NumeratorSign::PositiveIsLoss ? value : -value;
    }

    // 回读/日志路径：下载分子后走上面同一换算。
    [[nodiscard]] exstl::Result<Scalar> mean_value(ComputeEngine& engine) const
    {
        if (!sum_.valid()) EX_FAIL("loss objective: missing numerator");
        EX_TRY(values, nn::download_vector(engine, sum_));
        if (values->empty()) EX_FAIL("loss objective: empty numerator");
        return mean_from_host(values->front());
    }

    // 设备侧正损失（(1,1)，Tape 的 `Objective.mean` 与多目标组合用）。
    [[nodiscard]] exstl::Result<Tensor> mean_tensor(ComputeEngine& engine) const
    {
        if (!sum_.valid()) EX_FAIL("loss objective: missing numerator");
        const Scalar unit = units_ ? Scalar{1} / static_cast<Scalar>(units_) : Scalar{0};
        const Scalar factor = sign_ == NumeratorSign::PositiveIsLoss ? unit : -unit;
        return dsl::compute(engine, dsl::leaf(sum_) * dsl::rparam(factor), sum_.rows(), sum_.cols(),
                            Precision::F32);
    }

    // 微批累积：分子相加、单位相加。符号朝向必须一致（不同损失的分子不能直接相加）。
    [[nodiscard]] exstl::Result<void> accumulate(ComputeEngine& engine, const LossObjective& other)
    {
        if (!other.valid()) return {};
        if (!valid())
        {
            sum_ = other.sum_;
            units_ = other.units_;
            sign_ = other.sign_;
            return {};
        }
        if (sign_ != other.sign_)
            EX_FAIL("loss objective: cannot accumulate numerators with different signs");
        EX_TRY_CHECK(engine.accumulate(sum_, other.sum_));
        units_ += other.units_;
        return {};
    }

private:
    Tensor sum_;
    std::size_t units_ = 0;
    NumeratorSign sign_ = NumeratorSign::NegativeIsLoss;
};

// ── 声明 ────────────────────────────────────────────────────────────────
struct LossDefinition
{
    LossKind kind = LossKind::CrossEntropy;
    NumeratorSign sign = NumeratorSign::NegativeIsLoss;
    DenominatorRule denominator = DenominatorRule::ValidTargets;
    TargetFormat format = TargetFormat::SparseLabels;
    std::size_t classes = 0;              // 类别轴 = output.rows()（CE 的收缩轴）
    std::size_t columns = 0;              // 位置轴 = output.cols()
    Precision stable = Precision::F32;    // softmax / 归约的稳定计算精度
    std::string_view output = "logits";   // 命名输出（多输出模型在此选槽，见 B01-D1）
    bool preserve_output = true;          // 输出还有别的消费者 ⇒ 禁止原地覆写

    // 种子公式里的常数系数：CE 的种子 = (p − onehot)·mask/units（系数 1），
    // MSE 的种子 = 2·(pred − T)/units（系数 2）。捕获期只绑 `系数/units` 一个标量槽。
    [[nodiscard]] Scalar seed_coefficient() const noexcept
    { return kind == LossKind::SquaredError ? Scalar{2} : Scalar{1}; }

    [[nodiscard]] Scalar seed_scale(std::size_t units) const noexcept
    { return units ? seed_coefficient() / static_cast<Scalar>(units) : Scalar{0}; }

    // 合法组合（B01-E1/E2/E3）：CE 可稀疏可稠密（分母随布局固定），MSE 只有稠密逐元素。
    [[nodiscard]] bool legal() const noexcept
    {
        if (classes == 0 || columns == 0) return false;
        if (kind == LossKind::CrossEntropy)
            return sign == NumeratorSign::NegativeIsLoss &&
                   ((format == TargetFormat::SparseLabels &&
                     denominator == DenominatorRule::ValidTargets) ||
                    (format == TargetFormat::DenseTargets &&
                     denominator == DenominatorRule::Columns));
        return sign == NumeratorSign::PositiveIsLoss && format == TargetFormat::DenseTargets &&
               denominator == DenominatorRule::Elements;
    }

    [[nodiscard]] exstl::Result<void> validate(const Tensor& output) const
    {
        if (!legal()) EX_FAIL("loss definition: illegal kind/format/denominator combination");
        if (!output.valid()) EX_FAIL("loss definition: missing output");
        if (output.rows() != classes || output.cols() != columns)
            EX_FAIL("loss definition: declared shape does not match the output");
        return {};
    }
};

// ── 已绑定目标（打包/掩码筛选/上传都在绑定里完成，节点不再碰宿主数据）────────
struct LossTargets
{
    TargetFormat format = TargetFormat::SparseLabels;
    std::size_t units = 0;   // ValidTargets：有效目标数；Columns/Elements：形状派生值
    Tensor dense;            // DenseTargets：(classes,columns) F32
    Tensor labels;           // SparseLabels：(1,columns) f32 打包的标签
    Tensor mask;             // SparseLabels：(1,columns) 0/1
};

// 数学声明（不含形状）：`kind × sign × denominator × format` 的配对只在这里拼，
// 调用方不再各自记「CE 的分母是列数、MSE 的元素数」。
// 形状（classes/columns）是**输出的属性**，不是数学选择：录制入口一律用输出形状
// 补齐（`UpdateProgram::capture`），因此这里留 0 是合法中间态。
// 位置在 `nn::` 而非 detail：捕获入口**必须**收一份声明，调用方需要构造它。
[[nodiscard]] inline LossDefinition cross_entropy_math(TargetFormat format,
                                                       Precision stable = Precision::F32)
{
    LossDefinition def;
    def.kind = LossKind::CrossEntropy;
    def.sign = NumeratorSign::NegativeIsLoss;
    def.format = format;
    def.denominator = format == TargetFormat::SparseLabels ? DenominatorRule::ValidTargets
                                                           : DenominatorRule::Columns;
    def.stable = stable;
    return def;
}

[[nodiscard]] inline LossDefinition squared_error_math(Precision stable = Precision::F32)
{
    LossDefinition def;
    def.kind = LossKind::SquaredError;
    def.sign = NumeratorSign::PositiveIsLoss;
    def.format = TargetFormat::DenseTargets;
    def.denominator = DenominatorRule::Elements;
    def.stable = stable;
    return def;
}

// 形状齐全的声明 = 数学声明 + 输出形状。已知形状的调用方（层/测试）用这两个。
[[nodiscard]] inline LossDefinition cross_entropy_definition(TargetFormat format,
                                                             std::size_t classes,
                                                             std::size_t columns,
                                                             Precision stable = Precision::F32)
{
    LossDefinition def = cross_entropy_math(format, stable);
    def.classes = classes;
    def.columns = columns;
    return def;
}

[[nodiscard]] inline LossDefinition squared_error_definition(std::size_t rows, std::size_t columns,
                                                             Precision stable = Precision::F32)
{
    LossDefinition def = squared_error_math(stable);
    def.classes = rows;
    def.columns = columns;
    return def;
}

namespace loss::detail
{
// 浮点承载索引的精确上限：超过 2^24 的 id 不可被 f32 精确表示，打包前必须拒绝。
inline constexpr std::size_t kMaxExactLabel = std::size_t{1} << 24;

// 稀疏目标的唯一绑定。越界标签 = **不贡献**（行号修正为 0 + 掩码 0）：
// 既不越界 gather，也绝不把越界标签改成一个有效类别。
[[nodiscard]] inline exstl::Result<LossTargets>
bind_sparse_targets(ComputeEngine& engine, std::span<const std::size_t> labels,
                    std::span<const Scalar> mask, std::size_t vocab, std::size_t classes,
                    std::size_t columns)
{
    if (!vocab) vocab = classes;
    if (vocab > classes) EX_FAIL("sparse CE: vocabulary exceeds logits rows");
    if (labels.size() != columns) EX_FAIL("sparse CE: labels size mismatch");
    if (!mask.empty() && mask.size() != columns) EX_FAIL("sparse CE: mask size mismatch");
    if (!classes || !columns) EX_FAIL("sparse CE: empty input");
    if (vocab > kMaxExactLabel)
        EX_FAIL("sparse CE: vocab_size 超出上限 2^24（实际 " + std::to_string(vocab) +
                "）——标签按浮点打包，超出后不可精确表示");

    std::vector<Scalar> ids(columns);
    std::vector<Scalar> keep(columns);
    std::size_t units = 0;
    for (std::size_t i = 0; i < columns; ++i)
    {
        const bool masked = !mask.empty() && mask[i] < Scalar{0.5};
        const bool in_range = labels[i] < vocab;
        ids[i] = static_cast<Scalar>(in_range ? labels[i] : 0);
        keep[i] = (!masked && in_range) ? Scalar{1} : Scalar{0};
        if (keep[i] >= Scalar{0.5}) ++units;
    }
    EX_TRY(ids_t, nn::upload_span(engine, 1, columns, Precision::F32, std::span(ids)));
    EX_TRY(keep_t, nn::upload_span(engine, 1, columns, Precision::F32, std::span(keep)));
    return LossTargets{
        TargetFormat::SparseLabels, units, {}, std::move(*ids_t), std::move(*keep_t)};
}

// 运行期绑定：把批里的目标装进声明的格式，并算出逻辑单位数。**所有**目标相关的
// 形状/精度/设备校验都在这里（既有错误类别与文案保持不变）。
[[nodiscard]] inline exstl::Result<LossTargets>
bind_targets(ComputeEngine& engine, const LossDefinition& def, const Tensor& dense_target,
             std::span<const std::size_t> labels, std::span<const Scalar> mask)
{
    if (def.format == TargetFormat::SparseLabels)
    {
        if (dense_target.valid())
            EX_FAIL("loss targets: sparse target supplied with a dense matrix");
        return bind_sparse_targets(engine, labels, mask, def.classes, def.classes, def.columns);
    }
    if (!labels.empty() || !mask.empty())
        EX_FAIL("loss targets: dense target supplied with sparse labels");
    if (!dense_target.valid()) EX_FAIL("loss targets: missing dense target");
    if (dense_target.rows() != def.classes || dense_target.cols() != def.columns)
        EX_FAIL("loss targets: dense target shape mismatch");
    if (dense_target.precision() != Precision::F32 || dense_target.device() != engine.device())
        EX_FAIL("loss targets: dense target precision or device mismatch");
    return LossTargets{TargetFormat::DenseTargets,
                       def.denominator == DenominatorRule::Elements ? def.classes * def.columns
                                                                    : def.columns,
                       dense_target,
                       {},
                       {}};
}

// 损失区的输入槽顺序（唯一真源）：稀疏 = labels, mask；稠密 = 目标矩阵。
// 捕获期声明与运行期绑定必须同序，所以只在这里写一次。
[[nodiscard]] inline exstl::Result<std::vector<Tensor>> target_slots(const LossTargets& targets)
{
    if (targets.format == TargetFormat::SparseLabels)
    {
        if (!targets.labels.valid() || !targets.mask.valid())
            EX_FAIL("loss targets: unbound sparse slots");
        return std::vector<Tensor>{targets.labels, targets.mask};
    }
    if (!targets.dense.valid()) EX_FAIL("loss targets: unbound dense slot");
    return std::vector<Tensor>{targets.dense};
}

// 捕获期建目标槽（Recorder / 真实引擎同一入口；值在 bind 时才进来）。
// 槽布局只由声明的目标格式决定——这就是「表」本身，不含任何按损失名的编排。
[[nodiscard]] inline exstl::Result<LossTargets> declare_targets(ComputeEngine& engine,
                                                                const LossDefinition& def)
{
    if (!def.legal()) EX_FAIL("loss definition: illegal kind/format/denominator combination");
    LossTargets targets;
    targets.format = def.format;
    targets.units = def.denominator == DenominatorRule::Columns    ? def.columns
                    : def.denominator == DenominatorRule::Elements ? def.classes * def.columns
                                                                   : 0;
    if (def.format == TargetFormat::SparseLabels)
    {
        EX_TRY(labels, engine.try_create_tensor(1, def.columns, Precision::F32));
        EX_TRY(mask, engine.try_create_tensor(1, def.columns, Precision::F32));
        targets.labels = std::move(*labels);
        targets.mask = std::move(*mask);
        targets.units = 0;   // 有效数只能在 bind 时由目标内容确定
    }
    else
    {
        EX_TRY(dense, engine.try_create_tensor(def.classes, def.columns, Precision::F32));
        targets.dense = std::move(*dense);
    }
    return targets;
}

// ── 实现：单一数学定义，两种承载 ────────────────────────────────────────
// 每个实现的输入输出契约一致：读 output（+目标），写「分子 (1,1)」与「种子」。

// 稠密 CE（B01-E2）：稳定列 softmax → Σ T·log_softmax；
// 种子 = (softmax·ΣT − T)/units（ΣT = 逐列目标质量，可为 ≠ 1 的软标签）。
[[nodiscard]] inline exstl::Result<LossObjective>
dense_cross_entropy(ComputeEngine& engine, const LossDefinition& def, const Tensor& output,
                    const Tensor& target, Scalar seed_scale, Tensor* seed, Tensor* seed_reuse)
{
    const std::size_t classes = output.rows();
    const std::size_t batch = output.cols();
    const auto stable = def.stable;

    // col_max → col_sum = Σ exp(logits − col_max) → softmax / 稳定 log_softmax。
    auto col_max =
        dsl::compute_reduce(engine, dsl::col_reduce_max(dsl::leaf(output)), classes, batch, stable);
    EX_TRY_CHECK(col_max);
    auto col_sum = dsl::compute_reduce(
        engine, dsl::col_reduce_sum(dsl::exp(dsl::leaf(output) - dsl::col_broadcast(*col_max))),
        classes, batch, stable);
    EX_TRY_CHECK(col_sum);
    auto shifted = dsl::compute(engine, dsl::leaf(output) - dsl::col_broadcast(*col_max), classes,
                                batch, stable);
    EX_TRY_CHECK(shifted);
    auto softmax =
        dsl::compute(engine, dsl::exp(dsl::leaf(*shifted)) / dsl::col_broadcast(*col_sum), classes,
                     batch, stable);
    EX_TRY_CHECK(softmax);
    auto log_col_sum = dsl::compute(engine, dsl::log(dsl::leaf(*col_sum)), col_sum->rows(),
                                    col_sum->cols(), stable);
    EX_TRY_CHECK(log_col_sum);
    auto log_softmax = dsl::compute(engine, dsl::leaf(*shifted) - dsl::col_broadcast(*log_col_sum),
                                    classes, batch, stable);
    EX_TRY_CHECK(log_softmax);

    // 种子 = (softmax·ΣT − T)·(1/units)。
    // ΣT = 该列目标质量，**不假设为 1**：∂(Σ T·log_softmax)/∂z_i = T_i − p_i·ΣT，
    // 少了 ×ΣT 就是"梯度方向对、尺度差 ΣT 倍"，在软标签（ΣT≠1）上直接错。
    // 单热稠密（ΣT 恰好 1.0）时 softmax·1.0 逐位不变 ⇒ 旧数值锚不动。
    // 逐列一次行归约（`col_reduce_sum` → (1,cols)，与列 softmax 同轴）。
    auto target_mass =
        dsl::compute_reduce(engine, dsl::col_reduce_sum(dsl::leaf(target)), classes, batch, stable);
    EX_TRY_CHECK(target_mass);
    auto grad_expr = (dsl::leaf(*softmax) * dsl::col_broadcast(*target_mass) - dsl::leaf(target)) *
                     dsl::rparam(seed_scale);
    if (seed_reuse != nullptr && seed_reuse->valid() && seed_reuse->rows() == classes &&
        seed_reuse->cols() == batch && seed_reuse->precision() == output.precision())
    {
        auto w = dsl::compute_into(engine, grad_expr, *seed_reuse);
        EX_TRY_CHECK(w);
        *seed = *seed_reuse;
    }
    else
    {
        auto g = dsl::compute(engine, grad_expr, classes, batch, stable);
        EX_TRY_CHECK(g);
        *seed = std::move(*g);
    }

    // 分子 = Σ_r Σ_c T·log_softmax；末步恒 F32（跨 batch×seq 的求和可超 f16 上限）。
    auto col_s = dsl::compute_reduce(
        engine, dsl::col_reduce_sum(dsl::leaf(target) * dsl::leaf(*log_softmax)), classes, batch,
        stable);
    EX_TRY_CHECK(col_s);
    auto total = dsl::compute_reduce(engine, dsl::row_reduce_sum(dsl::leaf(*col_s)), col_s->rows(),
                                     col_s->cols(), Precision::F32);
    EX_TRY_CHECK(total);
    return LossObjective(std::move(*total), batch, def.sign);
}

// 稀疏 CE（B01-E1）：fold logsumexp 单趟 → Σ (logits[label] − lse)·mask；
// 种子 (exp(logits − lse) − onehot(label))·mask/units。派发序固定：lse → 分子 → 种子
// （`seed_reuse` 会原地覆写输出缓冲，前两者必须先读完）。
[[nodiscard]] inline exstl::Result<LossObjective>
sparse_cross_entropy(ComputeEngine& engine, const LossDefinition& def, const Tensor& output,
                     const LossTargets& targets, Scalar seed_scale, Tensor* seed,
                     Tensor* seed_reuse)
{
    if (!targets.labels.valid() || !targets.mask.valid()) EX_FAIL("sparse CE: unbound targets");
    const auto classes = output.rows(), total = output.cols();
    const auto stable = def.stable;

    // lse = logsumexp：m/l 双状态单趟 fold，输入经通用 Transpose 视图直读。
    const nn::ExprSpec lse_spec =
        nn::expr::make_fold_logsumexp(classes, nn::expr::trans(static_cast<std::uint32_t>(total)));
    EX_TRY_CHECK(nn::validate_expr_spec(lse_spec, 1));
    Tensor lse_rs;
    {
        auto lse =
            engine.eval_expr(lse_spec, std::span<const Tensor>{&output, 1}, total, 1, stable);
        EX_TRY_CHECK(lse);
        auto reshaped = engine.reshape(*lse, 1, total);
        EX_TRY_CHECK(reshaped);
        lse_rs = std::move(*reshaped);
    }
    // 分子：Σ_c (logits[label[c]][c] − lse[c])·mask[c]（单 kernel → (1,1)，恒 F32）。
    auto sum_t = dsl::compute_reduce(
        engine,
        dsl::row_reduce_sum((dsl::row_gather(output, targets.labels) - dsl::col_broadcast(lse_rs)) *
                            dsl::col_broadcast(targets.mask)),
        1, total, Precision::F32);
    EX_TRY_CHECK(sum_t);

    // 种子：exp(x − s) ≡ exp(x − m)/l（数学等价，结合序差异按容差口径）。
    auto grad_expr =
        (dsl::exp(dsl::leaf(output) - dsl::col_broadcast(lse_rs)) -
         dsl::select(dsl::row() == dsl::col_broadcast(targets.labels), Scalar{1}, Scalar{0})) *
        dsl::col_broadcast(targets.mask) * dsl::rparam(seed_scale);
    if (seed_reuse != nullptr && seed_reuse->valid() && seed_reuse->rows() == classes &&
        seed_reuse->cols() == total && seed_reuse->precision() == output.precision())
    {
        auto w = dsl::compute_into(engine, grad_expr, *seed_reuse);
        EX_TRY_CHECK(w);
        *seed = *seed_reuse;
    }
    else
    {
        auto g = dsl::compute(engine, grad_expr, classes, total, stable);
        EX_TRY_CHECK(g);
        *seed = std::move(*g);
    }
    return LossObjective(std::move(*sum_t), targets.units, def.sign);
}

// 稠密 MSE（B01-E3）：Σ (pred − T)²（元素为单位）；种子 2·(pred − T)/units。
[[nodiscard]] inline exstl::Result<LossObjective>
dense_squared_error(ComputeEngine& engine, const LossDefinition& def, const Tensor& output,
                    const Tensor& target, Scalar seed_scale, Tensor* seed, Tensor* seed_reuse)
{
    const auto rows = output.rows();
    const auto cols = output.cols();
    const auto stable = def.stable;
    auto diff = dsl::compute(engine, dsl::leaf(output) - dsl::leaf(target), rows, cols, stable);
    EX_TRY_CHECK(diff);
    // 平方和必须在下面「就地缩放 diff 成种子」之前取完（同缓冲）。
    auto col_sum = dsl::compute_reduce(
        engine, dsl::col_reduce_sum(dsl::leaf(*diff) * dsl::leaf(*diff)), rows, cols, stable);
    EX_TRY_CHECK(col_sum);
    auto total = dsl::compute_reduce(engine, dsl::row_reduce_sum(dsl::leaf(*col_sum)),
                                     col_sum->rows(), col_sum->cols(), Precision::F32);
    EX_TRY_CHECK(total);
    if (seed_reuse != nullptr && seed_reuse->valid() && seed_reuse->rows() == rows &&
        seed_reuse->cols() == cols && seed_reuse->precision() == output.precision())
    {
        auto copy = dsl::compute_into(engine, dsl::leaf(*diff), *seed_reuse);
        EX_TRY_CHECK(copy);
        auto w = dsl::compute_into(engine, dsl::leaf(*seed_reuse) * dsl::rparam(seed_scale),
                                   *seed_reuse);
        EX_TRY_CHECK(w);
        *seed = *seed_reuse;
    }
    else
    {
        auto w = dsl::compute_into(engine, dsl::leaf(*diff) * dsl::rparam(seed_scale), *diff);
        EX_TRY_CHECK(w);
        *seed = std::move(*diff);
    }
    return LossObjective(std::move(*total), rows * cols, def.sign);
}

// ── 唯一数学节点 ────────────────────────────────────────────────────────
// 常规与捕获都只调这里；`seed_scale` 是唯一运行期标量（捕获期 = 参数槽，
// 不把首批有效数封成常量）。
[[nodiscard]] inline exstl::Result<LossObjective>
evaluate(ComputeEngine& engine, const LossDefinition& def, const Tensor& output,
         const LossTargets& targets, Scalar seed_scale, Tensor* seed, Tensor* seed_reuse = nullptr)
{
    EX_TRY_CHECK(def.validate(output));
    if (def.kind == LossKind::CrossEntropy)
    {
        if (def.format == TargetFormat::SparseLabels)
            return sparse_cross_entropy(engine, def, output, targets, seed_scale, seed, seed_reuse);
        if (!targets.dense.valid() || targets.dense.rows() != def.classes ||
            targets.dense.cols() != def.columns || targets.dense.device() != output.device())
            EX_FAIL("dense CE: target shape mismatch");
        return dense_cross_entropy(engine, def, output, targets.dense, seed_scale, seed,
                                   seed_reuse);
    }
    if (!targets.dense.valid() || targets.dense.rows() != output.rows() ||
        targets.dense.cols() != output.cols() || targets.dense.device() != output.device())
        EX_FAIL("mse loss: shape mismatch");
    return dense_squared_error(engine, def, output, targets.dense, seed_scale, seed, seed_reuse);
}

// 宿主侧便捷入口：按目标单位算好种子系数（eager 路径与测试用）。
[[nodiscard]] inline exstl::Result<LossObjective>
evaluate(ComputeEngine& engine, const LossDefinition& def, const Tensor& output,
         const LossTargets& targets, Tensor* seed, Tensor* seed_reuse = nullptr)
{ return evaluate(engine, def, output, targets, def.seed_scale(targets.units), seed, seed_reuse); }
} // namespace loss::detail
} // namespace nn
