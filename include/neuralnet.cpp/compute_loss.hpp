#pragma once

// ── compute_loss.hpp — 引擎化损失函数（兼容面）─────────────────────────────
//
// 架构铁律：
//   1. Loss 的 forward/backward 只写一次，通过 ComputeEngine 参数自动适配
//      CPU/GPU 设备。
//   2. 算法只在 Loss（通过组合 engine 原语表达），绝不在 Engine/Shader 中。
//   3. **损失数学只有一份**：声明、唯一数学节点、唯一符号边界都在
//      `loss_definition.hpp`。本文件只留兼容面（`Loss::forward` 返回宿主标量、
//      `*_sum` 返回分子原符号、`backward()` 返回种子），不得在此再写第二份
//      归一化或符号翻转。
//
// 参考（数学定义见 `loss_definition.hpp`）：
//   MSELoss          : 分子 = Σ(pred−target)²，单位 = 元素数，种子 = 2·diff/units
//   CrossEntropyLoss : 分子 = Σ 目标·log_softmax，单位 = 列数（稠密）/ 有效数（稀疏），
//                      种子 = (softmax − 目标)/units
// ─────────────────────────────────────────────────────────────────────────

#include "compute_engine.hpp"
#include "compute_layer_base.hpp"  // clone_tensor
#include "compute_tensor.hpp"
#include "expr_dsl.hpp"
#include "expr_fold.hpp"           // make_fold_logsumexp（online-softmax 单趟 fold）
#include "loss_definition.hpp"     // 损失的规范定义（声明 + 唯一节点 + 唯一符号边界）

namespace nn
{


// ══════════════════════════════════════════════════════════════════════════
// Loss — 引擎化损失函数基类
// ══════════════════════════════════════════════════════════════════════════
class Loss
{
protected:
    // 多精度（§9.1 / D9）：loss 前向 + backward 输出**同一精度**（默认 F32）。
    // 用 stable 字段而非 compute：f16 范围溢出（65504）风险集中在
    // softmax / log / 大词表归约，故 loss 链默认留在参考精度。
    PrecisionProfile p_;

public:
    virtual ~Loss() = default;

    // ── D7/D9：精度配置注入（工厂/CLI 在构造后调用）────────────────────
    void set_precision_profile(const PrecisionProfile& p) { p_ = p; }
    [[nodiscard]] const PrecisionProfile& precision_profile() const noexcept { return p_; }

    // forward 计算损失标量，并缓存 backward 所需中间结果
    [[nodiscard]] virtual exstl::Result<Scalar> forward(ComputeEngine& engine, const Tensor& pred,
                                                 const Tensor& target) = 0;

    // backward 返回对 pred 的梯度
    [[nodiscard]] virtual exstl::Result<Tensor> backward() = 0;
};

// ══════════════════════════════════════════════════════════════════════════
// MSELoss — 均方误差损失（分母 = 元素数 = rows·cols，不是批数）
//
// 数学只在 `loss_definition.hpp` 的规范节点里（`dense_squared_error`）：
//   分子 = Σ (pred − target)²，种子 = 2·(pred − target)/units，
//   正损失 = +分子/units。本类只做兼容面（`forward` 返回宿主标量）。
// ══════════════════════════════════════════════════════════════════════════
class MSELoss final : public Loss
{
private:
    Tensor grad_input_;
    LossObjective objective_;

public:
    MSELoss() = default;

    // 最近一次前向的规范量（分子 + 逻辑单位 + 符号）——与 CrossEntropyLoss 同形。
    [[nodiscard]] const LossObjective& objective() const noexcept { return objective_; }

    // 兼容面：返回正损失 `Σdiff²/N`（N = 元素数）。
    [[nodiscard]] exstl::Result<Scalar> forward(ComputeEngine& engine, const Tensor& pred,
                                         const Tensor& target) override
    {
        EX_TRY(objective, forward_sum(engine, pred, target));
        return objective->mean_value(engine);
    }

    // 设备侧分子（不下载）：与稀疏/稠密 CE 同一张「分子 + 单位」票。
    [[nodiscard]] exstl::Result<LossObjective> forward_sum(ComputeEngine& engine,
                                                           const Tensor& pred, const Tensor& target)
    {
        const auto def =
            loss::detail::squared_error_definition(pred.rows(), pred.cols(), p_.stable);
        EX_TRY_CHECK(def.validate(pred));
        const LossTargets targets{
            TargetFormat::DenseTargets, pred.rows() * pred.cols(), target, {}, {}};
        EX_TRY(result, loss::detail::evaluate(engine, def, pred, targets, &grad_input_));
        objective_ = std::move(*result);
        return objective_;
    }

    [[nodiscard]] exstl::Result<Tensor> backward() override { return grad_input_; }
};
// ══════════════════════════════════════════════════════════════════════════
// CrossEntropyLoss — 带 softmax 的交叉熵损失
//
// 数学只在 `loss_definition.hpp` 的规范节点里（一份定义 ↦ 一个种子规则）：
//   稠密 DenseTargets（B01-E2）：分母 = 列数；权重就写在目标矩阵里（软标签合法，
//     **不重归一化**）
//   稀疏 SparseLabels（B01-E1）：分母 = 有效目标数；越界标签与被掩码位置不贡献
// 本类只保留兼容契约：
//   `forward_dense_sum` / `forward_sparse_sum` 返回值是**分子原符号**
//   （Σ 目标对数概率 ≤ 0：未取负、未除分母）；正损失一律经 `objective().mean_*`
//   换算；`backward()` 给出的种子已按声明除过分母。
// ══════════════════════════════════════════════════════════════════════════
class CrossEntropyLoss final : public Loss
{
private:
    Tensor grad_input_;
    LossObjective objective_;

    [[nodiscard]] LossDefinition definition_(TargetFormat format, std::size_t classes,
                                             std::size_t columns) const
    { return loss::detail::cross_entropy_definition(format, classes, columns, p_.stable); }

public:
    // 稀疏目标槽（捕获期用）：与运行期绑定同一实现。
    using SparseBatch = LossTargets;

    CrossEntropyLoss() = default;

    // 最近一次前向的规范量（分子 + 逻辑单位 + 符号）。生命期与 `backward()` 相同。
    [[nodiscard]] const LossObjective& objective() const noexcept { return objective_; }

    // 兼容面：稠密 CE 的正损失（分母 = 列数）。
    [[nodiscard]] exstl::Result<Scalar> forward(ComputeEngine& engine, const Tensor& logits,
                                                const Tensor& target) override
    {
        EX_TRY(sum, forward_dense_sum(engine, logits, target));
        return objective_.mean_value(engine);
    }

    // 稠密：设备侧分子 Σ T·log_softmax（不下载、不取负）。
    [[nodiscard]] exstl::Result<Tensor>
    forward_dense_sum(ComputeEngine& engine, const Tensor& logits, const Tensor& target)
    {
        const auto def = definition_(TargetFormat::DenseTargets, logits.rows(), logits.cols());
        EX_TRY_CHECK(def.validate(logits));
        if (target.rows() != logits.rows() || target.cols() != logits.cols())
            EX_FAIL("cross_entropy loss: shape mismatch");
        const LossTargets targets{TargetFormat::DenseTargets, logits.cols(), target, {}, {}};
        EX_TRY(result, loss::detail::evaluate(engine, def, logits, targets, &grad_input_));
        objective_ = std::move(*result);
        return objective_.sum();
    }

    // 稀疏：设备侧分子 + 有效数（大词表不物化 one-hot）。
    [[nodiscard]] exstl::Result<Tensor>
    forward_sparse_sum(ComputeEngine& engine, const Tensor& logits,
                       std::span<const std::size_t> labels, std::span<const Scalar> loss_mask,
                       std::size_t vocab_size, std::size_t& num_valid_out,
                       Tensor* grad_reuse = nullptr)
    {
        const auto def = definition_(TargetFormat::SparseLabels, logits.rows(), logits.cols());
        EX_TRY_CHECK(def.validate(logits));
        EX_TRY(targets, loss::detail::bind_sparse_targets(engine, labels, loss_mask, vocab_size,
                                                          logits.rows(), logits.cols()));
        EX_TRY(result,
               loss::detail::evaluate(engine, def, logits, *targets, &grad_input_, grad_reuse));
        objective_ = std::move(*result);
        num_valid_out = objective_.units();
        return objective_.sum();
    }

    // 同步版稀疏 CE（测试/评估等非热路径）：内部下载标量。
    [[nodiscard]] exstl::Result<Scalar> forward_sparse(ComputeEngine& engine, const Tensor& logits,
                                                       std::span<const std::size_t> labels,
                                                       std::span<const Scalar> loss_mask = {},
                                                       std::size_t vocab_size = 0)
    {
        std::size_t num_valid = 0;
        EX_TRY(sum, forward_sparse_sum(engine, logits, labels, loss_mask, vocab_size, num_valid));
        return objective_.mean_value(engine);
    }

    [[nodiscard]] exstl::Result<Tensor> backward() override { return grad_input_; }

    // 兼容面（捕获期需要）：稀疏目标的打包 + 有效数，与运行期绑定同一实现。
    [[nodiscard]] static exstl::Result<SparseBatch>
    prepare_sparse_(ComputeEngine& engine, std::span<const std::size_t> labels,
                    std::span<const Scalar> loss_mask, std::size_t vocab_size)
    {
        if (!vocab_size) EX_FAIL("sparse CE: invalid label or mask layout");
        return loss::detail::bind_sparse_targets(engine, labels, loss_mask, vocab_size, vocab_size,
                                                 labels.size());
    }
};

} // namespace nn
