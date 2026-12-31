#pragma once

// ── compute_optimizer.hpp — 引擎化优化器 ───────────────────────────────────
//
// 架构铁律：
//   1. Optimizer 的 step/zero_grad 只写一次，通过 ComputeEngine 参数自动适配
//      CPU/GPU 设备。
//   2. 优化器算法只通过 engine 原语 + 表达式 DSL（dsl::compute_into /
//      scale_inplace / add_inplace 等）表达，不直接操作 Matrix。
//   3. 参数与梯度均为 Tensor*（指向 Layer 持有的参数/梯度张量）。
//
// 算法表达示例（原语组合）：
//   SGD:        p -= lr * g
//   Momentum:   v = β*v + (1-β)*g;  p -= lr*v
//   Adam:       m = β1*m + (1-β1)*g;  v = β2*v + (1-β2)*g²;
//               p -= lr * (m/bc1) / (sqrt(v/bc2) + eps)
//   AdamW:      同 Adam，但权重衰减解耦：p *= (1 - lr*wd) 独立于梯度更新
// ─────────────────────────────────────────────────────────────────────────

#include <cmath>
#include <cstdint>   // RV-04：OptimizerMeta::state_bufs
#include <limits>
#include <optional>
#include <span>      // RV-04：optimizer_table()
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compute_engine.hpp"
#include "compute_layer_base.hpp"  // Layer 基类 / clone_tensor 等工具
#include "compute_tensor.hpp"
#include "expr_dsl.hpp"
#include "int8_pack.hpp"   // AdamWInt8：int8 打包状态的布局/编解码（1 B/元素）
#include "update_recipe.hpp"   // 更新配方：槽/系数/规则声明（唯一真源）

namespace nn
{

// ══════════════════════════════════════════════════════════════════════════
// Optimizer — 引擎化优化器基类
//
// 职责：
//   - 持有 engine / params / grads / lr 四元组（所有子类共享）
//   - 提供 zero_grad() 默认实现
//   - 提供 validate_bindings_() / create_zero_buffers_() 公共辅助方法
//   - **单步协议只写一次**（step）：先做读/写集合与别名校验，再由
//     `recipe()` 的声明推导帧内系数（偏置修正 / 衰减因子），最后逐参数发射。
//     子类只声明配方 + 状态槽 + 单参数发射，不再各写一份 step/保存/载入。
// ══════════════════════════════════════════════════════════════════════════
class Optimizer
{
protected:
    // 强引用在前、引用在后：引用始终绑定到 *engine_owner_，优化器存活期间
    // 引擎不会析构。声明顺序即初始化顺序。
    std::shared_ptr<ComputeEngine> engine_owner_;
    ComputeEngine& engine_;
    std::vector<TensorRef> params_;      // 非拥有引用（永不为空）
    std::vector<TensorRef> grads_;       // 非拥有引用（永不为空）

    // 学习率：所有算法共用的帧内系数（`Coefficient::Lr`）。放在基类是为了让
    // "谁定义 lr"只有一处；算法各自的 β/eps/wd 仍归各自持有（它们进配方身份）。
    Scalar lr_ = 0;

    // 多精度（§9.1 / D8）：优化器**状态**（m / v / momentum）的存储精度。
    // 默认全 F32。f16 训练下状态留在 f32 是更稳的配方
    // （f16 舍入会污染二阶矩），但 profile_all_f16（四字段全 F16 的实验配方）按字面语义
    // 取 F16 —— 用户显式选择全 f16 时不予阻拦，只如实报告数值表现。
    // 参数更新（p -= ...）走 in-place，存储精度不可变（§8.3）。
    PrecisionProfile p_;

    // 校验 params/grads 数量一致（各子类 step() 开头调用）
    [[nodiscard]] exstl::Result<void> validate_sizes_() const
    {
        if (params_.size() != grads_.size()) EX_FAIL("Optimizer: params/grads size mismatch");
        return {};
    }

    // 读/写集合与别名验证（持久写之前）。
    // 参数与梯度是**互不相交的存储**：同一存储出现在两个角色上会被写两次
    // （共享参数的 dW 必须由层自己累加进同一缓冲，而不是交给优化器遍历两次）。
    [[nodiscard]] exstl::Result<void> validate_bindings_() const
    {
        EX_TRY_CHECK(validate_sizes_());
        std::unordered_set<std::uintptr_t> writes;
        for (auto& p : params_)
        {
            if (!p.get().valid()) EX_FAIL("Optimizer: invalid parameter tensor");
            if (!writes.insert(p.get().storage_id()).second)
                EX_FAIL("Optimizer: 两个参数共享同一存储（会被更新两次）");
        }
        std::unordered_set<std::uintptr_t> reads;
        for (auto& g : grads_)
        {
            if (!g.get().valid()) EX_FAIL("Optimizer: invalid gradient tensor");
            if (writes.contains(g.get().storage_id()))
                EX_FAIL("Optimizer: 参数与其梯度共享同一存储");
            if (!reads.insert(g.get().storage_id()).second)
                EX_FAIL("Optimizer: 两个梯度共享同一存储");
        }
        return {};
    }


    // 为每个参数创建同形状的零初始化 Tensor（供 Momentum/Adam/Muon 复用）
    // 精度 = p_.optimizer（状态存储精度，§9.1）
    [[nodiscard]] exstl::Result<std::vector<Tensor>> create_zero_buffers_() const
    {
        std::vector<Tensor> buffers;
        buffers.reserve(params_.size());
        for (auto& p : params_)
        {
            auto buf = engine_.create_tensor(p.get().rows(), p.get().cols(), p_.optimizer);
            auto r = engine_.zero(buf);
            EX_TRY_CHECK(r);
            buffers.push_back(std::move(buf));
        }
        return buffers;
    }

    // ── 构造期资源分配失败记录 ────────────────────────────────────────
    // 构造函数无法返回 Result，故把首次失败原因存下，由 step() 开头经
    // check_ready_() 上抛（铁律 1：禁止 throw/abort，错误一律走 Result）。
    std::optional<exstl::Error> init_error_;

    void record_init_error_(exstl::Error e)
    {
        if (!init_error_) init_error_ = std::move(e);
    }

    [[nodiscard]] exstl::Result<void> check_ready_() const
    {
        if (init_error_) EX_FAIL(*init_error_);
        return {};
    }

    [[nodiscard]] static ComputeEngine& bind_engine_(ComputeEngine& engine,
                                                     std::shared_ptr<ComputeEngine>& owner)
    {
        owner = engine.weak_from_this().lock();
        if (!owner)
            EX_FATAL("Optimizer: 引擎必须由 shared_ptr 管理"
                     "（使用 CpuEngine::create() / GpuEngine::create()）");
        return *owner;
    }

public:
    Optimizer(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
              Scalar lr, PrecisionProfile precision = PrecisionProfile{})
        : engine_owner_(), engine_(bind_engine_(engine, engine_owner_)), params_(std::move(params)),
          grads_(std::move(grads)), lr_(lr), p_(precision)
    {
    }

    virtual ~Optimizer() = default;

    // ── D7：精度配置注入（工厂 create_optimizer 在构造时透传）──────────
    void set_precision_profile(const PrecisionProfile& p) { p_ = p; }
    [[nodiscard]] const PrecisionProfile& precision_profile() const noexcept { return p_; }

    // 动态调整学习率（供 OscillationGuard 等自适应调度器使用）。
    // lr 是帧内系数：改它不改变计划身份，编译执行与顺序执行都从帧里取。
    void set_lr(Scalar lr) { lr_ = lr; }
    [[nodiscard]] Scalar lr() const noexcept { return lr_; }

    // ── 更新配方（声明）：槽/系数/规则/捕获能力的唯一真源 ───────────────
    [[nodiscard]] virtual UpdateRecipe recipe() const = 0;
    // 状态槽（顺序 = 断点契约 = `recipe().slots` 的顺序；数量必须一致，
    // `validate_state` 会把这条不一致当成实现缺陷报出来）。
    [[nodiscard]] virtual exstl::Result<void> state_slots(std::vector<Tensor>& out) const = 0;
    // 单参数更新发射：eager 与编译捕获共用这一份数学。
    [[nodiscard]] virtual exstl::Result<void> emit_parameter_(std::size_t i,
                                                              const UpdateCoefficients& c) = 0;

    // ── 单步协议（只写一次）────────────────────────────────────────────
    // 顺序即契约：就绪/读写集合校验 → 由配方推导帧内系数（偏置修正用**将要
    // 提交的步号**）→ 逐参数发射 → 成功后推进外部步号（仅 BiasCorrected）。
    [[nodiscard]] virtual exstl::Result<void> step()
    {
        EX_TRY_CHECK(check_ready_());
        EX_TRY_CHECK(validate_bindings_());
        const UpdateRecipe r = recipe();
        std::uint64_t committed = state_step() + 1;
        if (r.step == StepRule::BiasCorrected &&
            state_step() == std::numeric_limits<std::uint64_t>::max())
            EX_FAIL("Optimizer: 步号溢出（偏置修正计数）");
        const UpdateCoefficients c = coefficients_for(r, lr_, committed);
        EX_TRY_CHECK(emit_all_(c));
        if (r.step == StepRule::BiasCorrected) set_state_step(committed);
        return {};
    }

    // ── 梯度裁剪（max_norm）：全局 L2 范数裁剪 ─────────────────────
    // 计算所有梯度张量的全局 L2 范数，若超过 max_norm 则等比例缩放。
    // 在 step() 之前调用： backward() → clip_grad_norm(max_norm) → step().
    [[nodiscard]] exstl::Result<void> clip_grad_norm(Scalar max_norm)
    {
        if (max_norm <= 0 || grads_.empty()) return {};
        EX_TRY(sum, gradient_square_sum_(engine_, grads_));
        EX_TRY(norm, read_global_norm_(engine_, *sum));
        if (*norm <= max_norm) return {};
        return scale_gradients_(engine_, grads_, max_norm / *norm);
    }

private:
    friend class UpdateProgram;

    // Keep the same reduction order for eager execution and detached capture.
    static exstl::Result<Tensor> gradient_square_sum_(ComputeEngine& engine,
                                                     std::span<const TensorRef> gradients)
    {
        Tensor acc;
        for (auto& g_ref : gradients)
        {
            auto& g = g_ref.get();
            // g² = g * g（逐元素乘法）
            auto g_sq_r = dsl::compute(engine, dsl::leaf(g) * dsl::leaf(g), g.rows(), g.cols());
            EX_TRY_CHECK(g_sq_r);
            // 按行求和 → (rows, 1)（dsl::compute_reduce）
            auto row_sums_r = dsl::compute_reduce(engine, dsl::row_reduce_sum(dsl::leaf(*g_sq_r)),
                                                  g_sq_r->rows(), g_sq_r->cols());
            EX_TRY_CHECK(row_sums_r);
            // 按列求和 → (1, 1) 标量张量（dsl::compute_reduce）
            auto col_sum_r =
                dsl::compute_reduce(engine, dsl::col_reduce_sum(dsl::leaf(*row_sums_r)),
                                    row_sums_r->rows(), row_sums_r->cols());
            EX_TRY_CHECK(col_sum_r);
            if (acc.valid())
            {
                auto sum_r = dsl::compute(engine, dsl::leaf(acc) + dsl::leaf(*col_sum_r),
                                          acc.rows(), acc.cols());
                EX_TRY_CHECK(sum_r);
                acc = std::move(*sum_r);
            }
            else
            {
                acc = std::move(*col_sum_r);
            }
        }
        return acc;
    }

    static exstl::Result<Scalar> read_global_norm_(ComputeEngine& engine, const Tensor& sum)
    {
        Scalar value{};
        EX_TRY_CHECK(nn::download_span(engine, sum, std::span<Scalar>(&value, 1)));
        return std::sqrt(value);
    }

    static exstl::Result<void> scale_gradients_(ComputeEngine& engine,
                                               std::span<const TensorRef> gradients, Scalar scale)
    {
        for (auto& g_ref : gradients)
        {
            auto r = dsl::compute_into(engine, dsl::leaf(g_ref.get()) * dsl::rparam(scale),
                                       g_ref.get());
            EX_TRY_CHECK(r);
        }
        return {};
    }

public:

    // 默认实现：将所有梯度清零（所有子类行为一致）
    [[nodiscard]] virtual exstl::Result<void> zero_grad()
    {
        for (auto& g : grads_)
        {
            auto r = engine_.zero(g);
            EX_TRY_CHECK(r);
        }
        return {};
    }

    // ══ 断点状态导出/载入（P1-2，docs/internal/18 §4.2 / docs/internal/23 §2.1.1）══
    // 契约（改这块前先读）：
    //   · 张量**顺序**是格式契约：一旦随版本发布就不得改变（要改 = 升
    //     `TRAIN_STATE_VERSION` 并在载入侧分支）。顺序的唯一来源 =
    //     `state_slots()`，且必须与 `recipe().slots` 逐项一致。当前顺序：
    //       sgd            → 无状态（空列表）
    //       sgd_momentum   → 每参数 1 个：velocities_[i]
    //       muon           → 每参数 1 个：velocities_[i]
    //       adam / adamw   → 每参数 2 个：m_[i], v_[i]（交替）
    //       adamwquant     → 每参数 4 个：m16_[i], v16_[i], sm_[i], sv_[i]
    //       adamwint8      → 每参数 4 个：m_packed_[i], v_packed_[i], sm_[i], sv_[i]
    //   · 数量/形状不符 → **明确报错**（不静默接受部分状态，也不冷启动兜过去）；
    //     校验收在 `validate_state`，**持久写之前**完成（旧实现逐槽回写，
    //     第 k 槽形状不符时前 k−1 槽已被改写 = 半个断点）。
    //   · 张量的精度由文件按张量记录（序列化层），这里按目标缓冲精度回写
    //     （同精度零转换、异精度经引擎 cast；与参数形态协议同口径）；
    //   · `state_step()` = 偏置修正计数器（Adam 家族的 `t`）。**丢它 = 重启后
    //     前几百步更新量偏小**（18 §4.2 的"loss 轨迹连续"验收就卡在这里）。
    //     StepRule::None 的算法（SGD / Momentum / Muon）恒 0：它们的步号由
    //     会话持有，不得强求与优化器计数相同。
    [[nodiscard]] exstl::Result<void> save_state(std::vector<Tensor>& out) const
    {
        EX_TRY(r, check_ready_());
        EX_TRY_CHECK(state_slots(out));
        return {};
    }

    // 载入第一阶段：只校验（数量 + 槽名 + 形状），不写任何存储。
    [[nodiscard]] exstl::Result<void> validate_state(std::span<const Tensor> in) const
    {
        EX_TRY(ready, check_ready_());
        std::vector<Tensor> slots;
        EX_TRY_CHECK(state_slots(slots));
        const UpdateRecipe declared = recipe();
        const auto declared_slots = declared.slots();
        const std::size_t per_param = declared_slots.size();
        // `recipe().slots` 是**每参数**的槽表；`state_slots()` 是展开后的全量。
        if (per_param == 0 ? !slots.empty() : slots.size() != per_param * params_.size())
            EX_FAIL("优化器状态槽与配方声明不一致（" +
                    std::string(optimizer_kind_name(declared.kind)) + "）：实现给出 " +
                    std::to_string(slots.size()) + " 个，声明每参数 " + std::to_string(per_param) +
                    " 个 × " + std::to_string(params_.size()) + " 参数");
        if (in.size() != slots.size())
            EX_FAIL("优化器状态张量数不匹配（" + std::string(optimizer_kind_name(declared.kind)) +
                    " 需要 " + std::to_string(slots.size()) + " 个 = 每参数 " +
                    std::to_string(per_param) + " × " + std::to_string(params_.size()) +
                    " 参数，实际 " + std::to_string(in.size()) + "）");
        for (std::size_t i = 0; i < slots.size(); ++i)
        {
            if (slots[i].rows() == in[i].rows() && slots[i].cols() == in[i].cols()) continue;
            EX_FAIL(std::string("优化器状态形状不匹配（") +
                    std::string(state_role_name(declared_slots[i % per_param].role)) + "）：期望 " +
                    std::to_string(slots[i].rows()) + "x" + std::to_string(slots[i].cols()) +
                    "，文件里是 " + std::to_string(in[i].rows()) + "x" +
                    std::to_string(in[i].cols()));
        }
        return {};
    }

    // 载入第二阶段：全部校验通过后才回写（失败 = 状态保持载入前一致）。
    [[nodiscard]] exstl::Result<void> load_state(std::span<const Tensor> in)
    {
        EX_TRY_CHECK(validate_state(in));
        std::vector<Tensor> slots;
        EX_TRY_CHECK(state_slots(slots));
        // 校验阶段已确认数量与形状，这里只剩引擎级回写；**不在这里查槽名**——
        // 展开后的全量下标不能索引每参数的槽表（越界），而槽名对"写回失败"没有
        // 诊断价值（形状已在 validate_state 报过）。
        for (std::size_t i = 0; i < slots.size(); ++i)
            EX_TRY_CHECK(restore_state_tensor_(slots[i], in[i], "state slot"));
        return {};
    }
    [[nodiscard]] virtual std::uint64_t state_step() const noexcept { return 0; }
    virtual void set_state_step(std::uint64_t) noexcept {}

protected:
    // 状态张量回写（`load_state` 的实现件）：形状必须一致；精度不同经引擎 cast。
    [[nodiscard]] exstl::Result<void> restore_state_tensor_(Tensor& dst, const Tensor& src,
                                                     const char* what)
    {
        if (dst.rows() != src.rows() || dst.cols() != src.cols())
            EX_FAIL(std::string("优化器状态形状不匹配（") + what + "）：期望 " +
                    std::to_string(dst.rows()) + "x" + std::to_string(dst.cols()) + "，文件里是 " +
                    std::to_string(src.rows()) + "x" + std::to_string(src.cols()));
        if (dst.precision() == src.precision()) return engine_.copy_into(dst, src);
        return engine_.cast_into(src, dst);
    }

    // 逐参数发射（同一组帧内系数）。编译捕获在录制器上走同一条路径，
    // 只是系数来自运行期标量槽而不是宿主数值。子类可覆写以选择低层融合
    // （Adam 家族在整段外再包一层 IR-C 录制窗口），数值不变。
    [[nodiscard]] virtual exstl::Result<void> emit_all_(const UpdateCoefficients& c)
    {
        for (std::size_t i = 0; i < params_.size(); ++i)
            EX_TRY_CHECK(emit_parameter_(i, c));
        return {};
    }
};

// ══════════════════════════════════════════════════════════════════════════
// SGD — 随机梯度下降
//
// 算法：p -= lr * g（无状态：断点里没有状态张量，`state_step()` 恒 0）
// ══════════════════════════════════════════════════════════════════════════
class SGD : public Optimizer
{
public:
    SGD(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
        Scalar lr, PrecisionProfile precision = PrecisionProfile{})
        : Optimizer(engine, std::move(params), std::move(grads), lr, precision)
    {
    }

    [[nodiscard]] UpdateRecipe recipe() const override
    { return make_recipe(OptimizerKind::Sgd, UpdateMath{}); }
    [[nodiscard]] exstl::Result<void> state_slots(std::vector<Tensor>&) const override
    { return {}; }
    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    {
        // p -= lr * g（目标传递：原地、单 dispatch）
        return dsl::compute_into(
            engine_, dsl::leaf(params_[i]) - dsl::leaf(grads_[i]) * dsl::rparam(c.lr), params_[i]);
    }
};

// ══════════════════════════════════════════════════════════════════════════
// SGDWithMomentum — 带动量的 SGD
//
// 算法：v = β*v + (1-β)*g;  p -= lr*v
// 实现：dsl::compute_into 两步（v = β·v + (1-β)·g；p -= lr·v）
// β 是**结构**超参（进配方身份：捕获时烘进录制常量），lr 是帧内系数。
// ══════════════════════════════════════════════════════════════════════════
class SGDWithMomentum : public Optimizer
{
    Scalar beta_;
    std::vector<Tensor> velocities_;

public:
    SGDWithMomentum(ComputeEngine& engine, std::vector<TensorRef> params,
                    std::vector<TensorRef> grads, Scalar lr, Scalar beta = 0.9,
                    PrecisionProfile precision = PrecisionProfile{})
        : Optimizer(engine, std::move(params), std::move(grads), lr, precision), beta_(beta)
    {
        auto v_r = create_zero_buffers_();
        if (!v_r) record_init_error_(v_r.error());  // 不 abort：由 step() 经 Result 上抛
        else velocities_ = std::move(*v_r);
    }

    [[nodiscard]] UpdateRecipe recipe() const override
    {
        UpdateMath math;
        math.beta1 = beta_;
        return make_recipe(OptimizerKind::SgdMomentum, math, p_.optimizer);
    }
    [[nodiscard]] exstl::Result<void> state_slots(std::vector<Tensor>& out) const override
    {
        for (const auto& v : velocities_)
            out.push_back(v);
        return {};
    }
    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    {
        const Scalar one_minus_beta = Scalar{1} - beta_;
        // v = β*v + (1-β)*g（两趟原语融合为单 dispatch 的原地目标传递）
        EX_TRY_CHECK(dsl::compute_into(engine_,
                                       dsl::leaf(velocities_[i]) * dsl::rparam(beta_) +
                                           dsl::leaf(grads_[i]) * dsl::rparam(one_minus_beta),
                                       velocities_[i]));
        // p -= lr * v（原地、单 dispatch）
        return dsl::compute_into(
            engine_, dsl::leaf(params_[i]) - dsl::leaf(velocities_[i]) * dsl::rparam(c.lr),
            params_[i]);
    }
};

// ══════════════════════════════════════════════════════════════════════════
// Adam — 自适应矩估计优化器
//
// 算法：
//   m = β1*m + (1-β1)*g
//   v = β2*v + (1-β2)*g²
//   p -= lr * (m/bc1) / (sqrt(v/bc2) + eps)
// ══════════════════════════════════════════════════════════════════════════
class Adam : public Optimizer
{
protected:
    Scalar lr_;
    Scalar beta1_;
    Scalar beta2_;
    Scalar eps_;
    std::size_t t_;
    std::vector<Tensor> m_;  // 一阶矩
    std::vector<Tensor> v_;  // 二阶矩

    // ── 状态缩放（F5）：只由**状态存储精度**决定 → 恒为常量、确定性 ────────
    // f32 状态 → S = 1（逐位保持原配方）。f16 状态 → S = 4096：
    //   · 典型 |g| ∈ [1e-4, 1e-1] ⇒ m = g·S ∈ [0.4, 400]、v = g²·S² ∈ [1.7e-4,
    //     1.7e5] —— m 稳在 f16 正常区，v 的下缘远离次正规区（这正是要修的）；
    //   · 上缘 1.7e5 > 65504 ⇒ **|g| ≳ 0.0625 时 v 会溢出**。该边界与
    //     `--precision-optimizer f16` 的危险性同源，已由启动期精度告警提示
    //     （docs/internal/24 §2）；实践上配 `--max-norm` 梯度裁剪即可约束 |g|。
    //   · S 取 2 的幂 → 与 g 的相乘在 f16 下**无损**（指数平移），不引入额外舍入。
    [[nodiscard]] Scalar optimizer_state_scale_() const noexcept
    { return precision_bytes(p_.optimizer) >= 4 ? Scalar{1} : Scalar{4096}; }

    // Adam 核心更新（protected，AdamW 复用）
    // inv_bc1/inv_bc2 由 step() 提前计算（每步仅一次 pow），失败时不推进 t。
    //
    // 实现（三个 DSL 融合 kernel，零中间缓冲物化）：全部超参
    // （β1/β2/eps/lr/inv_bc1/inv_bc2）经 RParam（运行时标量）承载——值不进
    // expr_spec_key，同结构共享 fusion shader，引擎适应计算。不物化任何
    // m_hat/v_hat/sqrt_v/denom/ratio 中间张量：
    //     K1  m = β1*m + (1-β1)*g            （m_ owned，直接重赋值）
    //     K2  v = β2*v + (1-β2)*g²           （v_ owned，直接重赋值）
    //     K3  p -= lr * (inv_bc1*m) / (sqrt(inv_bc2*v)+eps)（p 为模型张量，目标传递原地更新）
    [[nodiscard]] exstl::Result<void> adam_update_(std::size_t i, const UpdateCoefficients& c)
    {
        const Scalar one_minus_beta1 = Scalar{1} - beta1_;
        const Scalar one_minus_beta2 = Scalar{1} - beta2_;
        const Tensor& g = grads_[i];

        // ── 状态缩放 S（F5，2026-10-14）───────────────────────────────────
        // 动机：Adam 的二阶矩 v ≈ (1-β2)·g²。f16 存储时 g ~ 1e-5 ⇒ v ~ 1e-10
        // **下溢为 0**，而一阶矩 m ~ 1e-8 仍在次正规区 ⇒ `m/(√v+eps)` 退化，
        // 更新量暴涨（实测 `--precision-optimizer f16` 第 1 步后即 NaN）。
        // 修法：把**进入状态更新的梯度**放大 S 倍 ⇒ m 放大 S、v 放大 S²（都回到
        // f16 的正常区）。因为 Adam 的更新是**尺度不变**的
        //     lr·(S·m̂)/(√(S²·v̂)+S·eps) = lr·m̂/(√v̂+eps)
        // 故只需同步把 eps 放大 S（保持"eps 相对 v"的比例不变），**更新量逐位
        // 不变**（f16 舍入内的差异）。S 只由状态存储精度决定（确定性，铁律 8），
        // 因此 checkpoint 里存的是同一套缩放后的状态，可原样读回。
        // ⚠ 边界：|g|·S 逼近 f16 上限 65504 时 v 会溢出 → 见
        //    `optimizer_state_scale_` 的取值与注释。
        const Scalar s_scale = optimizer_state_scale_();
        const Scalar s2 = s_scale * s_scale;
        const Scalar eps_scaled = eps_ * s_scale;

        // K1: m = β1*m + (1-β1)*g（目标传递：m_[i] 是跨步持久句柄，录制段内
        //   必须 compute_into——compute+move 的输出会在单输出融合中被内联吞掉，
        //   占位永不写入 → 下一步读未初始化内存（pitfalls §2.6/模式 I））
        EX_TRY(mr, dsl::compute_into(
                       engine_,
                       dsl::leaf(m_[i]) * dsl::rparam(beta1_) +
                           dsl::leaf(g) * dsl::rparam(one_minus_beta1 * s_scale),
                       m_[i]));

        // K2: v = β2*v + (1-β2)*g²（同 K1：into 写回持久状态 v_[i]）
        EX_TRY(vr, dsl::compute_into(
                       engine_,
                       dsl::leaf(v_[i]) * dsl::rparam(beta2_) +
                           dsl::leaf(g) * dsl::leaf(g) * dsl::rparam(one_minus_beta2 * s2),
                       v_[i]));

        // K3: p ← p - lr * (inv_bc1*m) / (sqrt(inv_bc2*v)+eps)（全链单 kernel 融合；
        //     依赖刚更新的 m_[i]/v_[i]，偏置修正系数 inv_bc1/inv_bc2 逐步变化
        //     由 RParam 承载，不进 key → 共享 shader）
        //     更新量**直接写回 p 的既有存储**（目标传递）：不再先物化等尺寸
        //     delta。旧写法在录制段内每参数各建一张全尺寸占位张量（5× 状态量
        //     峰值的主因，审查 §1 #L1）；融合在 f32 空间算、末次按 p 的存储精度
        //     落回——f32 参数与"先算 delta 再加"逐位一致，f16 参数少一次中间舍入。
        auto up = dsl::leaf(m_[i]) * dsl::rparam(c.inv_bias1);
        auto den = dsl::sqrt(dsl::leaf(v_[i]) * dsl::rparam(c.inv_bias2)) + dsl::rparam(eps_scaled);
        auto r = dsl::compute_into(engine_, dsl::leaf(params_[i]) - dsl::rparam(c.lr) * (up / den),
                                   params_[i]);
        EX_TRY_CHECK(r);
        return {};
    }

    void init_moments_()
    {
        auto m_r = create_zero_buffers_();
        if (!m_r)
        {
            record_init_error_(m_r.error());  // 不 abort：由 step() 经 Result 上抛
            return;
        }
        m_ = std::move(*m_r);
        auto v_r = create_zero_buffers_();
        if (!v_r)
        {
            record_init_error_(v_r.error());
            return;
        }
        v_ = std::move(*v_r);
    }

public:
    Adam(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
         Scalar lr, Scalar beta1 = 0.9, Scalar beta2 = 0.999, Scalar eps = 1e-8,
         PrecisionProfile precision = PrecisionProfile{})
        : Optimizer(engine, std::move(params), std::move(grads), lr, precision), beta1_(beta1),
          beta2_(beta2), eps_(eps), t_(0)
    { init_moments_(); }

    [[nodiscard]] UpdateRecipe recipe() const override
    {
        return make_recipe(OptimizerKind::Adam, UpdateMath{beta1_, beta2_, eps_, Scalar{0}},
                           p_.optimizer);
    }
    // 断点槽顺序：每参数 m_[i], v_[i]（交替）。**顺序即格式契约**。
    [[nodiscard]] exstl::Result<void> state_slots(std::vector<Tensor>& out) const override
    {
        for (std::size_t i = 0; i < m_.size(); ++i)
        {
            out.push_back(m_[i]);
            out.push_back(v_[i]);
        }
        return {};
    }
    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    { return adam_update_(i, c); }

protected:
    // 自适应家族的融合发射：整个步进录制为**一张图**——每参数的 K1/K2 状态
    // 写穿 + K3 中间量 + K4 目标传递融合为每张量一个多输出 kernel（f32 下 4 节点
    // 金刚石单 kernel 3 extras；混精度按门禁自动分裂），替代逐表达式数百个小
    // dispatch（P2 前实测 266 设备 kernel/步、host 提交 4.5ms/步）。
    // CPU begin/end 为 no-op（行为不变）。
    // （C1 已消灭 2026-11-07：原 optimizer=f16 跳录制门控已删，全精度常态
    //   走图。历史 NaN 根因 = 融合内联图外持有的持久输出 → 读未初始化内存；
    //   修法 = K1/K2 目标传递 + 融合器拒绝拼接 into 节点为非尾。见
    //   docs/contributors/pitfalls.md §2.6/模式 I。）
    // 发射顺序即正确性：解耦衰减先写参数，随后自适应更新读的是衰减后的值。
    [[nodiscard]] exstl::Result<void> emit_all_(const UpdateCoefficients& c) override
    {
        EX_TRY(b, engine_.begin_expr());
        std::optional<ExprSegment> seg;
        seg.emplace(engine_owner_);
        EX_TRY_CHECK(Optimizer::emit_all_(c));
        EX_TRY_CHECK(seg->end());
        return {};
    }

public:
    [[nodiscard]] std::uint64_t state_step() const noexcept override
    { return static_cast<std::uint64_t>(t_); }
    void set_state_step(std::uint64_t step) noexcept override
    { t_ = static_cast<std::size_t>(step); }
};

// ══════════════════════════════════════════════════════════════════════════
// AdamW — 解耦权重衰减的 Adam
//
// 算法（Loshchilov & Hutter, 2019）：
//   m = β1*m + (1-β1)*g
//   v = β2*v + (1-β2)*g²
//   p = (1 - lr*wd) * p          ← 权重衰减解耦，独立于梯度更新
//   p -= lr * (m/bc1) / (sqrt(v/bc2) + eps)
//
// 与 Adam+L2正则化的区别：
//   - L2: g' = g + wd*p，然后用 g' 做 Adam 更新 → wd 受自适应学习率缩放
//   - AdamW: 直接衰减权重 p *= (1-lr*wd)，梯度更新不受 wd 影响
//   → AdamW 的权重衰减对所有参数等效，不因自适应学习率而被稀释
// ══════════════════════════════════════════════════════════════════════════
class AdamW : public Adam
{
    friend class UpdateProgram;
    Scalar wd_;  // 权重衰减系数

public:
    AdamW(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
          Scalar lr, Scalar beta1 = 0.9, Scalar beta2 = 0.999, Scalar eps = 1e-8,
          Scalar weight_decay = 0.01, PrecisionProfile precision = PrecisionProfile{})
        : Adam(engine, std::move(params), std::move(grads), lr, beta1, beta2, eps, precision),
          wd_(weight_decay)
    {
    }

    // 与 Adam 的唯一真实差异 = 衰减规则（解耦、直接作用于参数）。wd == 0 时
    // 不建衰减节点 ⇒ 配方退化为 `decay=none`（这也是计划身份的一部分：换 wd
    // 的有无必须重录，不能靠改 lr 模拟）。
    [[nodiscard]] UpdateRecipe recipe() const override
    {
        return make_recipe(OptimizerKind::AdamW, UpdateMath{beta1_, beta2_, eps_, wd_},
                           p_.optimizer);
    }
    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    {
        if (recipe().decay == DecayRule::Decoupled)
        {
            auto& p = params_[i].get();
            EX_TRY_CHECK(dsl::compute_into(engine_, dsl::leaf(p) * dsl::rparam(c.decay), p));
        }
        return Adam::emit_parameter_(i, c);
    }
};

// ══════════════════════════════════════════════════════════════════════════
// AdamWQuant — 量化状态的 AdamW（训练显存优化，docs 21 §4.13 的 F5 第一步）
//
// **动机**：优化器状态（m/v 各 f32 = 8 B/权重）是训练显存的最大单项 ——
// 三值层训练账（latent 4 + grad 4 + m/v 8 + 打包权重 0.25 = 16.25 B/权重）里
// 占 49%。把它砍半，比继续压权重划算得多。
//
// **做法（有界尺度 + f16 payload）**：状态只存 f16，但**按行动态缩放**：
//   m16 = m_real / sm，v16 = v_real / sv（sm/sv 是 (rows,1) f32 尺度）
// 每步先推进尺度（上界估计，见下），再把新状态一趟融合写回 f16（写回本身
// 就是 RNE 舍入 → 不需要 DSL 的 round 算子、不需要新的引擎原语）。
//   · 状态显存：8 B → **4 B/权重**（+ 每行两个 f32 尺度，占 4/cols·2 B/权重，
//     cols=512 时 0.016 B —— 可忽略）；
//   · 精度：f16 的 11 bit **相对**精度（处处一致，缩放只为避免"小量级行掉进
//     非规格化区间"，即 research/f16_weight_decay 否决"直接把状态存 f16"的那
//     个失效模式）；比 bitsandbytes 的 int8 payload（8 bit 相对精度）更好。
//
// **上界估计（为什么不多付一遍遍历）**：m 是凸组合 ⇒
//     |m_new| ≤ β1·|m_old| + (1-β1)·|g| ⇒ sm_new = β1·sm + (1-β1)·row_max(|g|)·s
//     v_new   =  β2·v_old + (1-β2)·g²  ⇒ sv_new = β2·sv + (1-β2)·row_max(g²)·s
// （s = 1.02 安全系数）。尺度**无需先算出新状态**（那需要一个全尺寸 f32 临时量
// 或一个融合按块内核），只需 g 的行归约（每参数 2 次小 reduce）。
//
// **与 bitsandbytes 8-bit Adam 的差别（诚实记录）**：它是 int8 payload + 每块
// 紧凑 absmax（1 B/状态，需融合按块内核）；本版是 f16 payload + 有界尺度
// （2 B/状态，零新原语）。再往下的增量（int8 payload + 打包）已由 `AdamWInt8`
// 落地（docs 21 §4.19）：打包状态 DSL 读不了 → **融合引擎原语**
// `quantized_adamw_step`（解码/编码与更新单内核，否则 f32 临时量比省掉的还多；
// 不是本注释早年设想的"DSL round 算子"路线），~2 B/权重。
//
// 超参与 AdamW 一致（β1/β2/eps/weight decay 解耦）；`--optimizer adamwquant`。
// ══════════════════════════════════════════════════════════════════════════
class AdamWQuant : public Optimizer
{
    Scalar beta1_;
    Scalar beta2_;
    Scalar eps_;
    Scalar wd_;
    std::size_t t_ = 0;
    std::vector<Tensor> m16_;   // f16 一阶矩（按 sm 归一，值域 ≈ [-1,1]）
    std::vector<Tensor> v16_;   // f16 二阶矩（按 sv 归一，值域 ≈ [0,1]）
    std::vector<Tensor> sm_;    // (rows,1) f32：|m| 的上界
    std::vector<Tensor> sv_;    // (rows,1) f32：v 的上界
    std::size_t state_bytes_ = 0;   // 诊断/实测：状态实际占用（含尺度）

    // 上界安全系数（上界估计的富余；代价 ≤1 bit 精度）与尺度下限（首步 g 全零时
    // 防 0 除）
    static constexpr Scalar kSafety = Scalar{1.02};
    static constexpr Scalar kScaleFloor = Scalar{1e-24};

    [[nodiscard]] exstl::Result<void> init_state_()
    {
        m16_.reserve(params_.size());
        v16_.reserve(params_.size());
        sm_.reserve(params_.size());
        sv_.reserve(params_.size());
        for (auto& p : params_)
        {
            const std::size_t rows = p.get().rows(), cols = p.get().cols();
            auto m = engine_.create_tensor(rows, cols, Precision::F16, InitSpec::zero());
            if (!m.valid()) EX_FAIL("AdamWQuant: 一阶矩状态分配失败");
            auto v = engine_.create_tensor(rows, cols, Precision::F16, InitSpec::zero());
            if (!v.valid()) EX_FAIL("AdamWQuant: 二阶矩状态分配失败");
            auto sm = engine_.create_tensor(rows, 1, Precision::F32, InitSpec::zero());
            if (!sm.valid()) EX_FAIL("AdamWQuant: 一阶矩尺度分配失败");
            auto sv = engine_.create_tensor(rows, 1, Precision::F32, InitSpec::zero());
            if (!sv.valid()) EX_FAIL("AdamWQuant: 二阶矩尺度分配失败");
            state_bytes_ += rows * cols * 2u * 2u + rows * 4u * 2u;
            m16_.push_back(std::move(m));
            v16_.push_back(std::move(v));
            sm_.push_back(std::move(sm));
            sv_.push_back(std::move(sv));
        }
        return {};
    }

    // 单个参数的 AdamW 更新（三 K 的结构与 Adam 同族：K1 一阶矩、K2 二阶矩、
    // K3 参数更新；此处每 K 都多一趟"尺度前进 + f16 归一写回"）
    [[nodiscard]] exstl::Result<void> update_one_(std::size_t i, const UpdateCoefficients& c)
    {
        const Tensor& g = grads_[i];
        const std::size_t rows = g.rows(), cols = g.cols();
        const Scalar one_m_b1 = Scalar{1} - beta1_;
        const Scalar one_m_b2 = Scalar{1} - beta2_;

        // ── 尺度前进（上界；只依赖 g，不需要新状态的 f32 副本）──────────────
        EX_TRY(gabs, dsl::compute_reduce(engine_, dsl::row_reduce_max(dsl::abs(dsl::leaf(g))), rows,
                                         cols, Precision::F32));
        EX_TRY(gmax, dsl::compute_reduce(engine_, dsl::row_reduce_max(dsl::leaf(g) * dsl::leaf(g)),
                                         rows, cols, Precision::F32));
        auto sm_new = dsl::compute(engine_,
                                   dsl::max(dsl::leaf(sm_[i]) * dsl::rparam(beta1_) +
                                                dsl::leaf(*gabs) * dsl::rparam(one_m_b1 * kSafety),
                                            kScaleFloor),
                                   rows, 1, Precision::F32);
        EX_TRY_CHECK(sm_new);
        auto sv_new = dsl::compute(engine_,
                                   dsl::max(dsl::leaf(sv_[i]) * dsl::rparam(beta2_) +
                                                dsl::leaf(*gmax) * dsl::rparam(one_m_b2 * kSafety),
                                            kScaleFloor),
                                   rows, 1, Precision::F32);
        EX_TRY_CHECK(sv_new);

        // ── 状态写回（去量化 → 新状态 → ÷新尺度 → f16 RNE 写回，单 dispatch）──
        auto mw = dsl::compute_into(
            engine_,
            (dsl::leaf(m16_[i]) * dsl::row_broadcast(sm_[i]) * dsl::rparam(beta1_) +
             dsl::leaf(g) * dsl::rparam(one_m_b1)) /
                dsl::row_broadcast(*sm_new),
            m16_[i]);
        EX_TRY_CHECK(mw);
        auto vw = dsl::compute_into(
            engine_,
            (dsl::leaf(v16_[i]) * dsl::row_broadcast(sv_[i]) * dsl::rparam(beta2_) +
             dsl::leaf(g) * dsl::leaf(g) * dsl::rparam(one_m_b2)) /
                dsl::row_broadcast(*sv_new),
            v16_[i]);
        EX_TRY_CHECK(vw);

        // ── 尺度提交（写回用的是新尺度，故先换再用）────────────────────────
        sm_[i] = std::move(*sm_new);
        sv_[i] = std::move(*sv_new);

        // ── 参数更新（AdamW：weight decay 解耦到 p；偏置修正走 rparam）──────
        auto upd = dsl::compute_into(
            engine_,
            dsl::leaf(params_[i]) -
                dsl::rparam(c.lr) *
                    (dsl::rparam(c.inv_bias1) * (dsl::leaf(m16_[i]) * dsl::row_broadcast(sm_[i])) /
                         (dsl::sqrt(dsl::rparam(c.inv_bias2) *
                                    (dsl::leaf(v16_[i]) * dsl::row_broadcast(sv_[i]))) +
                          dsl::rparam(eps_)) +
                     dsl::rparam(wd_) * dsl::leaf(params_[i])),
            params_[i]);
        EX_TRY_CHECK(upd);
        return {};
    }

public:
    AdamWQuant(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
               Scalar lr, Scalar beta1 = 0.9, Scalar beta2 = 0.999, Scalar eps = 1e-8,
               Scalar weight_decay = 0.01, PrecisionProfile precision = PrecisionProfile{})
        : Optimizer(engine, std::move(params), std::move(grads), lr, precision), beta1_(beta1),
          beta2_(beta2), eps_(eps), wd_(weight_decay)
    {
        auto r = init_state_();
        if (!r) record_init_error_(r.error());
    }

    // 声明（docs 21 §4.13/§4.19 的口径都在这里写死成可比较的事实）：
    // 槽 = m16(f16)/v16(f16)/sm(f32,rows)/sv(f32,rows)；解码 = 载荷×尺度；
    // 舍入 = f16 RNE（写回即舍入）；饱和 = 无（上界估计保证 |m|≤sm）；
    // 持久格式 = 4 个张量按张量记精度。
    [[nodiscard]] UpdateRecipe recipe() const override
    { return make_recipe(OptimizerKind::AdamWQuant, UpdateMath{beta1_, beta2_, eps_, wd_}); }
    [[nodiscard]] exstl::Result<void> state_slots(std::vector<Tensor>& out) const override
    {
        for (std::size_t i = 0; i < m16_.size(); ++i)
        {
            out.push_back(m16_[i]);
            out.push_back(v16_[i]);
            out.push_back(sm_[i]);
            out.push_back(sv_[i]);
        }
        return {};
    }
    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    { return update_one_(i, c); }
    [[nodiscard]] std::uint64_t state_step() const noexcept override
    { return static_cast<std::uint64_t>(t_); }
    void set_state_step(std::uint64_t step) noexcept override
    { t_ = static_cast<std::size_t>(step); }

    // ── 诊断 / 测试视图 ───────────────────────────────────────────────────
    // 状态实际字节数（用于与 f32 Adam 的状态账对拍：后者 = Σ 2·rows·cols·4）
    [[nodiscard]] std::size_t state_bytes() const noexcept { return state_bytes_; }
    [[nodiscard]] std::size_t steps() const noexcept { return t_; }
    [[nodiscard]] const std::vector<Tensor>& moment_state() const noexcept { return m16_; }
    [[nodiscard]] const std::vector<Tensor>& variance_state() const noexcept { return v16_; }
    [[nodiscard]] const std::vector<Tensor>& moment_scales() const noexcept { return sm_; }
    [[nodiscard]] const std::vector<Tensor>& variance_scales() const noexcept { return sv_; }
};

// ══════════════════════════════════════════════════════════════════════════
// AdamWInt8 — int8 打包状态的 AdamW（训练显存优化，docs 21 §4.13 的 int8 增量）
//
// **动机**：AdamWQuant（f16 payload，4 B/权重）再往下的增量是 int8 payload
// （1 B/状态）：状态账 8 → **~2.03 B/权重**（int8 打包 1 B/元素 + 每行 f32 尺度
// 2×4/cols ≈ 0.016 B，cols=512）。代价 = 8 bit 相对精度（AdamWQuant 的 f16
// 11 bit 更好 —— 这是用精度换字节，与 bitsandbytes 8-bit Adam 同量级）。
//
// **做法（有界尺度 + int8 打包 payload）**：与 AdamWQuant 完全同构，只是
// payload 从 f16 换成 int8 打包容器（`int8_pack.hpp` 布局，1 B/元素）：
//   m_packed = quantize(m_real / sm)（qm ∈ [-127,127]；|m_real| ≤ sm ⇒ 无溢出）
// 尺度前进（sm_new = max(β1·sm + (1-β1)·row_max(|g|)·1.02, 1e-24)）仍在 DSL
// 完成（与 AdamWQuant 相同表达式，逐位一致）；**融合状态写回 + 参数更新**走
// 引擎领域原语 `quantized_adamw_step` —— int8 打包状态 DSL 读不了，必须单内核
// 内 解码→更新→编码→参数更新（否则 f32 全尺寸临时量 4 B/状态 ×2 比省掉的还多）。
//
// 超参与 AdamW 一致；`--optimizer adamwint8`。
// ══════════════════════════════════════════════════════════════════════════
class AdamWInt8 : public Optimizer
{
    Scalar beta1_;
    Scalar beta2_;
    Scalar eps_;
    Scalar wd_;
    std::size_t t_ = 0;
    std::vector<Tensor> m_packed_;  // (rows, ceil(cols/4)) f32 容器：int8 打包一阶矩
    std::vector<Tensor> v_packed_;  // 二阶矩
    std::vector<Tensor> sm_;        // (rows,1) f32：|m| 的上界
    std::vector<Tensor> sv_;        // (rows,1) f32：v 的上界
    std::size_t state_bytes_ = 0;   // 诊断/实测：状态实际占用（含尺度）

    // 上界安全系数与尺度下限（与 AdamWQuant 同口径）
    static constexpr Scalar kSafety = Scalar{1.02};
    static constexpr Scalar kScaleFloor = Scalar{1e-24};

    [[nodiscard]] exstl::Result<void> init_state_()
    {
        m_packed_.reserve(params_.size());
        v_packed_.reserve(params_.size());
        sm_.reserve(params_.size());
        sv_.reserve(params_.size());
        for (auto& p : params_)
        {
            const std::size_t rows = p.get().rows(), cols = p.get().cols();
            const std::size_t wpr = nn::i8_pack::words_per_row(cols);
            auto m = engine_.create_tensor(rows, wpr, Precision::F32, InitSpec::zero());
            if (!m.valid()) EX_FAIL("AdamWInt8: 一阶矩状态分配失败");
            auto v = engine_.create_tensor(rows, wpr, Precision::F32, InitSpec::zero());
            if (!v.valid()) EX_FAIL("AdamWInt8: 二阶矩状态分配失败");
            auto sm = engine_.create_tensor(rows, 1, Precision::F32, InitSpec::zero());
            if (!sm.valid()) EX_FAIL("AdamWInt8: 一阶矩尺度分配失败");
            auto sv = engine_.create_tensor(rows, 1, Precision::F32, InitSpec::zero());
            if (!sv.valid()) EX_FAIL("AdamWInt8: 二阶矩尺度分配失败");
            // 容器 = f32 张量承载原始字：rows·wpr·4 B/行 = cols B/行（1 B/元素）
            state_bytes_ += rows * wpr * 4u + rows * wpr * 4u + rows * 4u * 2u;
            m_packed_.push_back(std::move(m));
            v_packed_.push_back(std::move(v));
            sm_.push_back(std::move(sm));
            sv_.push_back(std::move(sv));
        }
        return {};
    }

    [[nodiscard]] exstl::Result<void> update_one_(std::size_t i, const UpdateCoefficients& c)
    {
        const Tensor& g = grads_[i];
        const std::size_t rows = g.rows(), cols = g.cols();
        const Scalar one_m_b1 = Scalar{1} - beta1_;
        const Scalar one_m_b2 = Scalar{1} - beta2_;

        // ── 尺度前进（上界；与 AdamWQuant 同一 DSL 表达式，逐位一致）──────
        EX_TRY(gabs, dsl::compute_reduce(engine_, dsl::row_reduce_max(dsl::abs(dsl::leaf(g))), rows,
                                         cols, Precision::F32));
        EX_TRY(gmax, dsl::compute_reduce(engine_, dsl::row_reduce_max(dsl::leaf(g) * dsl::leaf(g)),
                                         rows, cols, Precision::F32));
        auto sm_new = dsl::compute(engine_,
                                   dsl::max(dsl::leaf(sm_[i]) * dsl::rparam(beta1_) +
                                                dsl::leaf(*gabs) * dsl::rparam(one_m_b1 * kSafety),
                                            kScaleFloor),
                                   rows, 1, Precision::F32);
        EX_TRY_CHECK(sm_new);
        auto sv_new = dsl::compute(engine_,
                                   dsl::max(dsl::leaf(sv_[i]) * dsl::rparam(beta2_) +
                                                dsl::leaf(*gmax) * dsl::rparam(one_m_b2 * kSafety),
                                            kScaleFloor),
                                   rows, 1, Precision::F32);
        EX_TRY_CHECK(sv_new);

        // ── 融合状态写回 + 参数更新（领域原语：int8 打包状态必须单内核
        //    解码/编码；数值口径见 compute_engine.hpp 公共入口）──────────────
        EX_TRY(r, engine_.quantized_adamw_step(params_[i], g, m_packed_[i], v_packed_[i], sm_[i],
                                               *sm_new, sv_[i], *sv_new, c.lr, beta1_, beta2_, eps_,
                                               wd_, c.inv_bias1, c.inv_bias2));

        // ── 尺度提交（写回用的是新尺度，故先换再用）────────────────────────
        sm_[i] = std::move(*sm_new);
        sv_[i] = std::move(*sv_new);
        return {};
    }

public:
    AdamWInt8(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
              Scalar lr, Scalar beta1 = 0.9, Scalar beta2 = 0.999, Scalar eps = 1e-8,
              Scalar weight_decay = 0.01, PrecisionProfile precision = PrecisionProfile{})
        : Optimizer(engine, std::move(params), std::move(grads), lr, precision), beta1_(beta1),
          beta2_(beta2), eps_(eps), wd_(weight_decay)
    {
        auto r = init_state_();
        if (!r) record_init_error_(r.error());
    }

    // 声明：槽 = m/v 打包字容器（f32 承载，`PackedWords`）+ sm/sv；
    // 解码/编码 = `int8_pack.hpp`（量化 round-half-away、NaN→0，|q|≤127）；
    // 饱和 = 无（|m|≤sm 保证）；持久格式 = f32 容器原始字（原样往返）。
    // 状态写由领域原语 `quantized_adamw_step` 单内核完成（写集合见槽表）。
    [[nodiscard]] UpdateRecipe recipe() const override
    { return make_recipe(OptimizerKind::AdamWInt8, UpdateMath{beta1_, beta2_, eps_, wd_}); }
    [[nodiscard]] exstl::Result<void> state_slots(std::vector<Tensor>& out) const override
    {
        for (std::size_t i = 0; i < m_packed_.size(); ++i)
        {
            out.push_back(m_packed_[i]);
            out.push_back(v_packed_[i]);
            out.push_back(sm_[i]);
            out.push_back(sv_[i]);
        }
        return {};
    }
    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    { return update_one_(i, c); }
    [[nodiscard]] std::uint64_t state_step() const noexcept override
    { return static_cast<std::uint64_t>(t_); }
    void set_state_step(std::uint64_t step) noexcept override
    { t_ = static_cast<std::size_t>(step); }

    // ── 诊断 / 测试视图 ───────────────────────────────────────────────────
    [[nodiscard]] std::size_t state_bytes() const noexcept { return state_bytes_; }
    [[nodiscard]] std::size_t steps() const noexcept { return t_; }
    [[nodiscard]] const std::vector<Tensor>& packed_moment_state() const noexcept
    { return m_packed_; }
    [[nodiscard]] const std::vector<Tensor>& packed_variance_state() const noexcept
    { return v_packed_; }
    [[nodiscard]] const std::vector<Tensor>& moment_scales() const noexcept { return sm_; }
    [[nodiscard]] const std::vector<Tensor>& variance_scales() const noexcept { return sv_; }
};

// ══════════════════════════════════════════════════════════════════════════
// Newton-Schulz 正交化 — Muon 的核心操作
//
// 给定矩阵 G，计算其最近的半正交矩阵 Ortho(G) = U V^T（G = U S V^T 为 SVD）。
// 使用 quintic Newton-Schulz 迭代高效逼近，系数经调优可在 5 步内收敛。
//
// 算法：
//   X = G / (||G||_F + eps)
//   for _ in range(steps):
//       A = X @ X^T
//       B = b*A + c*A^2
//       X = a*X + B @ X
//
// 参考：Keller Jordan et al., "Muon: An optimizer for hidden layers in neural networks"
// ══════════════════════════════════════════════════════════════════════════
[[nodiscard]] inline exstl::Result<Tensor>
newton_schulz_orthogonalize(ComputeEngine& engine, const Tensor& G, std::size_t steps = 5,
                            Scalar eps = 1e-7f, Precision prec = Precision::F32)
{
    // 调优后的 quintic 多项式系数（使 φ^N(x) → 1 for x ∈ [0,1]）
    constexpr Scalar a = 3.4445f;
    constexpr Scalar b = -4.7750f;
    constexpr Scalar c = 2.0315f;

    // 计算 Frobenius 范数的平方：||G||_F² = Σ g_ij²
    // 逐元素链与行归约**融合为单 dispatch**（不物化 norm_sq 中间张量），
    // 再对 (rows,1) 小向量做列归约 → (1,1)
    auto row_sum_norm = dsl::compute_reduce(
        engine, dsl::row_reduce_sum(dsl::leaf(G) * dsl::leaf(G)), G.rows(), G.cols(), prec);
    EX_TRY_CHECK(row_sum_norm);
    // 二级归约（(rows,1) → (1,1)）用 dsl::compute_reduce
    auto total_norm_sq = dsl::compute_reduce(engine, dsl::col_reduce_sum(dsl::leaf(*row_sum_norm)),
                                             row_sum_norm->rows(), row_sum_norm->cols(), prec);
    EX_TRY_CHECK(total_norm_sq);
    // 从 (1,1) Tensor 提取标量值
    // 使用宿主桥下载后取值（一次 PCIe 下载，可接受；17 §3 D11）
    std::vector<Scalar> total_buf(total_norm_sq->rows() * total_norm_sq->cols());
    auto dl_r = nn::download_span(engine, *total_norm_sq, std::span(total_buf));
    EX_TRY_CHECK(dl_r);
    Scalar norm_sq_val = total_buf[0];
    Scalar inv_norm_scalar = Scalar{1} / std::sqrt(norm_sq_val + eps * eps);

    // X = G * inv_norm_scalar（归一化）：单表达式（GPU 上 1 个融合 kernel +
    // 1 次分配）
    auto X =
        dsl::compute(engine, dsl::leaf(G) * dsl::rparam(inv_norm_scalar), G.rows(), G.cols(), prec);
    EX_TRY_CHECK(X);
    // 选更小一侧构造母矩阵，避免显存爆炸（Muon 显存 > AdamW 的根因）：
    //   - 短宽/方阵（m ≤ n）：行正交化，母矩阵 A = X·X^T（m×m，m 为短边）
    //   - 高窄矩阵（m > n）：列正交化，母矩阵 G = X^T·X（n×n，n 为短边）
    // 故母矩阵恒为 min(m,n)² 而非 max(m,n)²：对高窄大参数（如 50257×1024 的
    // 词嵌入），沿长边构造 50257² 的 A/A²（≈10GB/个）必 OOM，沿短边只需
    // 1024²（≈4MB）。且列正交化要求 n ≤ m，高窄时"列"是唯一可达的近正交目标，
    // 数学上与参考实现（对短边一侧正交化）一致。
    const std::size_t m = G.rows();
    const std::size_t n = G.cols();
    const bool tall = m > n;

    if (!tall)
    {
        // 行正交化：X ← (a + bA + cA²)·X，A = X·X^T（m×m）
        // 每步 5 次 dispatch：matmul(A) + matmul(A²) + 融合原地 A=bA+cA²
        //                  + matmul(BX) + 融合原地 BX+=aX
        for (std::size_t t = 0; t < steps; ++t)
        {
            // 纯 matmul 经 DSL 直写（scan 的 optimizer dry-run 自动登记结构）
            auto A = dsl::compute(engine,           // A = X·X^T
                                  dsl::matmul(*X, *X, false, true), m, m, prec);
            EX_TRY_CHECK(A);
            auto A_sq = dsl::compute(engine,         // A²
                                     dsl::matmul(*A, *A, false, false), m, m, prec);
            EX_TRY_CHECK(A_sq);
            // A = b·A + c·A²：一次原地目标传递（GPU 上 1 个 kernel）
            auto accA = dsl::compute_into(
                engine, dsl::leaf(*A) * dsl::rparam(b) + dsl::leaf(*A_sq) * dsl::rparam(c), *A);
            EX_TRY_CHECK(accA);
            auto BX = dsl::compute(engine,           // B·X
                                   dsl::matmul(*A, *X, false, false), m, n, prec);
            EX_TRY_CHECK(BX);
            // BX += a·X（原地目标传递：单 dispatch，不额外分配）
            auto accBX =
                dsl::compute_into(engine, dsl::leaf(*BX) + dsl::leaf(*X) * dsl::rparam(a), *BX);
            EX_TRY_CHECK(accBX);
            X = std::move(*BX);
        }
    }
    else
    {
        // 列正交化：X ← X·(a + bG + cG²)，G = X^T·X（n×n，n < m）
        // 由 X_new^T·X_new = (aI+bG+cG²)·G·(...)=φ(G)²·G，驱动 G → I（列正交）。
        // 母矩阵恒为 n×n，高窄时远小于 m×m。
        for (std::size_t t = 0; t < steps; ++t)
        {
            // 纯 matmul 经 DSL 直写（同上，scan optimizer dry-run 登记）
            auto Gr = dsl::compute(engine,           // G = X^T·X（n×n）
                                   dsl::matmul(*X, *X, true, false), n, n, prec);
            EX_TRY_CHECK(Gr);
            auto Gr_sq = dsl::compute(engine,        // G²
                                      dsl::matmul(*Gr, *Gr, false, false), n, n, prec);
            EX_TRY_CHECK(Gr_sq);
            // G = b·G + c·G²（同上：一次原地目标传递，单 kernel）
            auto accG = dsl::compute_into(
                engine, dsl::leaf(*Gr) * dsl::rparam(b) + dsl::leaf(*Gr_sq) * dsl::rparam(c), *Gr);
            EX_TRY_CHECK(accG);
            auto XM = dsl::compute(engine,           // X·G
                                   dsl::matmul(*X, *Gr, false, false), m, n, prec);
            EX_TRY_CHECK(XM);
            // XM += a·X（原地目标传递：单 dispatch）
            auto accXM =
                dsl::compute_into(engine, dsl::leaf(*XM) + dsl::leaf(*X) * dsl::rparam(a), *XM);
            EX_TRY_CHECK(accXM);
            X = std::move(*XM);
        }
    }

    return *X;
}

// ══════════════════════════════════════════════════════════════════════════
// Muon — MomentUm Orthogonalized by Newton-Schulz
//
// 算法（Keller Jordan et al., 2024）：
//   对于每个 2D 参数 p：
//     1. SGD-Momentum: v = μ*v + g
//     2. Newton-Schulz 正交化: update = NS5(v)  // 将更新矩阵正交化
//     3. 参数更新: p -= lr * update
//
// 设计要点：
//   - 仅对 ≥2D 的参数（权重矩阵）应用 Muon
//   - 嵌入层、分类头、bias/gain 应使用 AdamW
//   - Nesterov 动量可略微提升性能
//
// 参考：
//   - https://kellerjordan.github.io/posts/muon/
//   - https://github.com/KellerJordan/Muon
// ══════════════════════════════════════════════════════════════════════════
class Muon : public Optimizer
{
    Scalar momentum_;
    bool nesterov_;
    std::size_t ns_steps_;
    Scalar ns_eps_;
    std::vector<Tensor> velocities_;

public:
    Muon(ComputeEngine& engine, std::vector<TensorRef> params, std::vector<TensorRef> grads,
         Scalar lr, Scalar momentum = 0.95f, bool nesterov = true, std::size_t ns_steps = 5,
         Scalar ns_eps = 1e-7f, PrecisionProfile precision = PrecisionProfile{})
        : Optimizer(engine, std::move(params), std::move(grads), lr, precision),
          momentum_(momentum), nesterov_(nesterov), ns_steps_(ns_steps), ns_eps_(ns_eps)
    {
        auto v_r = create_zero_buffers_();
        if (!v_r) record_init_error_(v_r.error());  // 不 abort：由 step() 经 Result 上抛
        else velocities_ = std::move(*v_r);
    }

    // 声明：槽 = 每参数 1 个动量缓冲；无偏置修正（state_step 恒 0）；
    // 无衰减（Muon 的缩放已折进逐参数的 `0.2·sqrt(max(m,n))`，是形状派生常量）。
    // 矩阵方向：按参数本身的行/列做 NS 正交化（不做转置）；非 2D 参数回退到
    // 标准 SGD 更新（现有实现的形状分支，见 emit_parameter_）。
    [[nodiscard]] UpdateRecipe recipe() const override
    {
        UpdateMath math;
        math.beta1 = momentum_;      // 动量系数
        math.eps = ns_eps_;          // NS 归一化 eps
        math.iterations = static_cast<std::uint32_t>(ns_steps_);
        math.nesterov = nesterov_;
        return make_recipe(OptimizerKind::Muon, math, p_.optimizer);
    }
    [[nodiscard]] exstl::Result<void> state_slots(std::vector<Tensor>& out) const override
    {
        for (const auto& v : velocities_)
            out.push_back(v);
        return {};
    }

    [[nodiscard]] exstl::Result<void> emit_parameter_(std::size_t i,
                                                      const UpdateCoefficients& c) override
    {
        {
            const Tensor& g = grads_[i];

            // 1. SGD-Momentum: v = μ*v + g（两趟原语融合为单 dispatch）
            auto r = dsl::compute_into(
                engine_, dsl::leaf(velocities_[i]) * dsl::rparam(momentum_) + dsl::leaf(g),
                velocities_[i]);
            EX_TRY_CHECK(r);
            // 确定用于正交化的更新方向（Nesterov 时需临时缓冲，否则直接用 v）
            std::optional<Tensor> nesterov_buf;
            if (nesterov_)
            {
                // Nesterov: update = g + μ*v（单表达式：一次 dispatch + 一次分配）
                auto buf = dsl::compute(
                    engine_, dsl::leaf(g) + dsl::leaf(velocities_[i]) * dsl::rparam(momentum_),
                    g.rows(), g.cols(), p_.optimizer);
                EX_TRY_CHECK(buf);
                nesterov_buf = std::move(*buf);
            }
            const Tensor& update = nesterov_buf ? *nesterov_buf : velocities_[i];

            // 2. Newton-Schulz 正交化（仅对 ≥2D 参数，即 rows > 1 且 cols > 1）
            if (params_[i].get().rows() > 1 && params_[i].get().cols() > 1)
            {
                auto ortho_update =
                    newton_schulz_orthogonalize(engine_, update, ns_steps_, ns_eps_, p_.optimizer);
                EX_TRY_CHECK(ortho_update);
                // 3. 参数更新: p -= lr * 0.2 * sqrt(max(m,n)) * NS(update)
                //    NorMuon 论文 / KellerJordan 参考实现的形状缩放：NS 输出谱范数为 1，
                //    不缩放则等效学习率偏差 0.2*sqrt(max(m,n)) 倍（如 256×768 权重 → 5.5×）
                const std::size_t m = params_[i].get().rows();
                const std::size_t n = params_[i].get().cols();
                const std::size_t big = m > n ? m : n;
                const Scalar muon_scale = Scalar{0.2} * std::sqrt(static_cast<Scalar>(big));
                r = dsl::compute_into(engine_,
                                      dsl::leaf(params_[i]) + dsl::leaf(*ortho_update) *
                                                                  dsl::rparam(-c.lr * muon_scale),
                                      params_[i]);
                EX_TRY_CHECK(r);
            }
            else
            {
                // 非 2D 参数（bias 等）：标准 SGD 更新（目标传递：原地、单 dispatch）
                r = dsl::compute_into(
                    engine_, dsl::leaf(params_[i]) + dsl::leaf(update) * dsl::rparam(-c.lr),
                    params_[i]);
                EX_TRY_CHECK(r);
            }
        }
        return {};
    }
};

// ── 优化器元数据表（RV-04：新增一个优化器不再要改 5~6 处）─────────────────
// **名单的唯一真源**。此前同一份名单散落多处：本文件工厂、text_train 的硬编码
// 白名单、mnist_train 帮助文本、gui.py 的 OPTIMIZER_OPTIONS、
// mem_probe 的状态缓冲分支（该探针已迁新仓库）等（AGENTS §3 把"别忘了改这几处"写成提醒
// ——提醒本身就说明设计有问题）。现在全部查表：
//   · CLI 校验 / 帮助文本  → find_optimizer / optimizer_names
//   · 显存状态预算（新仓库 mem_probe）→ state_bufs / half_state
//   · GUI 选项             → CLI --help（由本表生成）+ bench/gui_cli_audit.py 断言
// 新增优化器只需：① 在本表加一行；② 在下方 create_optimizer 加一个分支
//（构造器必须手写，无法表驱动）。
// 字段：
//   name       CLI/GUI 的稳定标识（与 create_optimizer 的 name 严格同串）
//   display    人读名（帮助/审计/未来 GUI 显示用）
//   beta       是否消费 beta1/beta2（sgd 家族与 muon 忽略这两个参数）
//   state_bufs 每权重**全尺寸**状态缓冲数（显存账：0 = 无状态）
//   half_state 状态是否减半存储（AdamWQuant：f16 payload + 逐行有界尺度）
struct OptimizerMeta
{
    std::string_view name;
    std::string_view display;
    bool beta;
    std::uint8_t state_bufs;
    bool half_state;
    OptimizerKind kind;   // 与更新配方（update_recipe.hpp）的枚举同一身份
};

inline constexpr OptimizerMeta kOptimizerTable[] = {
    {"sgd", "SGD", false, 0, false, OptimizerKind::Sgd},
    {"sgd_momentum", "SGD + Momentum", false, 1, false, OptimizerKind::SgdMomentum},
    {"adam", "Adam", true, 2, false, OptimizerKind::Adam},
    {"adamw", "AdamW", true, 2, false, OptimizerKind::AdamW},
    {"adamwquant", "AdamW（量化状态）", true, 2, true, OptimizerKind::AdamWQuant},
    {"adamwint8", "AdamW（int8 状态）", true, 2, true, OptimizerKind::AdamWInt8},
    {"muon", "Muon", false, 1, false, OptimizerKind::Muon},
};

[[nodiscard]] constexpr std::span<const OptimizerMeta> optimizer_table() noexcept
{ return kOptimizerTable; }

// 按 CLI 名查元数据；未知名 → nullptr（调用方负责报错，不静默降级）
[[nodiscard]] inline const OptimizerMeta* find_optimizer(std::string_view name) noexcept
{
    for (const auto& m : kOptimizerTable)
        if (m.name == name) return &m;
    return nullptr;
}

// 名单文本（帮助文本 / 报错提示 / 审计脚本解析共用同一口径）：
// sep = '/' → "sgd/sgd_momentum/..."；sep = ", " → "sgd, sgd_momentum, ..."
[[nodiscard]] inline std::string optimizer_names(std::string_view sep)
{
    std::string s;
    for (const auto& m : kOptimizerTable)
    {
        if (!s.empty()) s += sep;
        s += m.name;
    }
    return s;
}

// ── 优化器工厂函数 ────────────────────────────────────────────────────────
// 根据名称创建对应优化器（名单与校验口径见上方 kOptimizerTable）。
// 未知名 → 错误通道（消息带 optimizer_names()，不返回空指针）。
// precision：模型级精度配置（§9.1）——状态张量按 p.optimizer 创建，参数更新
// 走 in-place（存储精度不可变）。默认全 F32。
// beta1/beta2：仅 adam/adamw 使用（sgd 家族与 muon 忽略）。默认 0.9/0.999；
// LLM 预训练惯例常取 beta2=0.95（如 GPT-3 / LLaMA 配方）。
[[nodiscard]] inline exstl::Result<std::unique_ptr<Optimizer>>
create_optimizer(std::string_view name, ComputeEngine& engine, std::vector<TensorRef> params,
                 std::vector<TensorRef> grads, Scalar lr, Scalar weight_decay = 0,
                 PrecisionProfile precision = PrecisionProfile{}, Scalar beta1 = 0.9,
                 Scalar beta2 = 0.999)
{
    // 每个名字一个分支（构造器签名各异，无法表驱动）；名字集合仍以
    // kOptimizerTable 为唯一真源——上面的表决定"有哪些名字"，本链只负责构造。
    std::unique_ptr<Optimizer> opt;
    if (name == "sgd")
        opt = std::make_unique<SGD>(engine, std::move(params), std::move(grads), lr, precision);
    else if (name == "sgd_momentum")
        opt = std::make_unique<SGDWithMomentum>(engine, std::move(params), std::move(grads), lr,
                                                beta1, precision);
    else if (name == "adam")
        opt = std::make_unique<Adam>(engine, std::move(params), std::move(grads), lr, beta1, beta2,
                                     1e-8, precision);
    else if (name == "adamw")
        opt = std::make_unique<AdamW>(engine, std::move(params), std::move(grads), lr, beta1, beta2,
                                      1e-8, weight_decay, precision);
    else if (name == "adamwquant")
        opt = std::make_unique<AdamWQuant>(engine, std::move(params), std::move(grads), lr, beta1,
                                           beta2, 1e-8, weight_decay, precision);
    else if (name == "adamwint8")
        opt = std::make_unique<AdamWInt8>(engine, std::move(params), std::move(grads), lr, beta1,
                                          beta2, 1e-8, weight_decay, precision);
    else if (name == "muon")
        opt = std::make_unique<Muon>(engine, std::move(params), std::move(grads), lr, 0.95f, true, 5,
                                     1e-7f, precision);
    else
        EX_FAIL("create_optimizer: 未知优化器名 '" + std::string(name) + "'（可用: " +
                optimizer_names("/") + "）");
    return std::move(opt);
}

} // namespace nn
