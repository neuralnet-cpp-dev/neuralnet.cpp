// SPDX-License-Identifier: MIT
#pragma once
// ── 更新配方（update recipe）──────────────────────────────────────────────
//
// 一次参数更新需要的全部**声明**：状态槽（顺序/精度/形状/初值）、帧内系数
// 顺序、衰减与偏差修正语义、eps 位置、外部步号语义、编译执行（捕获）能力。
//
// 为什么要这一层：优化器数学、捕获计划（`UpdateProgram`）与会话入口此前
// 各自知道一半事实——槽数写在 `save_state`、偏置修正写在 Adam::step、
// 衰减系数写在 UpdateProgram、能力门槛写在 `TrainingSession`/`TextTrainer`
// 的名单比较里（`optimizer != "adam" && != "adamw"`）。任一侧新增优化器都要
// 在四处同步，漏一处就是静默错配。这里把它们收成一份**可比较、可打印**的
// 声明，消费方只读它。
//
// 两条边界（改之前先读）：
//   · **帧内系数**（Coefficient）＝ 每步都会变的值：学习率、偏置修正、衰减
//     因子。它们在 `bind` 时作为运行期标量槽绑定，不进计划身份。
//   · **计划身份**（`UpdateMath` + 槽布局 + 规则枚举）＝ 捕获时被烘进录制
//     程序常量与节点结构的值：β₁/β₂/eps/权重衰减、动量/NS 迭代数、衰减与
//     eps 的**位置**（是否乘进梯度、是否在根号内）。改这些语义必须重录
//     （`same_update_plan` 比对失败即拒绝），不允许"改个 lr 假装另一种衰减"。
//
// 槽**顺序**是断点契约：`StateSlot` 表的顺序 = `Optimizer::state_slots()`
// 的产出顺序 = 文件里状态张量的顺序。新增槽只能追加并在载入侧按版本分支。

#include "core_config.hpp"
#include "precision.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace nn
{

// 与 `kOptimizerTable` 一一对应（名字的唯一真源仍在表里，这里只是类型）。
enum class OptimizerKind : std::uint8_t
{
    Sgd,
    SgdMomentum,
    Adam,
    AdamW,
    AdamWQuant,
    AdamWInt8,
    Muon
};

// 状态槽的数学角色。读/写公式的唯一真源是各优化器的
// `emit_parameter_`（eager 与捕获共用同一份发射代码）。
enum class StateRole : std::uint8_t
{
    Velocity,           // v ← μ·v + g（SGD+Momentum）/ v ← μ·v + g（Muon 的动量累积）
    FirstMoment,        // m ← β₁·m + (1−β₁)·g
    SecondMoment,       // v ← β₂·v + (1−β₂)·g²
    MomentPayloadF16,   // m 的 f16 载荷（值域按 sm 归一，有界尺度）
    VariancePayloadF16, // v 的 f16 载荷（按 sv 归一）
    MomentPayloadI8,    // m 的 int8 打包载荷（容器 = f32 张量当原始字）
    VariancePayloadI8,  // v 的 int8 打包载荷
    MomentScale,        // sm：(rows,1) f32，|m| 的上界
    VarianceScale       // sv：(rows,1) f32，v 的上界
};

// 槽与参数张量的形状关系（不是具体形状：配方只声明关系，形状由参数决定）。
enum class StateShape : std::uint8_t
{
    Parameter,      // 与参数同形 (rows, cols)
    Row,            // (rows, 1)
    PackedWords     // (rows, words_per_row(cols))：int8 打包容器
};

enum class StateInit : std::uint8_t
{
    Zero
};

// 权重衰减的作用点。CoupledL2 = g ← g + wd·p（进矩）；Decoupled = 直接衰减 p。
// 目前只有 Decoupled 有实现（AdamW 家族）；Adam/SGD 家族不消费 weight_decay。
enum class DecayRule : std::uint8_t
{
    None,
    Decoupled
};

// 外部步号（`Optimizer::state_step()`）的语义。
//   None          — 数学不消费步号（SGD / Momentum / Muon）：计数器恒 0，
//                   会话的 `optimizer_step` 是唯一权威，不得强求两者相等。
//   BiasCorrected — 偏置修正用"将要提交的步号"（Adam 家族）。
enum class StepRule : std::uint8_t
{
    None,
    BiasCorrected
};

// eps 出现的位置（数值语义的一部分，进计划身份）。
enum class EpsPlacement : std::uint8_t
{
    None,
    OutsideSqrt     // p -= lr·(m̂)/(√v̂ + eps)
};

// 帧内绑定的系数（只读、每步可变）。顺序 = 计划的标量槽顺序。
enum class Coefficient : std::uint8_t
{
    Lr,
    InvBias1,       // 1/(1−β₁^t)，t = 将要提交的步号
    InvBias2,       // 1/(1−β₂^t)
    DecayFactor     // 1 − lr·wd（解耦衰减的乘子）
};

struct StateSlot
{
    StateRole role;
    Precision precision;
    StateShape shape;
    StateInit init;
};

// 算法的结构超参（计划身份的一部分：捕获时被烘进录制常量）。
struct UpdateMath
{
    Scalar beta1 = 0.9f;        // Adam 家族 β₁；Momentum/Muon 的动量系数
    Scalar beta2 = 0.999f;      // Adam 家族 β₂
    Scalar eps = 1e-8f;         // 分母下限；Muon 的 NS 归一化 eps
    Scalar weight_decay = 0; // 仅 DecayRule 非 None 时参与；值本身也是结构（决定是否建衰减节点）
    std::uint32_t iterations = 0; // Muon 的 NS 迭代数（其余为 0）
    bool nesterov = false; // Muon 的 Nesterov 开关
};

struct UpdateRecipe
{
    // 内联定容存储：槽表里可能带**运行期**才知道的精度（`PrecisionProfile::optimizer`），
    // 因此不能放在函数内 `static`（第一次调用的精度会把表钉死，后来者拿到错声明），
    // 也不能借临时对象的 span（生命周期）。
    static constexpr std::size_t kMaxSlots = 4;
    static constexpr std::size_t kMaxCoefficients = 4;

    OptimizerKind kind = OptimizerKind::Sgd;
    DecayRule decay = DecayRule::None;
    StepRule step = StepRule::None;
    EpsPlacement eps = EpsPlacement::None;
    UpdateMath math{};
    // 是否存在编译执行（捕获）路径。false 时必须给出原因：该算法会留在
    // 会话的顺序执行路径上（不是静默降级，入口侧据此明确拒绝混用）。
    bool captured = false;
    std::string_view capture_disabled_reason{};
    // 状态由引擎领域原语单内核写入时的原语名（写集合仍须体现在槽表里，
    // 可见时机 = 该内核结束；空 = 逐表达式 DSL 发射）。
    std::string_view vendor_kernel{};

    [[nodiscard]] std::span<const StateSlot> slots() const noexcept
    { return {slot_storage_.data(), slot_count_}; }
    [[nodiscard]] std::span<const Coefficient> coefficients() const noexcept
    { return {coefficient_storage_.data(), coefficient_count_}; }

    void add_slot(StateSlot slot)
    {
        if (slot_count_ >= kMaxSlots) return; // 定容：超出即实现缺陷，由槽数校验兜住
        slot_storage_[slot_count_++] = slot;
    }
    void add_coefficient(Coefficient c)
    {
        if (coefficient_count_ >= kMaxCoefficients) return;
        coefficient_storage_[coefficient_count_++] = c;
    }

    // 系数在帧标量槽里的下标（None = 本算法不消费该系数）。
    [[nodiscard]] std::optional<std::size_t> coefficient(Coefficient c) const noexcept
    {
        const auto list = coefficients();
        for (std::size_t i = 0; i < list.size(); ++i)
            if (list[i] == c) return i;
        return std::nullopt;
    }
    [[nodiscard]] bool writes_state() const noexcept { return slot_count_ != 0; }

private:
    std::array<StateSlot, kMaxSlots> slot_storage_{};
    std::uint8_t slot_count_ = 0;
    std::array<Coefficient, kMaxCoefficients> coefficient_storage_{};
    std::uint8_t coefficient_count_ = 0;
};

// ── 静态槽/系数表（声明侧的单一真源）──────────────────────────────────────

// Adam 家族与动量族的槽精度跟随 `PrecisionProfile::optimizer`，故槽表在
// `make_recipe` 里按精度就地生成；量化家族的持久形态固定，用下面的常量表。
inline constexpr StateSlot kQuantSlotTemplates[] = {
    {StateRole::MomentPayloadF16, Precision::F16, StateShape::Parameter, StateInit::Zero},
    {StateRole::VariancePayloadF16, Precision::F16, StateShape::Parameter, StateInit::Zero},
    {StateRole::MomentScale, Precision::F32, StateShape::Row, StateInit::Zero},
    {StateRole::VarianceScale, Precision::F32, StateShape::Row, StateInit::Zero}};
inline constexpr StateSlot kInt8SlotTemplates[] = {
    {StateRole::MomentPayloadI8, Precision::F32, StateShape::PackedWords, StateInit::Zero},
    {StateRole::VariancePayloadI8, Precision::F32, StateShape::PackedWords, StateInit::Zero},
    {StateRole::MomentScale, Precision::F32, StateShape::Row, StateInit::Zero},
    {StateRole::VarianceScale, Precision::F32, StateShape::Row, StateInit::Zero}};

inline constexpr Coefficient kCoeffLrOnly[] = {Coefficient::Lr};
inline constexpr Coefficient kCoeffAdaptive[] = {Coefficient::Lr, Coefficient::InvBias1,
                                                 Coefficient::InvBias2};
inline constexpr Coefficient kCoeffAdaptiveDecay[] = {
    Coefficient::Lr, Coefficient::InvBias1, Coefficient::InvBias2, Coefficient::DecayFactor};

[[nodiscard]] constexpr std::string_view optimizer_kind_name(OptimizerKind k) noexcept
{
    switch (k)
    {
    case OptimizerKind::Sgd:
        return "sgd";
    case OptimizerKind::SgdMomentum:
        return "sgd_momentum";
    case OptimizerKind::Adam:
        return "adam";
    case OptimizerKind::AdamW:
        return "adamw";
    case OptimizerKind::AdamWQuant:
        return "adamwquant";
    case OptimizerKind::AdamWInt8:
        return "adamwint8";
    case OptimizerKind::Muon:
        return "muon";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view state_role_name(StateRole r) noexcept
{
    switch (r)
    {
    case StateRole::Velocity:
        return "velocity";
    case StateRole::FirstMoment:
        return "m";
    case StateRole::SecondMoment:
        return "v";
    case StateRole::MomentPayloadF16:
        return "m16";
    case StateRole::VariancePayloadF16:
        return "v16";
    case StateRole::MomentPayloadI8:
        return "m_i8";
    case StateRole::VariancePayloadI8:
        return "v_i8";
    case StateRole::MomentScale:
        return "sm";
    case StateRole::VarianceScale:
        return "sv";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view coefficient_name(Coefficient c) noexcept
{
    switch (c)
    {
    case Coefficient::Lr:
        return "lr";
    case Coefficient::InvBias1:
        return "inv_bias1";
    case Coefficient::InvBias2:
        return "inv_bias2";
    case Coefficient::DecayFactor:
        return "decay_factor";
    }
    return "unknown";
}

// ── 声明构造 ──────────────────────────────────────────────────────────────
// state_precision = 状态张量的存储精度（`PrecisionProfile::optimizer`）；
// 量化家族按自己的持久形态声明，忽略该入参。
[[nodiscard]] inline UpdateRecipe make_recipe(OptimizerKind kind, const UpdateMath& math,
                                              Precision state_precision = Precision::F32)
{
    UpdateRecipe r{};
    r.kind = kind;
    r.math = math;
    const auto add_adaptive_coefficients = [&r](bool with_decay)
    {
        r.add_coefficient(Coefficient::Lr);
        r.add_coefficient(Coefficient::InvBias1);
        r.add_coefficient(Coefficient::InvBias2);
        if (with_decay) r.add_coefficient(Coefficient::DecayFactor);
    };
    switch (kind)
    {
    case OptimizerKind::Sgd:
        r.add_coefficient(Coefficient::Lr);
        r.captured = true;
        break;
    case OptimizerKind::SgdMomentum:
        r.add_slot({StateRole::Velocity, state_precision, StateShape::Parameter, StateInit::Zero});
        r.add_coefficient(Coefficient::Lr);
        r.captured = true;
        break;
    case OptimizerKind::Adam:
    case OptimizerKind::AdamW:
        r.add_slot(
            {StateRole::FirstMoment, state_precision, StateShape::Parameter, StateInit::Zero});
        r.add_slot(
            {StateRole::SecondMoment, state_precision, StateShape::Parameter, StateInit::Zero});
        r.step = StepRule::BiasCorrected;
        r.eps = EpsPlacement::OutsideSqrt;
        // 衰减是否**建节点**由 wd 的值决定 → 值本身属于计划身份。
        r.decay = kind == OptimizerKind::AdamW && math.weight_decay != 0 ? DecayRule::Decoupled
                                                                         : DecayRule::None;
        add_adaptive_coefficients(r.decay == DecayRule::Decoupled);
        r.captured = true;
        break;
    case OptimizerKind::AdamWQuant:
        for (const auto& slot : kQuantSlotTemplates)
            r.add_slot(slot);
        r.step = StepRule::BiasCorrected;
        r.eps = EpsPlacement::OutsideSqrt;
        r.decay = DecayRule::Decoupled;
        // 衰减项写在融合表达式里（`p -= lr·(… + wd·p)`），wd 是结构常量、
        // 不需要单独的衰减乘子系数（与 AdamW 的两个节点写法不同，代数等价）。
        add_adaptive_coefficients(false);
        r.captured = false;
        r.capture_disabled_reason = "有界尺度的 f16 状态尚未进入捕获器的受限原语集";
        break;
    case OptimizerKind::AdamWInt8:
        for (const auto& slot : kInt8SlotTemplates)
            r.add_slot(slot);
        r.step = StepRule::BiasCorrected;
        r.eps = EpsPlacement::OutsideSqrt;
        r.decay = DecayRule::Decoupled;
        add_adaptive_coefficients(false);
        r.captured = false;
        r.capture_disabled_reason =
            "int8 打包状态由领域原语 quantized_adamw_step 单内核写入（DSL 读不了打包字）";
        r.vendor_kernel = "quantized_adamw_step";
        break;
    case OptimizerKind::Muon:
        r.add_slot({StateRole::Velocity, state_precision, StateShape::Parameter, StateInit::Zero});
        r.add_coefficient(Coefficient::Lr);
        r.captured = false;
        r.capture_disabled_reason =
            "Newton-Schulz 迭代使用矩阵原语与形状分支，未进入捕获器的受限原语集";
        break;
    }
    return r;
}

// ── 帧内系数 ──────────────────────────────────────────────────────────────
// 每步都会变的值。未参与数学的字段保持中性（1 = 乘性恒等），由调用方按
// `UpdateRecipe::coefficient()` 判断是否真的存在该槽。
struct UpdateCoefficients
{
    Scalar lr = 0;
    Scalar inv_bias1 = 1;
    Scalar inv_bias2 = 1;
    Scalar decay = 1;
};

// 帧内系数的唯一推导点。
// committed_step = **将要提交**的步号（1 起；`state_step()` 之后的那一步）。
// 偏置修正必须用它而不是"已提交步号"：Adam 的第一步行用 t=1。
[[nodiscard]] inline UpdateCoefficients coefficients_for(const UpdateRecipe& recipe, Scalar lr,
                                                         std::uint64_t committed_step)
{
    UpdateCoefficients c{};
    c.lr = lr;
    if (recipe.step == StepRule::BiasCorrected)
    {
        const auto n = static_cast<Scalar>(committed_step);
        c.inv_bias1 = Scalar{1} / (Scalar{1} - std::pow(recipe.math.beta1, n));
        c.inv_bias2 = Scalar{1} / (Scalar{1} - std::pow(recipe.math.beta2, n));
    }
    if (recipe.decay == DecayRule::Decoupled) c.decay = Scalar{1} - lr * recipe.math.weight_decay;
    return c;
}

// 按声明枚举顺序读写系数（计划标量槽的顺序 = `recipe.coefficients` 的顺序）。
[[nodiscard]] inline Scalar coefficient_value(const UpdateCoefficients& c, Coefficient which)
{
    switch (which)
    {
    case Coefficient::Lr:
        return c.lr;
    case Coefficient::InvBias1:
        return c.inv_bias1;
    case Coefficient::InvBias2:
        return c.inv_bias2;
    case Coefficient::DecayFactor:
        return c.decay;
    }
    return 0;
}

inline void assign_coefficient(UpdateCoefficients& c, Coefficient which, Scalar value)
{
    switch (which)
    {
    case Coefficient::Lr:
        c.lr = value;
        break;
    case Coefficient::InvBias1:
        c.inv_bias1 = value;
        break;
    case Coefficient::InvBias2:
        c.inv_bias2 = value;
        break;
    case Coefficient::DecayFactor:
        c.decay = value;
        break;
    }
}

// ── 计划身份 ──────────────────────────────────────────────────────────────
[[nodiscard]] inline bool same_scalar_bits(Scalar a, Scalar b) noexcept
{ return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }

// 两个声明是否可以共用同一份编译计划。逐项比较：任何"会改变录制节点或常量"
// 的差异都必须重录，因此这里不做容差比较。
[[nodiscard]] inline bool same_update_plan(const UpdateRecipe& a, const UpdateRecipe& b) noexcept
{
    if (a.kind != b.kind || a.decay != b.decay || a.step != b.step || a.eps != b.eps ||
        a.captured != b.captured || a.vendor_kernel != b.vendor_kernel)
        return false;
    if (!same_scalar_bits(a.math.beta1, b.math.beta1) ||
        !same_scalar_bits(a.math.beta2, b.math.beta2) ||
        !same_scalar_bits(a.math.eps, b.math.eps) ||
        !same_scalar_bits(a.math.weight_decay, b.math.weight_decay) ||
        a.math.iterations != b.math.iterations || a.math.nesterov != b.math.nesterov)
        return false;
    const auto a_slots = a.slots(), b_slots = b.slots();
    const auto a_coeffs = a.coefficients(), b_coeffs = b.coefficients();
    if (a_slots.size() != b_slots.size() || a_coeffs.size() != b_coeffs.size()) return false;
    for (std::size_t i = 0; i < a_slots.size(); ++i)
    {
        const auto& x = a_slots[i];
        const auto& y = b_slots[i];
        if (x.role != y.role || x.precision != y.precision || x.shape != y.shape ||
            x.init != y.init)
            return false;
    }
    for (std::size_t i = 0; i < a_coeffs.size(); ++i)
        if (a_coeffs[i] != b_coeffs[i]) return false;
    return true;
}

// 诊断一行（错误消息用；不含形状——形状属于参数，不属于配方）。
[[nodiscard]] inline std::string describe_recipe(const UpdateRecipe& r)
{
    const auto slots = r.slots();
    const auto coefficients = r.coefficients();
    std::string s(optimizer_kind_name(r.kind));
    s += "[slots=";
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        if (i) s += ',';
        s += state_role_name(slots[i].role);
        s += ':';
        s += precision_name(slots[i].precision);
    }
    if (slots.empty()) s += "-";
    s += "; coeffs=";
    for (std::size_t i = 0; i < coefficients.size(); ++i)
    {
        if (i) s += ',';
        s += coefficient_name(coefficients[i]);
    }
    s += r.step == StepRule::BiasCorrected ? "; bias-corrected" : "; step-free";
    s += r.decay == DecayRule::Decoupled ? "; decay=decoupled" : "; decay=none";
    if (r.eps == EpsPlacement::OutsideSqrt) s += "; eps=outside-sqrt";
    if (!r.vendor_kernel.empty())
    {
        s += "; kernel=";
        s += r.vendor_kernel;
    }
    if (!r.captured)
    {
        s += "; captured=no";
        if (!r.capture_disabled_reason.empty())
        {
            s += '(';
            s += r.capture_disabled_reason;
            s += ')';
        }
    }
    return s;
}

} // namespace nn
