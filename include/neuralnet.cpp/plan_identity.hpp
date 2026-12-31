// SPDX-License-Identifier: MIT
#pragma once

// ── plan_identity.hpp — 计划身份（结构身份，不是名字+形状）──────────────────
//
// 录制的计划只对**结构相同**的模型成立：计划里烘死了算子序列、视图、常量、
// 精度模式与参数槽顺序。此前 `TrainingProgram` 只比层名 + 形状，于是"同名同形
// 但数学不同"的自定义层会被误绑定到别人的计划上，且绑定后不会报错（计划执行
// 的是录制时的数学，不是 live 层的代码）。
//
// 本头把判定收敛成**一个**结构摘要，捕获与绑定两侧用同一个函数取值：
//   · 层的**动态类型**（同一进程内稳定；不同类的同名层必然不同）；
//   · 层名（`layer_name()`，诊断/序列化口径）；
//   · 层的**结构令牌**（`Layer::structure_token()`，默认 0；形状与类型看不出的
//     数学声明——如声明式前向的函数体——由层自己给出）；
//   · 精度四槽与"是否保留训练激活"；
//   · 每个参数的形状与存储精度（有序，与 `parameters()` 同序）。
//
// **刻意排除**：参数值、数据地址/设备、槽编号、随机状态——它们每步都在变，
// 与"这份计划能不能执行"无关。身份只在本进程内比较（`typeid` 名与令牌编号
// 都不跨编译器/跨进程稳定），计划也从不落盘。
// ─────────────────────────────────────────────────────────────────────────

#include "compute_layer_base.hpp"
#include "model_spec.hpp"
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <typeinfo>
#include <vector>

namespace nn
{
// 一个参数槽的结构（形状 + 存储精度）：形状按 (rows, cols) 比，不能只比元素数。
struct ParameterSlotStructure
{
    std::size_t rows = 0;
    std::size_t cols = 0;
    Precision precision = Precision::F32;

    [[nodiscard]] bool same_as(const ParameterSlotStructure& other) const noexcept
    { return rows == other.rows && cols == other.cols && precision == other.precision; }
};

struct LayerStructure
{
    std::string_view type;      // 动态类型名（同进程内稳定）
    std::string_view name;      // layer_name()
    std::size_t token = 0;      // 层自报的结构令牌（0 = 未声明）
    PrecisionProfile precision{};
    bool retains = false;
    std::vector<ParameterSlotStructure> slots;

    [[nodiscard]] bool same_as(const LayerStructure& other) const noexcept
    {
        if (type != other.type || name != other.name || token != other.token ||
            retains != other.retains || precision.param != other.precision.param ||
            precision.compute != other.precision.compute ||
            precision.stable != other.precision.stable ||
            precision.optimizer != other.precision.optimizer || slots.size() != other.slots.size())
            return false;
        for (std::size_t i = 0; i < slots.size(); ++i)
            if (!slots[i].same_as(other.slots[i])) return false;
        return true;
    }

    [[nodiscard]] std::string describe() const
    {
        std::string text(type);
        text += "（layer_name=";
        text += name;
        text += "，token=";
        text += std::to_string(token);
        text += "，参数 ";
        text += std::to_string(slots.size());
        text += " 个，精度 ";
        text += precision_name(precision.param);
        text += "/";
        text += precision_name(precision.compute);
        text += "/";
        text += precision_name(precision.stable);
        text += "/";
        text += precision_name(precision.optimizer);
        text += retains ? "，保留激活" : "，不保留激活";
        text += "）";
        return text;
    }

private:
    [[nodiscard]] static std::string_view precision_name(Precision p) noexcept
    {
        if (p == Precision::F32) return "f32";
        if (p == Precision::F16) return "f16";
        if (p == Precision::T1_58) return "t1_58";
        return "other";
    }
};

// 模型级结构：层序列 +（可选的）架构规格 + 输入/文档几何。
struct ModelStructure
{
    std::optional<ModelSpec> spec;
    std::vector<LayerStructure> layers;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t documents = 0;

    [[nodiscard]] bool same_as(const ModelStructure& other) const noexcept
    {
        if (rows != other.rows || cols != other.cols || documents != other.documents) return false;
        if (spec.has_value() != other.spec.has_value()) return false;
        if (spec && !spec_matches(*spec, *other.spec)) return false;
        if (layers.size() != other.layers.size()) return false;
        for (std::size_t i = 0; i < layers.size(); ++i)
            if (!layers[i].same_as(other.layers[i])) return false;
        return true;
    }

    // 第一处差异的人读描述（`index` = 层下标；空串 = 只有几何或规格不同）。
    [[nodiscard]] std::string describe() const;
};

[[nodiscard]] inline LayerStructure layer_structure(Layer& layer)
{
    LayerStructure structure;
    structure.type = typeid(layer).name();
    structure.name = layer.layer_name();
    structure.token = layer.structure_token();
    structure.precision = layer.precision_profile();
    structure.retains = layer.retains_training_activations();
    for (auto param : layer.parameters())
    {
        auto& t = param.get();
        structure.slots.push_back({t.rows(), t.cols(), t.precision()});
    }
    return structure;
}

[[nodiscard]] inline ModelStructure model_structure(Model& model, std::size_t rows,
                                                    std::size_t cols, std::size_t documents)
{
    ModelStructure structure;
    structure.spec = model.spec();
    structure.rows = rows;
    structure.cols = cols;
    structure.documents = documents;
    structure.layers.reserve(model.num_layers());
    for (std::size_t i = 0; i < model.num_layers(); ++i)
        structure.layers.push_back(layer_structure(model.layer_at(i)));
    return structure;
}

inline std::string ModelStructure::describe() const
{
    std::string text = "（输入 " + std::to_string(rows) + "×" + std::to_string(cols) + "，文档 " +
                       std::to_string(documents) + "，层 " + std::to_string(layers.size()) + " 个";
    text += spec ? "，带架构规格" : "，无架构规格";
    text += "）";
    return text;
}

// 一处差异的定位：先找层，再按字段说清是哪一项（消息要能直接指认误绑定）。
[[nodiscard]] inline std::string describe_structure_mismatch(const ModelStructure& plan,
                                                             const ModelStructure& live)
{
    if (plan.rows != live.rows || plan.cols != live.cols || plan.documents != live.documents)
        return "几何不同：计划 " + plan.describe() + " vs 实际 " + live.describe();
    if (plan.spec.has_value() != live.spec.has_value())
        return "架构规格有无不同：" + plan.describe() + " vs " + live.describe();
    if (plan.spec && !spec_matches(*plan.spec, *live.spec))
        return "架构规格不同：" + plan.describe() + " vs " + live.describe();
    if (plan.layers.size() != live.layers.size())
        return "层数不同：计划 " + std::to_string(plan.layers.size()) + " vs 实际 " +
               std::to_string(live.layers.size());
    for (std::size_t i = 0; i < plan.layers.size(); ++i)
        if (!plan.layers[i].same_as(live.layers[i]))
            return "第 " + std::to_string(i) + " 层结构不同：计划 " + plan.layers[i].describe() +
                   " vs 实际 " + live.layers[i].describe();
    return {};
}
} // namespace nn
