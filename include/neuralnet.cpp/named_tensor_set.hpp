#pragma once

// ── named_tensor_set.hpp — 有序具名张量集合与梯度包 ──────────────────────
//
// NamedTensorSet 在构造期完成 schema 对齐：字段必须按 schema 顺序给出；
// 必需字段缺失、未知字段、重名、形状/精度/设备不符均返回 Result。因此训练
// 热路径通过 FieldHandle 直接按下标读取。
// ─────────────────────────────────────────────────────────────────────────

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "compute_tensor.hpp"
#include "tensor_schema.hpp"

namespace nn
{

struct NamedTensor
{
    std::string name;
    Tensor value;
};

class NamedTensorSet
{
private:
    TensorSchema schema_;
    std::vector<Tensor> values_;

    NamedTensorSet(TensorSchema schema, std::vector<Tensor> values)
        : schema_(std::move(schema)), values_(std::move(values))
    {
    }

    [[nodiscard]] exstl::Result<Tensor*> value_(const FieldHandle& handle)
    {
        EX_TRY_CHECK(schema_.validate(handle));
        return values_[handle.index].valid() ? &values_[handle.index] : nullptr;
    }

    [[nodiscard]] exstl::Result<const Tensor*> value_(const FieldHandle& handle) const
    {
        EX_TRY_CHECK(schema_.validate(handle));
        return values_[handle.index].valid() ? &values_[handle.index] : nullptr;
    }

    [[nodiscard]] static exstl::Result<void> validate_value_(const TensorFieldSpec& field,
                                                      const Tensor& value)
    {
        if (!value.valid()) EX_FAIL("NamedTensorSet: 字段 '" + field.name + "' 是无效张量");
        if (!field.shape.accepts(value.rows(), value.cols()))
            EX_FAIL("NamedTensorSet: 字段 '" + field.name + "' 形状不匹配（期望 " +
                    field.shape.to_string() + "，实际 " + value.shape_str() + "）");
        if (field.precision && *field.precision != value.precision())
            EX_FAIL("NamedTensorSet: 字段 '" + field.name + "' 精度不匹配（期望 " +
                    precision_name(*field.precision) + "，实际 " +
                    precision_name(value.precision()) + "）");
        if (field.placement != TensorPlacement::Any)
        {
            const TensorPlacement actual =
                value.device() == Device::CPU ? TensorPlacement::CPU : TensorPlacement::GPU;
            if (field.placement != actual)
                EX_FAIL("NamedTensorSet: 字段 '" + field.name + "' 设备不匹配（期望 " +
                        tensor_placement_name(field.placement) + "，实际 " +
                        tensor_placement_name(actual) + "）");
        }
        return {};
    }

public:
    NamedTensorSet() = default;
    NamedTensorSet(const NamedTensorSet&) = delete;
    NamedTensorSet& operator=(const NamedTensorSet&) = delete;
    NamedTensorSet(NamedTensorSet&&) noexcept = default;
    NamedTensorSet& operator=(NamedTensorSet&&) noexcept = default;
    ~NamedTensorSet() = default;

    [[nodiscard]] static exstl::Result<NamedTensorSet> create(TensorSchema schema,
                                                       std::vector<NamedTensor> tensors)
    {
        if (!schema.valid()) EX_FAIL("NamedTensorSet::create: schema 未初始化");

        std::vector<Tensor> ordered(schema.size());
        std::vector<bool> seen(schema.size(), false);
        std::size_t matched = 0;

        for (const NamedTensor& nt : tensors)
        {
            auto h_r = schema.optional_field(nt.name);
            EX_TRY_CHECK(h_r);
            if (!h_r->valid())
                EX_FAIL("NamedTensorSet::create: schema '" + schema.name() + "' 不认识字段 '" +
                        nt.name + "'");
            if (seen[h_r->index])
                EX_FAIL("NamedTensorSet::create: 字段 '" + nt.name + "' 重复出现");
            seen[h_r->index] = true;
            EX_TRY_CHECK(validate_value_(schema.fields()[h_r->index], nt.value));
            ordered[h_r->index] = nt.value;
            ++matched;
        }

        for (std::size_t i = 0; i < schema.size(); ++i)
        {
            if (!seen[i] && schema.fields()[i].required)
                EX_FAIL("NamedTensorSet::create: schema '" + schema.name() + "' 缺少必需字段 '" +
                        schema.fields()[i].name + "'");
        }
        if (tensors.size() != matched) EX_FAIL("NamedTensorSet::create: 输入字段计数不一致");

        return NamedTensorSet(std::move(schema), std::move(ordered));
    }

    [[nodiscard]] const TensorSchema& schema() const noexcept { return schema_; }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }

    [[nodiscard]] exstl::Result<FieldHandle> field(std::string_view name) const
    { return schema_.field(name); }

    [[nodiscard]] exstl::Result<FieldHandle> optional_field(std::string_view name) const
    { return schema_.optional_field(name); }

    // ── 取字段（两种语义，别混用）─────────────────────────────────────
    // require：**句柄/名称必须成立**（schema 认识该字段且句柄指纹/下标有效），
    //   失败走错误通道。成功时**仍可能返回 nullptr**：该字段是 optional 且本次
    //   未填充（如某输出端口本步无梯度——`TrainingSession` 的梯度缩放就依赖这个
    //   语义跳过该端口）。所以 "require 成功" ≠ "拿到非空张量"，解引用前必须判空。
    // find：静默查询口，"schema 不认识 / 句柄失效 / 字段无值"一律返回 nullptr，
    //   没有错误通道，供热路径与诊断用。
    [[nodiscard]] exstl::Result<Tensor*> require(const FieldHandle& handle) { return value_(handle); }

    [[nodiscard]] exstl::Result<const Tensor*> require(const FieldHandle& handle) const
    { return value_(handle); }

    // setup 期便捷入口；热路径请先缓存 FieldHandle。
    [[nodiscard]] exstl::Result<const Tensor*> require(std::string_view name) const
    {
        EX_TRY(h, schema_.field(name));
        return require(*h);
    }

    [[nodiscard]] const Tensor* find(const FieldHandle& handle) const noexcept
    {
        if (!handle.valid() || handle.schema_fingerprint != schema_.fingerprint() ||
            handle.index >= values_.size())
            return nullptr;
        return values_[handle.index].valid() ? &values_[handle.index] : nullptr;
    }

    [[nodiscard]] const Tensor* find(std::string_view name) const noexcept
    {
        for (std::size_t i = 0; i < schema_.size(); ++i)
            if (schema_.fields()[i].name == name) return values_[i].valid() ? &values_[i] : nullptr;
        return nullptr;
    }

    [[nodiscard]] Tensor* find(const FieldHandle& handle) noexcept
    { return const_cast<Tensor*>(static_cast<const NamedTensorSet*>(this)->find(handle)); }
};

// 梯度与输出端口共享同一 schema；类型独立，避免把推理值误当梯度传入。
class GradientBundle
{
private:
    NamedTensorSet values_;

    explicit GradientBundle(NamedTensorSet values) : values_(std::move(values)) {}

public:
    GradientBundle() = default;
    GradientBundle(const GradientBundle&) = delete;
    GradientBundle& operator=(const GradientBundle&) = delete;
    GradientBundle(GradientBundle&&) noexcept = default;
    GradientBundle& operator=(GradientBundle&&) noexcept = default;
    ~GradientBundle() = default;

    [[nodiscard]] static exstl::Result<GradientBundle> create(TensorSchema schema,
                                                       std::vector<NamedTensor> gradients)
    {
        EX_TRY(values, NamedTensorSet::create(std::move(schema), std::move(gradients)));
        return GradientBundle(std::move(*values));
    }

    [[nodiscard]] const TensorSchema& schema() const noexcept { return values_.schema(); }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
    [[nodiscard]] exstl::Result<FieldHandle> field(std::string_view name) const
    { return values_.field(name); }
    [[nodiscard]] exstl::Result<const Tensor*> require(const FieldHandle& handle) const
    { return values_.require(handle); }
    [[nodiscard]] exstl::Result<Tensor*> require(const FieldHandle& handle)
    { return values_.require(handle); }
    [[nodiscard]] const Tensor* find(const FieldHandle& handle) const noexcept
    { return values_.find(handle); }
};

} // namespace nn
