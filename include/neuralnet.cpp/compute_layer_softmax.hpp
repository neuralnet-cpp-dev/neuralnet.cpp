#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "compute_layer_base.hpp"
#include "compute_engine.hpp"
#include "compute_tensor.hpp"
#include "model_spec.hpp"
#include "tensor_math.hpp"

namespace nn
{

// ══════════════════════════════════════════════════════════════════════════
// Softmax — 按行 softmax（用于注意力权重）
//
// 算法（只在此处，不在 Engine/Shader），两次调用各为单个融合表达式：
//   forward:  out[r][c] = exp(x[r][c] - row_max[r]) / row_sum[r]
//             其中 row_max[r] = max_c x[r][c]，row_sum[r] = Σ_c exp(x[r][c]-row_max[r])
//   backward: grad_x[r][c] = out[r][c] * (grad_out[r][c] - row_dot[r])
//             其中 row_dot[r] = Σ_c out[r][c] * grad_out[r][c]
// 中间量（shifted/exp/row_max/row_sum）全部由融合 kernel 消解，不落显存。
// ══════════════════════════════════════════════════════════════════════════
class Softmax final : public Layer
{
private:
    Tensor output_cache_;

public:
    [[nodiscard]] const char* layer_name() const noexcept override { return "Softmax"; }

    Softmax() = default;

    void clear_cache() override { output_cache_ = Tensor{}; }

    // 供组合层（AttentionBase）读取/复用 softmax 输出，避免重复存一份
    Tensor& output_cache() { return output_cache_; }

    std::vector<TensorRef> activation_cache() override
    {
        std::vector<TensorRef> r;
        if (output_cache_.valid()) r.emplace_back(output_cache_);
        return r;
    }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        auto out = detail::softmax_rows(engine, input, p_.stable);
        EX_TRY_CHECK(out);
        if (checkpoint_mode_) return out;
        // 单缓冲：把结果移入 output_cache_（唯一持有者），返回共享同一 buffer
        output_cache_ = std::move(*out);
        return output_cache_;
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        return detail::softmax_rows_vjp(engine_ref(), output_cache_, grad_output, p_.stable);
    }
};

} // namespace nn
