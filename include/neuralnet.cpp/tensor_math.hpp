#pragma once

#include "compute_engine.hpp"
#include "expr_dsl.hpp"

namespace nn::detail
{
// Stable row softmax and its pullback share the same precision and row domain.
// The expression backend fuses the reduction views with the pointwise output.
[[nodiscard]] inline exstl::Result<Tensor> softmax_rows(ComputeEngine& engine, const Tensor& input,
                                                        Precision precision)
{
    return dsl::compute(
        engine,
        dsl::exp(dsl::leaf(input) - dsl::row_reduce_max(input)) /
            dsl::row_reduce_sum(dsl::exp(dsl::leaf(input) - dsl::row_reduce_max(input))),
        precision);
}

[[nodiscard]] inline exstl::Result<Tensor> softmax_rows_vjp(ComputeEngine& engine,
                                                            const Tensor& output,
                                                            const Tensor& grad_output,
                                                            Precision precision)
{
    return dsl::compute(engine,
                        dsl::leaf(output) *
                            (dsl::leaf(grad_output) -
                             dsl::row_reduce_sum(dsl::leaf(output) * dsl::leaf(grad_output))),
                        precision);
}
} // namespace nn::detail
