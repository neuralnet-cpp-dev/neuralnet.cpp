#pragma once

// Scoped, first-order reverse mode over immutable F32 tensor bindings.
// Reuse a Value for every use of a shared parameter. No global recording state.
//
// 实现 = `TensorGraph`（结构 + 唯一发射口 + 唯一解释器 + 一次性求导）。本类只保留
// 对外契约：一次前向记录、随请求求导、损失与均值的边界。求导每次从记录的**前缀**
// 冻结一张结构图再建导数程序，所以"前向之后继续发射"仍被允许（损失可能被多次请求），
// 而"重复求导"不会重算前向（`emissions()` 不变、`derivations()` 递增）。
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "compute_loss.hpp"
#include "tensor_graph.hpp"

namespace nn
{
class TensorTape
{
public:
    class Value
    {
        friend class TensorTape;
        TensorGraph::Value graph_;
        Tensor tensor_;

        Value(TensorGraph::Value graph, Tensor tensor) : graph_(graph), tensor_(std::move(tensor))
        {
        }

    public:
        Value() = default;
        [[nodiscard]] const Tensor& tensor() const noexcept { return tensor_; }
    };

    struct Objective
    {
        Tensor mean;
        std::size_t units;
        std::vector<Tensor> gradients; // in the requested order
    };

    // The engine must outlive this tape. Inputs and saved outputs are shared
    // tensor handles. Finish differentiation before any in-place parameter update.
    explicit TensorTape(ComputeEngine& engine) : engine_(engine), recorder_(engine) {}
    TensorTape(const TensorTape&) = delete;
    TensorTape& operator=(const TensorTape&) = delete;

    [[nodiscard]] exstl::Result<Value> input(const Tensor& x)
    {
        EX_TRY(graph, recorder_.input(x));
        return Value(*graph, x);
    }

    [[nodiscard]] exstl::Result<Value> matmul(const Value& a, const Value& b,
                                              bool transpose_a = false, bool transpose_b = false)
    {
        EX_TRY_CHECK(require_(a));
        EX_TRY_CHECK(require_(b));
        EX_TRY(y, recorder_.matmul(a.graph_, b.graph_, transpose_a, transpose_b));
        return Value(*y, recorder_.tensor(*y));
    }

    [[nodiscard]] exstl::Result<Value> add(const Value& a, const Value& b)
    {
        EX_TRY_CHECK(require_(a));
        EX_TRY_CHECK(require_(b));
        EX_TRY(y, recorder_.add(a.graph_, b.graph_));
        return Value(*y, recorder_.tensor(*y));
    }

    [[nodiscard]] exstl::Result<Value> scale(const Value& x, Scalar factor)
    {
        EX_TRY_CHECK(require_(x));
        EX_TRY(y, recorder_.scale(x.graph_, factor));
        return Value(*y, recorder_.tensor(*y));
    }

    // 0-based indices. Replace entries above the diagonal by a constant.
    [[nodiscard]] exstl::Result<Value> lower_triangle(const Value& x, Scalar fill)
    {
        EX_TRY_CHECK(require_(x));
        EX_TRY(y, recorder_.lower_triangle(x.graph_, fill));
        return Value(*y, recorder_.tensor(*y));
    }

    [[nodiscard]] exstl::Result<Value> softmax_rows(const Value& x)
    {
        EX_TRY_CHECK(require_(x));
        EX_TRY(y, recorder_.softmax_rows(x.graph_));
        return Value(*y, recorder_.tensor(*y));
    }

    // 前端发射次数（每次 matmul/add/... 一次）与求导次数：前者在求导/重放时**不增长**。
    [[nodiscard]] std::size_t emissions() const noexcept { return recorder_.emissions(); }
    [[nodiscard]] std::size_t derivations() const noexcept
    { return static_cast<std::size_t>(recorder_.counters().derivations); }

    // Vector-Jacobian product for a general tensor output. Each reverse pass builds
    // a fresh derivative program from the recorded structure; out-of-place summation
    // protects shared seeds and activations.
    [[nodiscard]] exstl::Result<std::vector<Tensor>> vjp(const Value& output, const Tensor& seed,
                                                         std::initializer_list<Value> wrt) const
    {
        if (!owns_(output)) EX_FAIL("TensorTape: invalid output or cotangent");
        for (const auto& x : wrt)
            if (!owns_(x)) EX_FAIL("TensorTape: invalid derivative target");

        // 只冻结到输出为止的前缀：之后的发射不影响这次求导。
        EX_TRY(snapshot, recorder_.snapshot(output.graph_.id() + 1));
        const std::shared_ptr<const TensorGraph>& graph = *snapshot;
        const auto count = graph->node_count();
        const auto values = recorder_.values();
        const auto epochs = recorder_.epochs();
        std::vector<Tensor> tensors(values.begin(),
                                    values.begin() + static_cast<std::ptrdiff_t>(count));
        std::vector<std::uint64_t> stamps(epochs.begin(),
                                          epochs.begin() + static_cast<std::ptrdiff_t>(count));
        EX_TRY(run, TensorGraphRun::adopt(graph, std::move(tensors), std::move(stamps)));
        std::vector<TensorGraph::Value> targets;
        targets.reserve(wrt.size());
        for (const auto& x : wrt)
            targets.push_back(x.graph_);
        EX_TRY(derivative, TensorGraphDerivative::build(*graph, output.graph_, targets));
        return derivative->run(engine_, *run, seed);
    }

    // The canonical loss node owns masking, stable reduction and the local VJP.
    // Preserve logits for other consumers, including reverse paths through them.
    // 正损失只经 `LossObjective::mean_tensor`（唯一符号边界），Tape 不再自己乘 −1/units。
    [[nodiscard]] exstl::Result<Objective>
    sparse_cross_entropy(const Value& logits, std::span<const std::size_t> labels,
                         std::span<const Scalar> mask, std::initializer_list<Value> wrt) const
    {
        if (!owns_(logits)) EX_FAIL("TensorTape: foreign logits");
        CrossEntropyLoss loss;
        std::size_t units = 0;
        EX_TRY_CHECK(loss.forward_sparse_sum(engine_, logits.tensor_, labels, mask,
                                             logits.tensor_.rows(), units));
        EX_TRY(seed, loss.backward());
        EX_TRY(grads, vjp(logits, *seed, wrt));
        EX_TRY(mean, loss.objective().mean_tensor(engine_));
        return Objective{std::move(*mean), units, std::move(*grads)};
    }

    // 第二种损失（MSE）：与 CE 同一张声明/单位/符号票，单位 = 元素数。
    [[nodiscard]] exstl::Result<Objective> squared_error(const Value& pred, const Tensor& target,
                                                         std::initializer_list<Value> wrt) const
    {
        if (!owns_(pred)) EX_FAIL("TensorTape: foreign prediction");
        MSELoss loss;
        EX_TRY(objective, loss.forward_sum(engine_, pred.tensor_, target));
        EX_TRY(seed, loss.backward());
        EX_TRY(grads, vjp(pred, *seed, wrt));
        EX_TRY(mean, objective->mean_tensor(engine_));
        return Objective{std::move(*mean), objective->units(), std::move(*grads)};
    }

private:
    [[nodiscard]] bool owns_(const Value& v) const noexcept
    { return recorder_.owns(v.graph_) && v.tensor_.valid(); }
    [[nodiscard]] exstl::Result<void> require_(const Value& v) const
    {
        if (!owns_(v)) EX_FAIL("TensorTape: value belongs to another tape");
        return {};
    }

    ComputeEngine& engine_;
    TensorGraphRecorder recorder_;
};
} // namespace nn
