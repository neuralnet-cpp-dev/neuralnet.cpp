#pragma once

// Scoped, first-order reverse mode over immutable F32 tensor bindings.
// Reuse a Value for every use of a shared parameter. No global recording state.
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "compute_loss.hpp"
#include "tensor_math.hpp"

namespace nn
{
class TensorTape
{
    struct Identity
    {
    };

public:
    class Value
    {
        friend class TensorTape;
        std::shared_ptr<const Identity> owner_;
        std::size_t id_;
        Tensor tensor_;

        Value(std::shared_ptr<const Identity> owner, std::size_t id, Tensor tensor)
            : owner_(std::move(owner)), id_(id), tensor_(std::move(tensor))
        {
        }

    public:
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
    explicit TensorTape(ComputeEngine& engine) : engine_(engine) {}
    TensorTape(const TensorTape&) = delete;
    TensorTape& operator=(const TensorTape&) = delete;

    [[nodiscard]] exstl::Result<Value> input(const Tensor& x)
    {
        if (!compatible_(x)) EX_FAIL("TensorTape: expected a nonempty F32 input on this device");
        return record_(x, Op::Input);
    }

    [[nodiscard]] exstl::Result<Value> matmul(const Value& a, const Value& b,
                                              bool transpose_a = false, bool transpose_b = false)
    {
        if (!owns_(a) || !owns_(b)) EX_FAIL("TensorTape: foreign operand");
        if ((transpose_a ? a.tensor_.rows() : a.tensor_.cols()) !=
            (transpose_b ? b.tensor_.cols() : b.tensor_.rows()))
            EX_FAIL("TensorTape: incompatible contraction axes");
        EX_TRY(y, engine_.matmul(a.tensor_, b.tensor_, transpose_a, transpose_b));
        return record_(std::move(*y), Op::Matmul, a.id_, b.id_, transpose_a, transpose_b);
    }

    [[nodiscard]] exstl::Result<Value> add(const Value& a, const Value& b)
    {
        if (!owns_(a) || !owns_(b) || a.tensor_.rows() != b.tensor_.rows() ||
            a.tensor_.cols() != b.tensor_.cols())
            EX_FAIL("TensorTape: addition requires equal shapes on one tape");
        EX_TRY(y, sum_(a.tensor_, b.tensor_));
        return record_(std::move(*y), Op::Add, a.id_, b.id_);
    }

    [[nodiscard]] exstl::Result<Value> scale(const Value& x, Scalar factor)
    {
        if (!owns_(x) || !std::isfinite(factor)) EX_FAIL("TensorTape: invalid scalar product");
        EX_TRY(y, scale_(x.tensor_, factor));
        return record_(std::move(*y), Op::Scale, x.id_, 0, false, false, factor);
    }

    // 0-based indices. Replace entries above the diagonal by a constant.
    [[nodiscard]] exstl::Result<Value> lower_triangle(const Value& x, Scalar fill)
    {
        if (!owns_(x) || std::isnan(fill)) EX_FAIL("TensorTape: invalid triangular fill");
        EX_TRY(y, triangle_(x.tensor_, fill));
        return record_(std::move(*y), Op::Triangle, x.id_);
    }

    [[nodiscard]] exstl::Result<Value> softmax_rows(const Value& x)
    {
        if (!owns_(x)) EX_FAIL("TensorTape: foreign softmax operand");
        EX_TRY(y, detail::softmax_rows(engine_, x.tensor_, Precision::F32));
        return record_(std::move(*y), Op::SoftmaxRows, x.id_);
    }

    // Vector-Jacobian product for a general tensor output. Each reverse pass has
    // fresh adjoints. Out-of-place summation protects shared seeds and activations.
    [[nodiscard]] exstl::Result<std::vector<Tensor>> vjp(const Value& output, const Tensor& seed,
                                                         std::initializer_list<Value> wrt) const
    {
        if (!owns_(output) || !compatible_(seed) || output.tensor_.rows() != seed.rows() ||
            output.tensor_.cols() != seed.cols())
            EX_FAIL("TensorTape: invalid output or cotangent");
        for (const auto& x : wrt)
            if (!owns_(x) || x.id_ > output.id_) EX_FAIL("TensorTape: invalid derivative target");

        // Mark only paths from requested values. The reverse traversal below
        // intersects these paths with the ancestors of the selected output.
        std::vector<bool> requested(output.id_ + 1);
        for (const auto& x : wrt)
            requested[x.id_] = true;
        auto needed = requested;
        for (std::size_t i = 0; i <= output.id_; ++i)
        {
            const auto& n = nodes_[i];
            if (n.op == Op::Input) continue;
            needed[i] = needed[i] || needed[n.a] ||
                        ((n.op == Op::Add || n.op == Op::Matmul) && needed[n.b]);
        }
        if (!needed.back()) EX_FAIL("TensorTape: no connected derivative targets");
        std::vector<Tensor> adj(output.id_ + 1);
        adj.back() = seed;
        auto contribute = [&](std::size_t id, const Tensor& term) -> exstl::Result<void>
        {
            if (!adj[id].valid()) adj[id] = term;
            else
            {
                EX_TRY(merged, sum_(adj[id], term));
                adj[id] = std::move(*merged);
            }
            return {};
        };
        for (std::size_t i = adj.size(); i-- > 0;)
        {
            const auto& g = adj[i];
            if (!g.valid()) continue;
            const auto& n = nodes_[i];

            switch (n.op)
            {
            case Op::Input:
                break;
            case Op::Add:
                if (needed[n.a]) EX_TRY_CHECK(contribute(n.a, g));
                if (needed[n.b]) EX_TRY_CHECK(contribute(n.b, g));
                break;
            case Op::Scale:
            {
                if (!needed[n.a]) break;
                EX_TRY(dx, scale_(g, n.factor));
                EX_TRY_CHECK(contribute(n.a, *dx));
                break;
            }
            case Op::Triangle:
            {
                if (!needed[n.a]) break;
                EX_TRY(dx, triangle_(g, 0));
                EX_TRY_CHECK(contribute(n.a, *dx));
                break;
            }
            case Op::SoftmaxRows:
            {
                if (!needed[n.a]) break;
                EX_TRY(dx, detail::softmax_rows_vjp(engine_, n.value, g, Precision::F32));
                EX_TRY_CHECK(contribute(n.a, *dx));
                break;
            }
            case Op::Matmul:
            {
                const auto& a = nodes_[n.a].value;
                const auto& b = nodes_[n.b].value;
                // d(op(A)) = G op(B)^T, d(op(B)) = op(A)^T G.
                // Transpose each result back into the original binding layout.
                if (needed[n.a])
                {
                    EX_TRY(da, n.ta ? engine_.matmul(b, g, n.tb, true)
                                    : engine_.matmul(g, b, false, !n.tb));
                    EX_TRY_CHECK(contribute(n.a, *da));
                }
                if (needed[n.b])
                {
                    EX_TRY(db, n.tb ? engine_.matmul(g, a, true, n.ta)
                                    : engine_.matmul(a, g, !n.ta, false));
                    EX_TRY_CHECK(contribute(n.b, *db));
                }
                break;
            }
            }
            if (!requested[i]) adj[i] = {};
        }
        std::vector<Tensor> result;
        for (const auto& x : wrt)
        {
            if (!adj[x.id_].valid()) EX_FAIL("TensorTape: disconnected derivative target");
            result.push_back(adj[x.id_]);
        }
        return result;
    }

    // The existing loss owns masking, stable reduction and the local VJP.
    // Preserve logits for other consumers, including reverse paths through them.
    [[nodiscard]] exstl::Result<Objective>
    sparse_cross_entropy(const Value& logits, std::span<const std::size_t> labels,
                         std::span<const Scalar> mask, std::initializer_list<Value> wrt) const
    {
        if (!owns_(logits)) EX_FAIL("TensorTape: foreign logits");
        CrossEntropyLoss loss;
        std::size_t valid = 0;
        EX_TRY(total, loss.forward_sparse_sum(engine_, logits.tensor_, labels, mask,
                                              logits.tensor_.rows(), valid));
        EX_TRY(seed, loss.backward());
        EX_TRY(grads, vjp(logits, *seed, wrt));
        const Scalar factor = valid ? -Scalar{1} / static_cast<Scalar>(valid) : Scalar{0};
        EX_TRY(mean, scale_(*total, factor));
        return Objective{std::move(*mean), valid, std::move(*grads)};
    }

private:
    enum class Op
    {
        Input,
        Matmul,
        Add,
        Scale,
        Triangle,
        SoftmaxRows
    };
    struct Node
    {
        Tensor value;
        Op op;
        std::size_t a, b;
        bool ta, tb;
        Scalar factor = 1;
    };

    bool compatible_(const Tensor& t) const
    {
        return t.valid() && t.rows() && t.cols() && t.precision() == Precision::F32 &&
               t.device() == engine_.device();
    }
    bool owns_(const Value& v) const { return v.owner_ == identity_ && v.tensor_.valid(); }

    Value record_(Tensor t, Op op, std::size_t a = 0, std::size_t b = 0, bool ta = false,
                  bool tb = false, Scalar factor = 1)
    {
        nodes_.push_back({t, op, a, b, ta, tb, factor});
        return Value(identity_, nodes_.size() - 1, std::move(t));
    }
    exstl::Result<Tensor> sum_(const Tensor& a, const Tensor& b) const
    {
        return dsl::compute(engine_, dsl::leaf(a) + dsl::leaf(b), a.rows(), a.cols(),
                            Precision::F32);
    }

    exstl::Result<Tensor> scale_(const Tensor& x, Scalar factor) const
    {
        return dsl::compute(engine_, dsl::leaf(x) * dsl::rparam(factor), x.rows(), x.cols(),
                            Precision::F32);
    }
    exstl::Result<Tensor> triangle_(const Tensor& x, Scalar fill) const
    {
        return dsl::compute(engine_, dsl::select(dsl::col() > dsl::row(), fill, dsl::leaf(x)),
                            x.rows(), x.cols(), Precision::F32);
    }

    ComputeEngine& engine_;
    std::shared_ptr<const Identity> identity_ = std::make_shared<Identity>();
    std::vector<Node> nodes_;
};
} // namespace nn
