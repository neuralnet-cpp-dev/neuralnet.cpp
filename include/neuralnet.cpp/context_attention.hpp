#pragma once

#include "compute_position_encoding.hpp"
#include "model_spec.hpp"
#include "expr_dsl.hpp"

namespace nn
{
inline std::vector<Scalar> context_anchor_flags(const ContextPolicy& p, std::size_t seq)
{
    std::vector<Scalar> flags(seq);
    for (std::size_t j = 0; j < seq; ++j)
        flags[j] = p.stride && j % p.stride == 0 ? 1 : 0;
    return flags;
}
inline std::vector<Scalar> context_query_rows(std::size_t groups, std::size_t seq)
{
    std::vector<Scalar> rows(groups * seq);
    for (std::size_t r = 0; r < rows.size(); ++r)
        rows[r] = static_cast<Scalar>(r % seq);
    return rows;
}
inline std::vector<Scalar> context_anchor_batch(std::size_t groups, std::size_t seq,
                                                const ContextPolicy& p)
{
    auto flags = context_anchor_flags(p, seq);
    std::vector<Scalar> out;
    out.reserve(groups * seq);
    for (std::size_t i = 0; i < groups; ++i)
        out.insert(out.end(), flags.begin(), flags.end());
    return out;
}
inline std::vector<Scalar> context_anchor_rows(std::size_t groups, std::size_t seq,
                                               const ContextPolicy& p)
{ return context_anchor_batch(groups, seq, p); }

struct ContextDecodePlan
{
    ContextPolicy policy{};
    std::size_t capacity = 0;
    std::vector<std::size_t> slot;

    bool restricted(std::size_t seq) const { return policy.restricted(seq); }
    std::vector<std::size_t> visible_rows(std::size_t q) const
    {
        if (q >= slot.size()) return {};
        auto indices = policy.keys(q, q + 1);
        for (auto& k : indices)
            k = slot[k];
        return indices;
    }
};
inline ContextDecodePlan make_context_decode_plan(ContextPolicy p, std::size_t seq,
                                                  bool dense = false)
{
    ContextDecodePlan plan{p, dense ? seq : p.capacity(seq), {}};
    plan.slot.reserve(seq);
    for (std::size_t k = 0; k < seq; ++k)
        plan.slot.push_back(p.slot(k, seq, plan.capacity));
    return plan;
}
} // namespace nn

namespace nn::detail
{
// Projected Q/K/V use (BH*d, seq). Work tiles use (BH*tokens, d).
// Full supplies scaled Q. RLA supplies nonnegative Q/K after RMSNorm and RoPE.
class ContextAttention
{
    ComputeEngine& e_;
    ContextPolicy policy_;
    std::size_t heads_, seq_, dk_;
    const PositionEncoder* bias_;
    std::span<const std::size_t> docs_;

    struct Tile
    { Tensor qi, ki, q, k, v, weights, mask, scores; };

    [[nodiscard]] exstl::Result<Tensor> transpose_heads(const Tensor& x, std::size_t groups) const
    {
        EX_TRY(t, e_.transpose(x));
        return e_.rearrange_3d(*t, x.cols(), groups, x.rows() / groups, false);
    }

    [[nodiscard]] exstl::Result<Tensor> normalize(const Tensor& raw, const Tensor& mask) const
    {
        if (!bias_)
        {
            EX_TRY(x, dsl::compute(e_, dsl::leaf(raw) * dsl::leaf(mask), Precision::F32));
            return dsl::compute(e_, dsl::leaf(*x) / (dsl::row_reduce_sum(*x) + Scalar{1e-4}),
                                Precision::F32);
        }
        EX_TRY(x, dsl::compute(e_, dsl::leaf(raw) + dsl::leaf(mask), Precision::F32));
        auto exp = dsl::exp(dsl::leaf(*x) - dsl::row_reduce_max(*x));
        return dsl::compute(e_, exp / dsl::row_reduce_sum(exp), Precision::F32);
    }

    [[nodiscard]] exstl::Result<Tile> tile(const Tensor& q, const Tensor& k, const Tensor& v,
                                           std::size_t begin, std::size_t end) const
    {
        const auto keys = policy_.keys(begin, end);
        const auto groups = q.rows() / seq_;
        const auto rows = groups * (end - begin);
        std::vector<Scalar> qi, ki, mask;
        qi.reserve(rows);
        ki.reserve(groups * keys.size());
        mask.reserve(rows * keys.size());
        for (std::size_t h = 0; h < groups; ++h)
        {
            const auto base = (h / heads_) * seq_;
            for (auto key : keys)
                ki.push_back(static_cast<Scalar>(h * seq_ + key));
            for (auto i = begin; i < end; ++i)
            {
                qi.push_back(static_cast<Scalar>(h * seq_ + i));
                for (auto j : keys)
                {
                    const bool keep = policy_.visible(i, j) &&
                                      (docs_.empty() || docs_[base + i] == docs_[base + j]);
                    if (!bias_) mask.push_back(keep ? 1 : 0);
                    else
                        mask.push_back(keep ? -bias_->score_slope(h % heads_) * Scalar(i - j)
                                            : -std::numeric_limits<Scalar>::infinity());
                }
            }
        }
        EX_TRY(qid, nn::upload_span(e_, qi.size(), 1, Precision::F32, qi));
        EX_TRY(kid, nn::upload_span(e_, ki.size(), 1, Precision::F32, ki));
        EX_TRY(m, nn::upload_span(e_, rows, keys.size(), Precision::F32, mask));
        EX_TRY(qt, e_.gather_rows(q, *qid));
        EX_TRY(kt, e_.gather_rows(k, *kid));
        EX_TRY(vt, e_.gather_rows(v, *kid));
        EX_TRY(raw, e_.batched_matmul(*qt, *kt, groups, false, true));
        EX_TRY(w, normalize(*raw, *m));
        return Tile{*qid, *kid, *qt, *kt, *vt, *w, *m, *raw};
    }

    [[nodiscard]] exstl::Result<Tensor> score_gradient(const Tile& t, const Tensor& dw) const
    {
        EX_TRY(centered, dsl::compute(e_,
                                      dsl::leaf(dw) -
                                          dsl::row_reduce_sum(dsl::leaf(t.weights) * dsl::leaf(dw)),
                                      Precision::F32));
        if (bias_)
            return dsl::compute(e_, dsl::leaf(t.weights) * dsl::leaf(*centered), Precision::F32);
        return dsl::compute(
            e_,
            dsl::leaf(t.mask) * dsl::leaf(*centered) /
                (dsl::row_reduce_sum(dsl::leaf(t.scores) * dsl::leaf(t.mask)) + Scalar{1e-4}),
            Precision::F32);
    }

    [[nodiscard]] exstl::Result<void> backward_tile(const Tile& t, const Tensor& dy,
                                                    std::size_t groups, Tensor& dq, Tensor& dk,
                                                    Tensor& dv) const
    {
        EX_TRY(g, e_.gather_rows(dy, t.qi));
        EX_TRY(dw, e_.batched_matmul(*g, t.v, groups, false, true));
        EX_TRY(ds, score_gradient(t, *dw));
        EX_TRY(gq, e_.batched_matmul(*ds, t.k, groups));
        EX_TRY(gk, e_.batched_matmul(*ds, t.q, groups, true, false));
        EX_TRY(gv, e_.batched_matmul(t.weights, *g, groups, true, false));
        EX_TRY(a, e_.scatter_add_rows(dq, t.qi, *gq));
        EX_TRY(b, e_.scatter_add_rows(dk, t.ki, *gk));
        return e_.scatter_add_rows(dv, t.ki, *gv);
    }

    [[nodiscard]] exstl::Result<Tensor> buffer(std::size_t groups) const
    { return e_.try_create_tensor(groups * seq_, dk_, Precision::F32, InitSpec::zero()); }

    [[nodiscard]] exstl::Result<Tensor> output(const Tensor& x, Precision p) const
    {
        if (x.precision() == p) return x;
        return e_.cast(x, p);
    }

    // Gather only the union of visible keys. Recompute weights on backward.
    static constexpr std::size_t tile_size = 32;

public:
    ContextAttention(ComputeEngine& e, ContextPolicy c, std::size_t heads, std::size_t seq,
                     std::size_t dk, const PositionEncoder* bias, std::span<const std::size_t> docs)
        : e_(e), policy_(c), heads_(heads), seq_(seq), dk_(dk), bias_(bias), docs_(docs)
    {
    }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& q, const Tensor& k,
                                                const Tensor& v) const
    {
        const auto groups = q.rows() / dk_;
        if (!docs_.empty() && docs_.size() != groups / heads_ * seq_)
            EX_FAIL("invalid context document ids");
        EX_TRY(qr, transpose_heads(q, groups));
        EX_TRY(kr, transpose_heads(k, groups));
        EX_TRY(vr, transpose_heads(v, groups));
        EX_TRY(y, buffer(groups));
        for (std::size_t i = 0; i < seq_; i += tile_size)
        {
            EX_TRY(t, tile(*qr, *kr, *vr, i, std::min(i + tile_size, seq_)));
            EX_TRY(o, e_.batched_matmul(t->weights, t->v, groups));
            EX_TRY(add, e_.scatter_add_rows(*y, t->qi, *o));
        }
        EX_TRY(out, output(*y, q.precision()));
        if (bias_) return *out;
        return transpose_heads(*out, groups);
    }

    [[nodiscard]] exstl::Result<void> backward(const Tensor& q, const Tensor& k, const Tensor& v,
                                               const Tensor& grad, Tensor& dq, Tensor& dk,
                                               Tensor& dv) const
    {
        const auto groups = q.rows() / dk_;
        if (!docs_.empty() && docs_.size() != groups / heads_ * seq_)
            EX_FAIL("invalid context document ids");
        EX_TRY(qr, transpose_heads(q, groups));
        EX_TRY(kr, transpose_heads(k, groups));
        EX_TRY(vr, transpose_heads(v, groups));
        EX_TRY(dy, transpose_heads(grad, groups));
        EX_TRY(a, buffer(groups));
        EX_TRY(b, buffer(groups));
        EX_TRY(c, buffer(groups));
        for (std::size_t i = 0; i < seq_; i += tile_size)
        {
            EX_TRY(t, tile(*qr, *kr, *vr, i, std::min(i + tile_size, seq_)));
            EX_TRY(r, backward_tile(*t, *dy, groups, *a, *b, *c));
        }
        EX_TRY(gq, transpose_heads(*a, groups));
        EX_TRY(gk, transpose_heads(*b, groups));
        EX_TRY(gv, transpose_heads(*c, groups));
        dq = std::move(*gq);
        dk = std::move(*gk);
        dv = std::move(*gv);
        return {};
    }

    // Full and RLA share the same ring layout for restricted contexts.
    [[nodiscard]] exstl::Result<Tensor> step(const Tensor& q, Tensor& kc, Tensor& vc,
                                             std::size_t pos, const Tensor* k, const Tensor* v,
                                             Scalar scale) const
    {
        if (pos >= seq_ || kc.rows() < policy_.capacity(seq_) || vc.rows() != kc.rows())
            EX_FAIL("invalid context cache");
        if (k)
        {
            const auto slot = policy_.slot(pos, seq_, kc.rows());
            EX_TRY(kt, e_.transpose(*k));
            EX_TRY(vt, e_.transpose(*v));
            EX_TRY(wk, e_.insert_rows(kc, slot, *kt));
            EX_TRY(wv, e_.insert_rows(vc, slot, *vt));
        }
        const auto keys = policy_.keys(pos, pos + 1);
        std::vector<Scalar> ids, mask;
        for (auto j : keys)
            ids.push_back(static_cast<Scalar>(policy_.slot(j, seq_, kc.rows())));
        for (std::size_t h = 0; h < heads_; ++h)
            for (auto j : keys)
                mask.push_back(bias_ ? -bias_->score_slope(h) * Scalar(pos - j) : 1);
        EX_TRY(idx, nn::upload_span(e_, ids.size(), 1, Precision::F32, ids));
        EX_TRY(m, nn::upload_span(e_, heads_, ids.size(), Precision::F32, mask));
        EX_TRY(keys_r, e_.gather_rows(kc, *idx));
        EX_TRY(vals_r, e_.gather_rows(vc, *idx));
        EX_TRY(kt, e_.transpose(*keys_r));
        EX_TRY(vt, e_.transpose(*vals_r));
        EX_TRY(raw, e_.batched_matmul(q, *kt, heads_, true, false, scale));
        EX_TRY(w, normalize(*raw, *m));
        EX_TRY(y, e_.batched_matmul(*vt, *w, heads_, false, true));
        return output(*y, q.precision());
    }
};
} // namespace nn::detail
