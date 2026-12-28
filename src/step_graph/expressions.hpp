#pragma once

#include "references.hpp"
#include <array>
#include <cstddef>
#include <span>
#include <vector>
import nn.layer;

namespace g0
{
inline nn::Tensor signal(nn::ComputeEngine& engine, std::size_t rows, std::size_t cols,
                         std::size_t offset)
{
    std::vector<float> data(rows * cols);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = (static_cast<int>((i * 19 + i / 11 + offset) % 113) - 56) / 64.f;
    return EX_UNWRAP(nn::upload_span(engine, rows, cols, nn::Precision::F32, data));
}

// Existing dense projection and sparse loss. With a second consumer the original
// logits must survive. Compare both paths on the exact same input and weights.
inline void projection(nn::ComputeEngine& engine, References& refs)
{
    constexpr std::size_t hidden = 7, vocab = 37, positions = 34;
    nn::Model model(engine);
    EX_UNWRAP(model.add<nn::Linear>(hidden, vocab));
    initialize(model);
    auto x = signal(engine, hidden, positions, 17);
    refs.tensor("head.x", x);
    refs.tensor("head.w", model.parameters().front().get());
    std::vector<std::size_t> labels;
    std::vector<float> mask;
    for (std::size_t i = 0; i < positions; ++i)
    {
        labels.push_back((11 * i + 3) % vocab);
        mask.push_back(i % 7 ? 1.f : 0.f);
    }
    const std::vector<float> targets(labels.begin(), labels.end());
    refs.save("head.labels", 1, positions, targets);
    refs.save("head.mask", 1, positions, mask);

    const auto logits = EX_UNWRAP(model.forward(x));
    refs.tensor("head.logits", logits);
    nn::CrossEntropyLoss ce;
    std::size_t count = 0;
    auto sum = EX_UNWRAP(ce.forward_sparse_sum(engine, logits, labels, mask, vocab, count));
    auto grad = EX_UNWRAP(ce.backward());
    EX_UNWRAP(count == positions - 5 && !grad.same_storage(logits));
    refs.tensor("head.retained", logits);
    refs.scalar("head.loss", -EX_UNWRAP(nn::download_vector(engine, sum)).front() / count);
    auto dx = EX_UNWRAP(model.backward(grad));
    refs.tensor("head.dx", dx);
    refs.tensor("head.dw", model.param_gradients().front().get());
    refs.tensor("head.dlogits", grad);

    auto alias = EX_UNWRAP(model.forward(x));
    auto reused =
        EX_UNWRAP(ce.forward_sparse_sum(engine, alias, labels, mask, vocab, count, &alias));
    auto inplace = EX_UNWRAP(ce.backward());
    EX_UNWRAP(inplace.same_storage(alias));
    EX_UNWRAP(EX_UNWRAP(nn::download_vector(engine, grad)) ==
              EX_UNWRAP(nn::download_vector(engine, inplace)));
    EX_UNWRAP(EX_UNWRAP(nn::download_vector(engine, sum)) ==
              EX_UNWRAP(nn::download_vector(engine, reused)));
}

// Route independent Q, K, V through disjoint input channels of the real causal
// layer. Each projection embeds four channels into a 12-wide head, padding with
// zeroes. The three blocks of dInput are exactly dQ, dK and dV for those channels.
inline void attention(nn::ComputeEngine& engine, References& refs)
{
    constexpr std::size_t d = 4, width = 3 * d, seq = 33, batch = 2;
    nn::Model model(engine);
    EX_UNWRAP(model.add<nn::CausalSelfAttention>(width, 1, seq, seq));
    const auto params = model.parameters();
    EX_UNWRAP(params.size() == 8);
    for (std::size_t block = 0; block < 4; ++block)
    {
        std::vector<float> w(width * width);
        for (std::size_t i = 0; i < (block == 3 ? width : d); ++i)
            w[i * width + i + (block == 3 ? 0 : d * block)] = 1;
        EX_UNWRAP(engine.write(params[2 * block].get(), std::span(w)));
        EX_UNWRAP(engine.zero(params[2 * block + 1].get()));
    }
    auto x = signal(engine, width, batch * seq, 23);
    auto dy = signal(engine, width, batch * seq, 51);
    auto y = EX_UNWRAP(model.forward(x));
    auto dx = EX_UNWRAP(model.backward(dy));
    refs.tensor("attention.qkv", x);
    refs.tensor("attention.dy", dy);
    refs.tensor("attention.y", y);
    refs.tensor("attention.dqkv", dx);
}
} // namespace g0
