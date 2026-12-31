#pragma once

#include <exstl/error_macros.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>
import nn.core;
import nn.domain;
import nn.engine;
import nn.expr;
import nn.layer;
import nn.loss;
import nn.model;

namespace g0
{
// Each case owns the host layout, target representation and loss policy.
// The runner knows neither the model topology nor the meaning of a sample.
struct Batch
{
    nn::Matrix input;
    nn::Matrix target;
    std::vector<std::size_t> labels;
    std::vector<std::size_t> docs;
    std::vector<float> mask;
    std::size_t units = 0;
    float lr = 0;
};

class TrainingCase
{
public:
    virtual ~TrainingCase() = default;
    virtual exstl::Result<nn::Model> model(nn::ComputeEngine&) const = 0;
    virtual Batch batch(bool second) const = 0;
    virtual void check_replay(const nn::TrainingProgram&, nn::Model&, const Batch&,
                              const Batch&) const {}
    // One declaration per case: the loss returns the same ticket (numerator + units +
    // sign) the production paths carry, so the runner never learns the loss kind.
    virtual exstl::Result<nn::TrainingStepOutput>
    loss(nn::ComputeEngine&, nn::Tensor& logits, const Batch&, const nn::Tensor& target) const = 0;
};

class GptCase final : public TrainingCase
{
    static constexpr std::size_t vocab = 67, seq = 17, samples = 2;

public:
    void check_replay(const nn::TrainingProgram& plan, nn::Model& model, const Batch& first,
                      const Batch& second) const override
    {
        EX_UNWRAP(first.docs != second.docs && plan.graph().scatter_count() == 2);
        auto x = EX_UNWRAP(model.engine().from_matrix(first.input));
        EX_UNWRAP(!plan.bind(model, x, {}));
        model.set_checkpoint_every(1);
        EX_UNWRAP(!plan.bind(model, x, first.docs));
        model.set_checkpoint_every(0);
        model.set_activation_offload(true);
        EX_UNWRAP(!plan.bind(model, x, first.docs));
        model.set_activation_offload(false);
    }

    exstl::Result<nn::Model> model(nn::ComputeEngine& engine) const override
    {
        nn::GptConfig config{};
        config.vocab_size = vocab;
        config.seq_len = seq;
        config.d_model = 32;
        config.num_heads = 4;
        config.d_ff = 64;
        config.num_layers = 1;
        return nn::build_gpt_model(engine, config);
    }

    Batch batch(bool second) const override
    {
        Batch b;
        b.lr = second ? 0.00025f : 0.001f;
        b.input = nn::Matrix(seq, samples);
        for (std::size_t sample = 0; sample < samples; ++sample)
            for (std::size_t t = 0; t < seq; ++t)
            {
                const auto i = sample * seq + t;
                const auto token = (7 * i + 13 * second + 1) % vocab;
                // Token matrix columns are samples. Labels, masks and doc IDs are batch-major.
                b.input.span()[t * samples + sample] = static_cast<float>(token);
                b.labels.push_back((token + 7) % vocab);
                const std::size_t boundary = (second ? 11 : 6) + sample;
                b.docs.push_back(2 * sample + 1 + (t >= boundary));
                const bool valid = t + 1 != boundary && t + 1 < seq && !(second && t == 2);
                b.mask.push_back(valid ? 1.f : 0.f);
                b.units += valid;
            }
        return b;
    }

    exstl::Result<nn::TrainingStepOutput> loss(nn::ComputeEngine& e, nn::Tensor& logits,
                                               const Batch& batch, const nn::Tensor&) const override
    {
        nn::CrossEntropyLoss ce;
        std::size_t valid = 0;
        EX_TRY_CHECK(
            ce.forward_sparse_sum(e, logits, batch.labels, batch.mask, vocab, valid, &logits));
        EX_TRY(grad, ce.backward());
        if (valid != batch.units || !grad->same_storage(logits))
            EX_FAIL("sparse CE units or logits reuse changed");
        return nn::TrainingStepOutput{std::move(*grad), valid, ce.objective()};
    }
};

class MnistCase final : public TrainingCase
{
    static constexpr std::size_t pixels = 28 * 28, classes = 10, samples = 4;

public:
    exstl::Result<nn::Model> model(nn::ComputeEngine& engine) const override
    { return nn::build_mnist_mlp_model(engine, {pixels, 32, classes}); }

    Batch batch(bool second) const override
    {
        Batch b;
        b.lr = second ? 0.00025f : 0.001f;
        b.units = samples;
        b.input = nn::Matrix(pixels, samples);
        b.target = nn::Matrix(classes, samples, 0.f);
        for (std::size_t i = 0; i < b.input.size(); ++i)
            b.input.span()[i] = static_cast<float>((i * 29 + i / 37 + second * 41) % 256) / 256;
        for (std::size_t i = 0; i < samples; ++i)
        {
            b.labels.push_back((3 * i + 2 * second) % classes);
            b.target.span()[b.labels.back() * samples + i] = 1;
        }
        b.mask.assign(samples, 1);
        return b;
    }

    exstl::Result<nn::TrainingStepOutput> loss(nn::ComputeEngine& e, nn::Tensor& logits,
                                               const Batch&,
                                               const nn::Tensor& target) const override
    {
        nn::CrossEntropyLoss ce;
        EX_TRY_CHECK(ce.forward_dense_sum(e, logits, target));
        EX_TRY(grad, ce.backward());
        // 稠密分母 = 列数，由声明给出；这里不重算也不翻符号。
        return nn::TrainingStepOutput{std::move(*grad), samples, ce.objective()};
    }
};

// Second loss (B01 §3): element-wise squared error through the same declaration and
// ticket. The dense target is an arbitrary finite matrix - only MSE can express that,
// so the sparse/dense CE layouts cannot stand in for it.
class MseCase final : public TrainingCase
{
    static constexpr std::size_t features = 5, rows = 3, samples = 4;

public:
    exstl::Result<nn::Model> model(nn::ComputeEngine& engine) const override
    {
        nn::Model model(engine);
        EX_TRY_CHECK(model.add<nn::Linear>(features, rows));
        return model;
    }

    Batch batch(bool second) const override
    {
        Batch b;
        b.lr = second ? 0.00025f : 0.001f;
        b.units = rows * samples;   // 分母 = 元素数（不是批数）
        b.input = nn::Matrix(features, samples);
        b.target = nn::Matrix(rows, samples);
        for (std::size_t i = 0; i < b.input.size(); ++i)
            b.input.span()[i] =
                static_cast<float>((i * 37 + i / 5 + second * 11) % 61) / 64.f - 0.5f;
        for (std::size_t i = 0; i < b.target.size(); ++i)
            b.target.span()[i] = static_cast<float>((i * 23 + 7 * second) % 29) / 32.f - 0.4f;
        return b;
    }

    exstl::Result<nn::TrainingStepOutput> loss(nn::ComputeEngine& e, nn::Tensor& logits,
                                               const Batch&,
                                               const nn::Tensor& target) const override
    {
        nn::MSELoss mse;
        EX_TRY(objective, mse.forward_sum(e, logits, target));
        EX_TRY(grad, mse.backward());
        return nn::TrainingStepOutput{std::move(*grad), objective->units(), *objective};
    }
};

// Use exactly representable coefficients, independent of STL random distributions.
// Preserve constant bias and normalization parameters from the model factories.
inline void initialize(nn::Model& model)
{
    std::uint32_t state = 40;
    for (auto p : model.parameters())
    {
        auto& t = p.get();
        if (t.cols() == 1) continue;
        std::vector<float> data(t.size());
        for (auto& x : data)
        {
            state = 1664525u * state + 1013904223u;
            x = (static_cast<int>(state >> 22) - 512) / 8192.f;
        }
        EX_UNWRAP(model.engine().write(t, std::span(data)));
    }
}
} // namespace g0
