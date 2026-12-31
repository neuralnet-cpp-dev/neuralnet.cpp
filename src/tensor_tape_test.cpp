#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <exstl/error_macros.hpp>
import nn.engine;
import nn.expr;
import nn.loss;

// Host reference deliberately uses double scalar arithmetic and no engine operations.
namespace
{
using Vec = std::vector<double>;

template <class F>
bool check_gradient(nn::ComputeEngine& engine, const nn::Tensor& gradient, Vec& x, F objective)
{
    auto actual = nn::download_vector(engine, gradient);
    if (!actual || actual->size() != x.size()) return false;
    constexpr double h = 1e-5;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double saved = x[i];
        x[i] = saved + h;
        const double hi = objective();
        x[i] = saved - h;
        const double lo = objective();
        x[i] = saved;
        const double expected = (hi - lo) / (2 * h);
        if (!(std::abs((*actual)[i] - expected) < 2e-5))
        {
            std::fprintf(stderr, "gradient[%zu] expected %.9g got %.9g\n", i, expected,
                         (*actual)[i]);
            return false;
        }
    }
    return true;
}

exstl::Result<nn::Tensor> upload(nn::ComputeEngine& e, std::size_t rows, const Vec& values)
{
    std::vector<nn::Scalar> packed(values.begin(), values.end());
    return nn::upload_span(e, rows, values.size() / rows, nn::Precision::F32, packed);
}

exstl::Result<void> contractions(nn::ComputeEngine& e)
{
    Vec a{1, 2, 3, 4, 5, 6}, b{1, -1, 2, 0, 3, 1}, g{1, 2, -1, 3};
    EX_TRY(seed, upload(e, 2, g));
    for (bool ta : {false, true})
        for (bool tb : {false, true})
        {
            nn::TensorTape tape(e);
            EX_TRY(left, upload(e, ta ? 3 : 2, a));
            EX_TRY(right, upload(e, tb ? 2 : 3, b));
            EX_TRY(x, tape.input(*left));
            EX_TRY(w, tape.input(*right));
            EX_TRY(y, tape.matmul(*x, *w, ta, tb));
            EX_TRY(d, tape.vjp(*y, *seed, {*x, *w}));
            auto objective = [&]()
            {
                double total = 0;
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 2; ++j)
                        for (int k = 0; k < 3; ++k)
                            total += g[2 * i + j] * a[ta ? 2 * k + i : 3 * i + k] *
                                     b[tb ? 3 * j + k : 2 * k + j];
                return total;
            };
            if (!check_gradient(e, (*d)[0], a, objective) ||
                !check_gradient(e, (*d)[1], b, objective))
                EX_FAIL("contraction VJP");
        }
    return {};
}

exstl::Result<void> projection(nn::ComputeEngine& e)
{
    Vec weights{0.5, -1, 0.125, 0.25, -0.5, 0.75};
    Vec hidden{1, -0.25, 0.5, 2, 0, -0.75};
    const std::size_t targets[] = {2, 0, 1};
    const nn::Scalar mask[] = {1, 0, 1};
    auto reference = [&]()
    {
        double total = 0;
        for (int j : {0, 2})
        {
            double scores[3];
            for (int i = 0; i < 3; ++i)
                scores[i] = weights[2 * i] * hidden[j] + weights[2 * i + 1] * hidden[j + 3];
            total += std::log(std::exp(scores[0]) + std::exp(scores[1]) + std::exp(scores[2])) -
                     scores[targets[j]];
        }
        return total / 2;
    };

    nn::TensorTape tape(e);
    EX_TRY(wt, upload(e, 3, weights));
    EX_TRY(xt, upload(e, 2, hidden));
    EX_TRY(w, tape.input(*wt));
    EX_TRY(x, tape.input(*xt));
    EX_TRY(y, tape.matmul(*w, *x));
    if (tape.input(nn::Tensor{}) || tape.scale(*y, std::numeric_limits<nn::Scalar>::infinity()) ||
        tape.sparse_cross_entropy(*y, std::span(targets).first(2), mask, {*w}) ||
        tape.sparse_cross_entropy(*y, targets, std::span(mask).first(1), {*w}))
        EX_FAIL("invalid binding, scale or sparse layout");
    EX_TRY(before, nn::download_vector(e, y->tensor()));
    EX_TRY(loss, tape.sparse_cross_entropy(*y, targets, mask, {*x, *w}));
    EX_TRY(mean, nn::download_vector(e, loss->mean));
    EX_TRY(after, nn::download_vector(e, y->tensor()));
    if (loss->units != 2 || *before != *after || !(std::abs(mean->front() - reference()) < 2e-5) ||
        !check_gradient(e, loss->gradients[0], hidden, reference) ||
        !check_gradient(e, loss->gradients[1], weights, reference))
        EX_FAIL("projection: logits, objective or derivatives");

    EX_TRY(one, tape.sparse_cross_entropy(*y, targets, mask, {*w}));
    if (one->gradients.size() != 1 || !check_gradient(e, one->gradients[0], weights, reference))
        EX_FAIL("single requested derivative");
    const nn::Scalar empty[] = {0, 0, 0};
    EX_TRY(z, tape.sparse_cross_entropy(*y, targets, empty, {*w, *x}));
    if (z->units) EX_FAIL("fully masked batch contributed units");
    for (const auto& t : {z->mean, z->gradients[0], z->gradients[1]})
    {
        EX_TRY(values, nn::download_vector(e, t));
        for (auto v : *values)
            if (v != 0) EX_FAIL("nonzero masked output");
    }
    return {};
}

exstl::Result<void> causal_product(nn::ComputeEngine& e)
{
    Vec q{1, 2, -1, 3, 0.5, -0.25}, k{2, 1, 1, -2, 0, 1, 3, 4};
    Vec v{1, 2, 0, 3, -1, 2, 4, 5}, g{1, -1, 0.5, 2, 1, 3};
    auto reference = [&]()
    {
        double total = 0;
        for (int i = 0; i < 3; ++i)
        {
            double numerator = 0, denominator = 0;
            for (int j = 0; j <= i; ++j)
            {
                const double score = 0.5 * (q[2 * i] * k[2 * j] + q[2 * i + 1] * k[2 * j + 1]);
                const double weight = std::exp(score);
                denominator += weight;
                numerator += weight * (v[2 * j] * g[2 * i] + v[2 * j + 1] * g[2 * i + 1]);
            }
            total += numerator / denominator;
        }
        return total;
    };
    nn::TensorTape tape(e);
    EX_TRY(qt, upload(e, 3, q));
    EX_TRY(kt, upload(e, 4, k));
    EX_TRY(vt, upload(e, 4, v));
    EX_TRY(seed, upload(e, 3, g));
    EX_TRY(query, tape.input(*qt));
    EX_TRY(key, tape.input(*kt));
    EX_TRY(value, tape.input(*vt));
    EX_TRY(scores, tape.matmul(*query, *key, false, true));
    EX_TRY(scaled, tape.scale(*scores, 0.5f));
    EX_TRY(masked, tape.lower_triangle(*scaled, -std::numeric_limits<nn::Scalar>::infinity()));
    EX_TRY(prob, tape.softmax_rows(*masked));
    EX_TRY(out, tape.matmul(*prob, *value));
    EX_TRY(host, nn::download_vector(e, out->tensor()));
    double dot = 0;
    for (std::size_t i = 0; i < g.size(); ++i)
        dot += (*host)[i] * g[i];
    EX_TRY(d, tape.vjp(*out, *seed, {*query, *key, *value}));
    if (!(std::abs(dot - reference()) < 2e-5) || !check_gradient(e, (*d)[0], q, reference) ||
        !check_gradient(e, (*d)[1], k, reference) || !check_gradient(e, (*d)[2], v, reference))
        EX_FAIL("scaled masked row softmax product");
    return {};
}

exstl::Result<void> shared_input(nn::ComputeEngine& e)
{
    nn::TensorTape tape(e), other(e);
    Vec a{1, 2, 3, 4, 5, 6}, g{1, 2, -1, 3};
    EX_TRY(input, upload(e, 2, a));
    EX_TRY(seed, upload(e, 2, g));
    EX_TRY(x, tape.input(*input));
    EX_TRY(unused, tape.input(*input));
    EX_TRY(foreign, other.input(*input));
    EX_TRY(gram, tape.matmul(*x, *x, false, true));
    EX_TRY(y, tape.add(*gram, *gram));
    if (tape.add(*x, *foreign) || tape.add(*x, *y) || tape.matmul(*x, *x) ||
        tape.vjp(*y, *input, {*x}) || tape.vjp(*y, *seed, {*unused}) ||
        tape.vjp(*y, *seed, {*foreign}))
        EX_FAIL("invalid tape binding accepted");
    auto reference = [&]()
    {
        double total = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                for (int k = 0; k < 3; ++k)
                    total += 2 * g[2 * i + j] * a[3 * i + k] * a[3 * j + k];
        return total;
    };
    for (int pass = 0; pass < 2; ++pass)
    {
        EX_TRY(d, tape.vjp(*y, *seed, {*x}));
        if (!check_gradient(e, d->front(), a, reference))
            EX_FAIL("shared gradient or stale adjoint");
    }
    EX_TRY(zeros, tape.scale(*y, 0));
    EX_TRY(zero_grad, tape.vjp(*zeros, *seed, {*x}));
    EX_TRY(host, nn::download_vector(e, zero_grad->front()));
    for (auto v : *host)
        if (v != 0) EX_FAIL("zero scale must have a zero derivative");
    EX_TRY(unchanged, nn::download_vector(e, *seed));
    if (!std::equal(g.begin(), g.end(), unchanged->begin(), unchanged->end()))
        EX_FAIL("seed mutated");
    return {};
}
} // namespace

int main(int argc, char** argv)
{
    std::shared_ptr<nn::ComputeEngine> engine;
    if (argc == 2 && std::string_view(argv[1]) == "--gpu")
    {
#ifdef NN_GPU_ENGINE
        engine = nn::create_gpu_engine("");
#endif
        if (!engine) return 77;
    }
    else engine = nn::create_cpu_engine();
    for (auto test : {contractions, projection, causal_product, shared_input})
    {
        auto result = test(*engine);
        if (!result)
        {
            std::fprintf(stderr, "%s\n", result.error().message.c_str());
            return 1;
        }
    }
    return 0;
}
