// A02 验收：从即时 Tape 到可派生、可解释、可捕获的表达。
//
// 断言分组（与 docs/internal/42 §5 A02 的六条一一对应）：
//   [1] statement_modes   同一建模语句在"只记录"与"即时求值"下产生同一结构 / 同一输出 / 同一导数程序
//   [2] contractions      四种转置组合（非方阵 + 非对称上游）对 double 参考与中心差分
//   [3] elementary        同形相加（同一值加自己）、标量乘（0 / 负系数）、扇出与重复操作数的稳定累加、
//                         两个不共享的等值参数各自独立
//   [4] boundary          原语边界（三角掩码 + 行 softmax）共享既有前向与拉回，保存集 = 首用序
//   [5] save_set          保存值由拉回规则推导（部分目标只保存对侧 / 逐元素零保存 / 未用分支不入程序）
//   [6] capture_replay    一次建图 + 一次求导，A/B 两组独立绑定重放；计数证明不再建图、不再求导
//   [7] rejections        外图值 / 形状 / 精度 / 设备 / 保存值被改写 / 断开目标 / 终态后再发射
//   [8] tape_delegation   TensorTape 入口委托：求导不重建前向图，且与图 API 逐位一致
//
// 参考实现一律是独立的 double 标量循环 + 中心差分（h = 1e-5，绝对差 < 2e-5），
// 不调用被测图、也不调用引擎 DSL。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <exstl/error_macros.hpp>
import nn.engine;
import nn.expr;
import nn.layer;
import nn.loss;
import nn.model;

namespace
{
using Vec = std::vector<double>;
using GraphValue = nn::TensorGraph::Value;
using GraphPtr = std::shared_ptr<const nn::TensorGraph>;

exstl::Result<nn::Tensor> upload(nn::ComputeEngine& e, std::size_t rows, const Vec& values)
{
    std::vector<nn::Scalar> packed(values.begin(), values.end());
    return nn::upload_span(e, rows, values.size() / rows, nn::Precision::F32, packed);
}

exstl::Result<Vec> download(nn::ComputeEngine& e, const nn::Tensor& t)
{
    EX_TRY(values, nn::download_vector(e, t));
    return Vec(values->begin(), values->end());
}

// 逐位比较（同形状 / 同精度）——"即时"与"重放"必须逐位一致。
exstl::Result<bool> same_bits(nn::ComputeEngine& e, const nn::Tensor& a, const nn::Tensor& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.precision() != b.precision())
        return false;
    if (a.precision() != nn::Precision::F32) EX_FAIL("same_bits: F32 only");
    EX_TRY(x, nn::download_vector(e, a));
    EX_TRY(y, nn::download_vector(e, b));
    return std::memcmp(x->data(), y->data(), x->size() * sizeof(nn::Scalar)) == 0;
}

template <class F>
bool check_gradient(nn::ComputeEngine& engine, const nn::Tensor& gradient, Vec& x, F objective)
{
    auto actual = download(engine, gradient);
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

// 即时记录器的前向结果：adopt 到前缀图（与 Tape 的求导入口同一条路）。
exstl::Result<nn::TensorGraphRun> run_of(const nn::TensorGraphRecorder& rec, std::size_t end)
{
    EX_TRY(graph, rec.snapshot(end));
    const auto values = rec.values();
    const auto epochs = rec.epochs();
    std::vector<nn::Tensor> tensors(values.begin(),
                                    values.begin() + static_cast<std::ptrdiff_t>(end));
    std::vector<std::uint64_t> stamps(epochs.begin(),
                                      epochs.begin() + static_cast<std::ptrdiff_t>(end));
    return nn::TensorGraphRun::adopt(*graph, std::move(tensors), std::move(stamps));
}

// 同一条建模语句：即时求值与只记录都调用它（"不是两条实现"）。
template <class Recorder>
exstl::Result<GraphValue> shared_statement(Recorder& rec, GraphValue w, GraphValue x)
{
    EX_TRY(h, rec.matmul(w, x));
    EX_TRY(s, rec.scale(*h, -0.5));
    EX_TRY(y, rec.add(*h, *s));
    return *y;
}

bool same_nodes(std::span<const nn::TensorGraph::Node> a, std::span<const nn::TensorGraph::Node> b)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const auto& x = a[i];
        const auto& y = b[i];
        if (x.op != y.op || x.a != y.a || x.b != y.b || x.transpose_a != y.transpose_a ||
            x.transpose_b != y.transpose_b || x.factor != y.factor || x.fill != y.fill ||
            x.batch != y.batch || !(x.mask == y.mask))
            return false;
        if (!(x.shape == y.shape)) return false;
    }
    return true;
}

std::size_t computed_nodes(const nn::TensorGraph& graph)
{
    std::size_t count = 0;
    for (const auto& node : graph.nodes())
        if (node.op != nn::TensorGraph::Op::Input) ++count;
    return count;
}

exstl::Result<void> statement_modes(nn::ComputeEngine& e)
{
    const Vec wv{0.5, -1, 0.25, 2, -0.5, 0.75}; // 3x2
    const Vec xv{1, -0.25, 0.5, -2}; // 2x2
    const Vec gv{1, -2, 0.5, 3, -1, 0.25}; // 3x2 上游（非对称）
    auto wt = EX_UNWRAP(upload(e, 3, wv));
    auto xt = EX_UNWRAP(upload(e, 2, xv));
    auto seed = EX_UNWRAP(upload(e, 3, gv));

    nn::TensorGraphRecorder plan; // 只记录：不持有引擎
    auto pw = EX_UNWRAP(plan.input({3, 2}));
    auto px = EX_UNWRAP(plan.input({2, 2}));
    auto py = EX_UNWRAP(shared_statement(plan, pw, px));
    if (plan.eager()) EX_FAIL("the recording-only recorder claims to be eager");
    auto pgraph = EX_UNWRAP(plan.snapshot(plan.values().size()));

    nn::TensorGraphRecorder live(e); // 即时：同一条语句、同一个函数
    auto lw = EX_UNWRAP(live.input(wt));
    auto lx = EX_UNWRAP(live.input(xt));
    auto ly = EX_UNWRAP(shared_statement(live, lw, lx));
    auto lrun = EX_UNWRAP(run_of(live, live.values().size()));

    if (!same_nodes(pgraph->nodes(), lrun.graph().nodes()))
        EX_FAIL("eager and recorded emissions differ");
    if (pgraph->input_count() != 2 || pgraph->node_count() != lrun.graph().node_count())
        EX_FAIL("structure counts differ");

    // 同一份结构 + 同一组张量 ⇒ 输出逐位相同（记录模式重放 vs 即时求值）。
    auto replay = EX_UNWRAP(nn::execute_graph(*pgraph, e, std::array{wt, xt}));
    if (!EX_UNWRAP(same_bits(e, replay.tensor(py.id()), live.tensor(ly))))
        EX_FAIL("recorded replay output differs from the eager output");

    // 导数程序也必须在两种模式下逐位一致。
    const std::array<GraphValue, 2> targets{pw, px};
    auto rplan = EX_UNWRAP(nn::TensorGraphDerivative::build(*pgraph, py, targets));
    const std::array<GraphValue, 2> live_targets{lw, lx};
    auto rlive = EX_UNWRAP(nn::TensorGraphDerivative::build(lrun.graph(), ly, live_targets));
    if (!same_nodes(rplan.program().nodes(), rlive.program().nodes()))
        EX_FAIL("eager and recorded derivative programs differ");
    auto grads_plan = EX_UNWRAP(rplan.run(e, replay, seed));
    auto grads_live = EX_UNWRAP(rlive.run(e, lrun, seed));
    if (grads_plan.size() != 2) EX_FAIL("expected two gradients");
    for (std::size_t i = 0; i < grads_plan.size(); ++i)
        if (!EX_UNWRAP(same_bits(e, (grads_plan)[i], (grads_live)[i])))
            EX_FAIL("recorded and eager gradients differ");
    // 保存集由拉回规则给出：matmul 读两侧操作数（`scale`/`add` 不保存）。
    if (rplan.saved().size() != 2) EX_FAIL("expected two saved operands");
    return {};
}

exstl::Result<void> contractions(nn::ComputeEngine& e)
{
    Vec a{1, 2, 3, 4, 5, 6}, b{1, -1, 2, 0, 3, 1}, g{1, 2, -1, 3};
    auto seed = EX_UNWRAP(upload(e, 2, g));
    for (bool ta : {false, true})
        for (bool tb : {false, true})
        {
            nn::TensorGraphRecorder rec;
            auto x = EX_UNWRAP(rec.input({ta ? 3u : 2u, ta ? 2u : 3u}));
            auto w = EX_UNWRAP(rec.input({tb ? 2u : 3u, tb ? 3u : 2u}));
            auto y = EX_UNWRAP(rec.matmul(x, w, ta, tb));
            auto graph = EX_UNWRAP(rec.seal());

            auto left = EX_UNWRAP(upload(e, ta ? 3 : 2, a));
            auto right = EX_UNWRAP(upload(e, tb ? 2 : 3, b));
            auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{left, right}));
            const std::array<GraphValue, 2> targets{x, w};
            auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, targets));
            if (deriv.saved().size() != 2) EX_FAIL("contraction saved set");
            auto grads = EX_UNWRAP(deriv.run(e, run, seed));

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
            if (!check_gradient(e, (grads)[0], a, objective) ||
                !check_gradient(e, (grads)[1], b, objective))
                EX_FAIL("contraction VJP");
        }
    return {};
}

exstl::Result<void> elementary(nn::ComputeEngine& e)
{
    const Vec gv{1, -2, 0.5, 3, -1, 4}; // 2x3
    auto seed = EX_UNWRAP(upload(e, 2, gv));

    // [a] 同一值加自己：两个入边各贡献一次上游。
    {
        const Vec xv{1, -0.25, 0.5, 2, 0, -0.75};
        nn::TensorGraphRecorder rec(e);
        auto xt = EX_UNWRAP(upload(e, 2, xv));
        auto x = EX_UNWRAP(rec.input(xt));
        auto y = EX_UNWRAP(rec.add(x, x));
        auto run = EX_UNWRAP(run_of(rec, rec.values().size()));
        const std::array<GraphValue, 1> targets{x};
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(run.graph(), y, targets));
        auto grads = EX_UNWRAP(deriv.run(e, run, seed));
        auto dx = EX_UNWRAP(download(e, (grads)[0]));
        for (std::size_t i = 0; i < dx.size(); ++i)
            if (dx[i] != 2 * gv[i]) EX_FAIL("add(x, x) must double the upstream");
        if (!deriv.saved().empty()) EX_FAIL("add must not save its operands");
    }

    // [b] 标量乘：系数直接进拉回；零系数得到零梯度。
    for (nn::Scalar factor : {nn::Scalar{-1.5}, nn::Scalar{0}})
    {
        const Vec xv{1, -0.25, 0.5, 2, 0, -0.75};
        nn::TensorGraphRecorder rec(e);
        auto xt = EX_UNWRAP(upload(e, 2, xv));
        auto x = EX_UNWRAP(rec.input(xt));
        auto y = EX_UNWRAP(rec.scale(x, factor));
        auto run = EX_UNWRAP(run_of(rec, rec.values().size()));
        const std::array<GraphValue, 1> targets{x};
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(run.graph(), y, targets));
        auto grads = EX_UNWRAP(deriv.run(e, run, seed));
        auto dx = EX_UNWRAP(download(e, (grads)[0]));
        for (std::size_t i = 0; i < dx.size(); ++i)
            if (dx[i] != static_cast<double>(factor) * gv[i]) EX_FAIL("scale pullback factor");
    }

    // [c] 扇出 + 重复操作数：h 被三个使用点消费 ⇒ dH = 2G + G + G = 4G。
    {
        Vec wv{0.5, -1, 0.25, 2}; // 2x2
        Vec xv{1, -0.25, 0.5, -2}; // 2x2
        Vec hv{1, 2, -1, 3}; // 2x2 上游
        nn::TensorGraphRecorder rec;
        auto w = EX_UNWRAP(rec.input({2, 2}));
        auto x = EX_UNWRAP(rec.input({2, 2}));
        auto h = EX_UNWRAP(rec.matmul(w, x));
        auto twice = EX_UNWRAP(rec.scale(h, 2));
        auto doubled = EX_UNWRAP(rec.add(h, h));
        auto s = EX_UNWRAP(rec.add(twice, doubled));
        auto graph = EX_UNWRAP(rec.seal());
        auto wt = EX_UNWRAP(upload(e, 2, wv));
        auto xt = EX_UNWRAP(upload(e, 2, xv));
        auto hs = EX_UNWRAP(upload(e, 2, hv));
        auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wt, xt}));
        const std::array<GraphValue, 2> targets{w, x};
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, s, targets));
        auto grads = EX_UNWRAP(deriv.run(e, run, hs));
        auto objective = [&]()
        {
            double total = 0;
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                {
                    double h_ij = 0;
                    for (int k = 0; k < 2; ++k)
                        h_ij += wv[2 * i + k] * xv[2 * k + j];
                    total += hv[2 * i + j] * 4 * h_ij;
                }
            return total;
        };
        if (!check_gradient(e, (grads)[0], wv, objective) ||
            !check_gradient(e, (grads)[1], xv, objective))
            EX_FAIL("fan-out accumulation");
    }

    // [d] 两个不共享的等值参数：各自独立累加，互不合并。
    {
        Vec wv{0.5, -1, 0.25, 2};
        Vec xv{1, -0.25, 0.5, -2};
        nn::TensorGraphRecorder rec;
        auto w1 = EX_UNWRAP(rec.input({2, 2}));
        auto w2 = EX_UNWRAP(rec.input({2, 2}));
        auto x = EX_UNWRAP(rec.input({2, 2}));
        auto a = EX_UNWRAP(rec.matmul(w1, x));
        auto b = EX_UNWRAP(rec.matmul(w2, x));
        auto y = EX_UNWRAP(rec.add(a, b));
        auto graph = EX_UNWRAP(rec.seal());
        auto w1t = EX_UNWRAP(upload(e, 2, wv));
        auto w2t = EX_UNWRAP(upload(e, 2, wv)); // 同值、不同存储
        auto xt = EX_UNWRAP(upload(e, 2, xv));
        auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{w1t, w2t, xt}));
        auto seed22 = EX_UNWRAP(upload(e, 2, Vec{1, -2, 0.5, 3}));
        const std::array<GraphValue, 2> targets{w1, w2};
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, targets));
        auto grads = EX_UNWRAP(deriv.run(e, run, seed22));
        if (!EX_UNWRAP(same_bits(e, (grads)[0], (grads)[1])))
            EX_FAIL("equal-valued independent bindings need equal but separate gradients");
        if ((grads)[0].storage_id() == (grads)[1].storage_id())
            EX_FAIL("independent bindings must not share gradient storage");
        if (deriv.saved().size() != 1) EX_FAIL("both projections save the same activation");

        nn::TensorGraphRecorder single;
        auto s1 = EX_UNWRAP(single.input({2, 2}));
        auto sx = EX_UNWRAP(single.input({2, 2}));
        auto sy = EX_UNWRAP(single.matmul(s1, sx));
        auto sgraph = EX_UNWRAP(single.seal());
        auto srun = EX_UNWRAP(nn::execute_graph(*sgraph, e, std::array{w1t, xt}));
        const std::array<GraphValue, 1> stargets{s1};
        auto sderiv = EX_UNWRAP(nn::TensorGraphDerivative::build(*sgraph, sy, stargets));
        auto sgrads = EX_UNWRAP(sderiv.run(e, srun, seed22));
        if (!EX_UNWRAP(same_bits(e, (grads)[0], (sgrads)[0])))
            EX_FAIL("independent copy gradient differs from its own projection");
    }
    return {};
}

exstl::Result<void> boundary(nn::ComputeEngine& e)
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

    nn::TensorGraphRecorder rec;
    auto query = EX_UNWRAP(rec.input({3, 2}));
    auto key = EX_UNWRAP(rec.input({4, 2}));
    auto value = EX_UNWRAP(rec.input({4, 2}));
    auto scores = EX_UNWRAP(rec.matmul(query, key, false, true));
    auto scaled = EX_UNWRAP(rec.scale(scores, 0.5));
    auto masked =
        EX_UNWRAP(rec.lower_triangle(scaled, -std::numeric_limits<nn::Scalar>::infinity()));
    auto prob = EX_UNWRAP(rec.softmax_rows(masked));
    auto out = EX_UNWRAP(rec.matmul(prob, value));
    auto graph = EX_UNWRAP(rec.seal());

    auto qt = EX_UNWRAP(upload(e, 3, q));
    auto kt = EX_UNWRAP(upload(e, 4, k));
    auto vt = EX_UNWRAP(upload(e, 4, v));
    auto seed = EX_UNWRAP(upload(e, 3, g));
    auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{qt, kt, vt}));

    // 前向与独立参考：out = P·V，P 是掩码后的行 softmax。
    auto outv = EX_UNWRAP(download(e, run.tensor(out.id())));
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 2; ++c)
        {
            double denominator = 0, numerator = 0;
            for (int j = 0; j <= i; ++j)
            {
                const double score = 0.5 * (q[2 * i] * k[2 * j] + q[2 * i + 1] * k[2 * j + 1]);
                denominator += std::exp(score);
                numerator += std::exp(score) * v[2 * j + c];
            }
            if (!(std::abs(outv[2 * i + c] - numerator / denominator) < 2e-5))
                EX_FAIL("masked softmax product forward");
        }

    const std::array<GraphValue, 3> targets{query, key, value};
    auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, out, targets));
    // 保存集 = {value(2), P(6), key(1), query(0)}：由拉回规则读谁决定，首用序。
    const auto saved = deriv.saved();
    if (saved.size() != 4) EX_FAIL("attention saved set size");
    const nn::TensorGraph::Index expect[] = {2, 6, 1, 0};
    for (std::size_t i = 0; i < 4; ++i)
        if (saved[i].id() != expect[i]) EX_FAIL("attention saved set order");

    auto grads = EX_UNWRAP(deriv.run(e, run, seed));
    if (!check_gradient(e, (grads)[0], q, reference) ||
        !check_gradient(e, (grads)[1], k, reference) ||
        !check_gradient(e, (grads)[2], v, reference))
        EX_FAIL("masked softmax product derivatives");
    return {};
}

exstl::Result<void> save_set([[maybe_unused]] nn::ComputeEngine& e)
{
    // matmul：只请求一侧时，另一侧仍是被读的操作数。
    {
        nn::TensorGraphRecorder rec;
        auto w = EX_UNWRAP(rec.input({2, 3}));
        auto x = EX_UNWRAP(rec.input({3, 2}));
        auto y = EX_UNWRAP(rec.matmul(w, x));
        auto graph = EX_UNWRAP(rec.seal());
        auto only_w = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, std::array{w}));
        if (only_w.saved().size() != 1 || !(only_w.saved()[0] == x))
            EX_FAIL("requesting dW must still save X");
        const std::array<GraphValue, 2> both{w, x};
        auto all = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, both));
        if (all.saved().size() != 2) EX_FAIL("both gradients save both operands");
        if (!(all.saved()[0] == x) || !(all.saved()[1] == w))
            EX_FAIL("saved order must follow first read");
        // 1 种子 + 2 保存 + dA + dB
        if (all.node_count() != 5) EX_FAIL("derivative program size for one matmul");
    }

    // 逐元素链：不保存任何前向值。
    {
        nn::TensorGraphRecorder rec;
        auto x = EX_UNWRAP(rec.input({2, 2}));
        auto doubled = EX_UNWRAP(rec.add(x, x));
        auto scaled = EX_UNWRAP(rec.scale(doubled, 3));
        auto y = EX_UNWRAP(rec.lower_triangle(scaled, 0));
        auto graph = EX_UNWRAP(rec.seal());
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, std::array{x}));
        if (!deriv.saved().empty()) EX_FAIL("elementwise chain must not save values");
    }

    // 未用分支不进入反向程序：u 既不是输出的祖先，也不供任何目标。
    {
        nn::TensorGraphRecorder rec;
        auto w = EX_UNWRAP(rec.input({2, 3}));
        auto x = EX_UNWRAP(rec.input({3, 2}));
        auto h = EX_UNWRAP(rec.matmul(w, x));
        auto unused = EX_UNWRAP(rec.scale(h, 2));
        auto y = EX_UNWRAP(rec.softmax_rows(h));
        auto graph = EX_UNWRAP(rec.seal());
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, std::array{w}));
        const auto saved = deriv.saved();
        if (saved.size() != 2) EX_FAIL("softmax + matmul saved size");
        if (!(saved[0] == y) || !(saved[1] == x))
            EX_FAIL("softmax saves its output, matmul saves X");
        for (const auto& s : saved)
            if (s == unused) EX_FAIL("an unused branch must not be saved");
        // 1 种子 + 2 保存 + softmax 拉回 + dW
        if (deriv.node_count() != 5) EX_FAIL("dead branch leaked into the derivative program");
    }
    return {};
}

exstl::Result<void> capture_replay(nn::ComputeEngine& e)
{
    // 一次建图 + 一次求导。
    nn::TensorGraphRecorder rec;
    auto w = EX_UNWRAP(rec.input({2, 3}));
    auto x = EX_UNWRAP(rec.input({3, 2}));
    auto h = EX_UNWRAP(rec.matmul(w, x));
    auto scaled = EX_UNWRAP(rec.scale(h, 1.5));
    auto y = EX_UNWRAP(rec.add(scaled, h));
    auto graph = EX_UNWRAP(rec.seal());
    const std::array<GraphValue, 2> targets{w, x};
    auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, targets));

    const auto built = graph->counters();
    const std::size_t per_step = computed_nodes(*graph) + computed_nodes(deriv.program());

    // 两组独立绑定：值不同、地址也不同（各自上传）。
    Vec wa{0.5, -1, 0.25, 2, -0.5, 0.75}, xa{1, -0.25, 0.5, -2, 1.5, 0.25};
    Vec wb{-2, 0.75, 1, -0.25, 0.5, 3}, xb{0.5, 2, -1, 1.25, -0.75, -1.5};
    Vec ga{1, -2, 0.5, 3}, gb{-1, 0.5, 2, -1.5};
    auto wat = EX_UNWRAP(upload(e, 2, wa));
    auto xat = EX_UNWRAP(upload(e, 3, xa));
    auto gat = EX_UNWRAP(upload(e, 2, ga));
    auto wbt = EX_UNWRAP(upload(e, 2, wb));
    auto xbt = EX_UNWRAP(upload(e, 3, xb));
    auto gbt = EX_UNWRAP(upload(e, 2, gb));

    auto run_a = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wat, xat}));
    auto grads_a = EX_UNWRAP(deriv.run(e, run_a, gat));
    const auto after_a = graph->counters();
    auto run_b = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wbt, xbt}));
    auto grads_b = EX_UNWRAP(deriv.run(e, run_b, gbt));
    const auto after_b = graph->counters();

    // 计数：重放只增加解释执行次数，不再发射节点、不再求导、不重建导数程序。
    if (after_a.emissions != built.emissions || after_b.emissions != built.emissions)
        EX_FAIL("replay must not emit nodes");
    if (after_b.derivative_emissions != built.derivative_emissions)
        EX_FAIL("replay must not rebuild the derivative program");
    if (after_a.derivations != 1 || after_b.derivations != 1)
        EX_FAIL("replay must not differentiate again");
    if (after_a.evaluations != built.evaluations + per_step ||
        after_b.evaluations != built.evaluations + 2 * per_step)
        EX_FAIL("replay evaluation count");

    // 第二步用的是 B 的新值（不是首轮常量或旧地址）。
    auto out_a = EX_UNWRAP(download(e, run_a.tensor(y.id())));
    auto out_b = EX_UNWRAP(download(e, run_b.tensor(y.id())));
    if (out_a == out_b) EX_FAIL("the two bindings produced the same output");
    auto gwa = EX_UNWRAP(download(e, (grads_a)[0]));
    auto gwb = EX_UNWRAP(download(e, (grads_b)[0]));
    if (gwa == gwb) EX_FAIL("the two bindings produced the same dW");

    // B 的梯度对独立 double 参考（中心差分）成立。
    auto objective = [&]()
    {
        double total = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                double h_ij = 0;
                for (int k = 0; k < 3; ++k)
                    h_ij += wb[3 * i + k] * xb[2 * k + j];
                total += gb[2 * i + j] * 2.5 * h_ij; // 1.5h + h = 2.5h
            }
        return total;
    };
    if (!check_gradient(e, (grads_b)[0], wb, objective) ||
        !check_gradient(e, (grads_b)[1], xb, objective))
        EX_FAIL("replayed gradients against the double reference");
    return {};
}

exstl::Result<void> rejections(nn::ComputeEngine& e)
{
    // 两套独立的图：跨图的输出 / 目标 / 运行结果都必须被拒绝。
    nn::TensorGraphRecorder a, b;
    auto aw = EX_UNWRAP(a.input({2, 3}));
    auto ax = EX_UNWRAP(a.input({3, 2}));
    auto ay = EX_UNWRAP(a.matmul(aw, ax));
    auto agraph = EX_UNWRAP(a.seal());
    auto bw = EX_UNWRAP(b.input({2, 3}));
    auto bx = EX_UNWRAP(b.input({3, 2}));
    auto by = EX_UNWRAP(b.matmul(bw, bx));
    auto bgraph = EX_UNWRAP(b.seal());

    if (nn::TensorGraphDerivative::build(*agraph, by, std::array{aw}))
        EX_FAIL("foreign output accepted");
    if (nn::TensorGraphDerivative::build(*agraph, ay, std::array{bw}))
        EX_FAIL("foreign target accepted");
    if (nn::TensorGraphDerivative::build(*agraph, ay, std::array{aw, GraphValue{}}))
        EX_FAIL("default value accepted as a target");

    // 断开与越序目标。
    nn::TensorGraphRecorder branch;
    auto w = EX_UNWRAP(branch.input({2, 3}));
    auto x = EX_UNWRAP(branch.input({3, 2}));
    auto side = EX_UNWRAP(branch.scale(x, 2)); // 与输出无关
    auto y = EX_UNWRAP(branch.matmul(w, x));
    auto graph = EX_UNWRAP(branch.seal());
    if (nn::TensorGraphDerivative::build(*graph, y, std::array{side}))
        EX_FAIL("disconnected target accepted");
    if (nn::TensorGraphDerivative::build(*graph, w, std::array{y}))
        EX_FAIL("out-of-order target accepted");

    // 绑定：数量、形状、精度。
    const Vec wv{0.5, -1, 0.25, 2, -0.5, 0.75}, xv{1, -0.25, 0.5, -2, 1.5, 0.25};
    const Vec gv{1, -2, 0.5, 3};
    auto wt = EX_UNWRAP(upload(e, 2, wv));
    auto xt = EX_UNWRAP(upload(e, 3, xv));
    auto seed = EX_UNWRAP(upload(e, 2, gv));
    const std::array<nn::Tensor, 2> good{wt, xt};
    if (nn::execute_graph(*graph, e, std::array{wt})) EX_FAIL("missing binding accepted");
    if (nn::execute_graph(*graph, e, std::array{xt, wt})) EX_FAIL("swapped shape binding accepted");
    if (auto f16 = e.create_tensor(2, 3, nn::Precision::F16, nn::InitSpec::zero()); f16.valid())
    {
        if (nn::execute_graph(*graph, e, std::array{f16, xt})) EX_FAIL("non-F32 binding accepted");
    }

    auto run = EX_UNWRAP(nn::execute_graph(*graph, e, good));
    const std::array<GraphValue, 2> targets{w, x};
    auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, targets));
    if (!deriv.run(e, run, seed)) EX_FAIL("clean derivative run rejected");
    if (deriv.run(e, run, wt)) EX_FAIL("seed with the wrong shape accepted");
    auto other = EX_UNWRAP(nn::execute_graph(*bgraph, e, good));
    if (deriv.run(e, other, seed)) EX_FAIL("a run from another graph accepted");

    // 保存值在前向后被改写：写版本复核必须拦住。
    EX_TRY_CHECK(e.zero(wt));
    if (deriv.run(e, run, seed)) EX_FAIL("a mutated saved value was accepted");
    auto wt2 = EX_UNWRAP(upload(e, 2, wv)); // 复原（同值、新存储）
    auto run2 = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wt2, xt}));
    if (!deriv.run(e, run2, seed)) EX_FAIL("clean run after a rejected one");

    // 非法输入 / 终态 / 快照范围。
    nn::TensorGraphRecorder bad;
    if (bad.input(nn::TensorGraph::Shape{})) EX_FAIL("empty input shape accepted");
    if (nn::TensorGraphRecorder shaped(e); shaped.input(nn::TensorGraph::Shape{2, 2}))
        EX_FAIL("a shape-only input on the eager recorder accepted");
    if (bad.input(nn::Tensor{})) EX_FAIL("tensor binding on a recording-only recorder accepted");
    if (bad.seal()) EX_FAIL("empty graph sealed");
    auto v = EX_UNWRAP(bad.input({2, 2}));
    if (bad.snapshot(0) || bad.snapshot(2)) EX_FAIL("out-of-range snapshot accepted");
    if (bad.scale(v, std::numeric_limits<nn::Scalar>::infinity()))
        EX_FAIL("non-finite factor accepted");
    if (bad.lower_triangle(v, std::numeric_limits<nn::Scalar>::quiet_NaN()))
        EX_FAIL("NaN fill accepted");
    auto vv = EX_UNWRAP(bad.add(v, v));
    auto sealed = EX_UNWRAP(bad.seal());
    if (bad.add(v, vv)) EX_FAIL("emission after seal accepted");

    // 外部记录（另一条 Tape 的值）走同一条拒绝路径。
    nn::TensorTape tape(e), other_tape(e);
    const Vec av{1, 2, 3, 4, 5, 6};
    auto at = EX_UNWRAP(upload(e, 2, av));
    auto tx = EX_UNWRAP(tape.input(at));
    auto tx2 = EX_UNWRAP(other_tape.input(at));
    if (tape.add(tx, tx2)) EX_FAIL("foreign tape value accepted");
    return {};
}

exstl::Result<void> tape_delegation(nn::ComputeEngine& e)
{
    Vec wv{0.5, -1, 0.25, 2, -0.5, 0.75}, xv{1, -0.25, 0.5, -2, 1.5, 0.25};
    Vec gv{1, -2, 0.5, 3};
    auto wt = EX_UNWRAP(upload(e, 2, wv));
    auto xt = EX_UNWRAP(upload(e, 3, xv));
    auto seed = EX_UNWRAP(upload(e, 2, gv));

    nn::TensorTape tape(e);
    auto w = EX_UNWRAP(tape.input(wt));
    auto x = EX_UNWRAP(tape.input(xt));
    auto y = EX_UNWRAP(tape.matmul(w, x));
    const auto emissions = tape.emissions();
    if (emissions != 3) EX_FAIL("tape emissions after one projection");
    auto first = EX_UNWRAP(tape.vjp(y, seed, {w, x}));
    auto second = EX_UNWRAP(tape.vjp(y, seed, {w, x}));
    if (tape.emissions() != emissions) EX_FAIL("vjp must not re-emit the forward graph");
    if (tape.derivations() != 2) EX_FAIL("each vjp is one derivation");
    for (std::size_t i = 0; i < first.size(); ++i)
        if (!EX_UNWRAP(same_bits(e, first[i], second[i])))
            EX_FAIL("repeated vjp must be bitwise stable");

    // 与图 API 同一条数学：逐位一致。
    nn::TensorGraphRecorder rec;
    auto gw = EX_UNWRAP(rec.input({2, 3}));
    auto gx = EX_UNWRAP(rec.input({3, 2}));
    auto gy = EX_UNWRAP(rec.matmul(gw, gx));
    auto graph = EX_UNWRAP(rec.seal());
    auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wt, xt}));
    const std::array<GraphValue, 2> targets{gw, gx};
    auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, gy, targets));
    auto grads = EX_UNWRAP(deriv.run(e, run, seed));
    for (std::size_t i = 0; i < grads.size(); ++i)
        if (!EX_UNWRAP(same_bits(e, first[i], (grads)[i])))
            EX_FAIL("tape and graph gradients differ");
    return {};
}

// ── A03 共用：固定种子的伪随机、可见域参考、掩码小图 ────────────────────────
struct Rng
{
    std::uint64_t s;

    explicit Rng(std::uint64_t seed) : s(seed | 1u) {}
    std::uint64_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    std::size_t pick(std::size_t lo, std::size_t hi)
    { return lo + static_cast<std::size_t>(next() % (hi - lo + 1)); }
    Vec values(std::size_t n, double scale)
    {
        Vec v(n);
        for (auto& x : v)
            x = (static_cast<double>(next() % 20001) / 10000.0 - 1.0) * scale;
        return v;
    }
};

// 可见域（独立参考）：行 r 看见 [lo, hi] ∩ [0, cols-1]；下界先被钳到上界。
void visible_span(std::size_t r, std::size_t cols, std::size_t query_block, long offset, long lower,
                  long& lo, long& hi)
{
    long h = static_cast<long>(r % query_block) + offset;
    if (h > static_cast<long>(cols) - 1) h = static_cast<long>(cols) - 1;
    long l = lower < 0 ? 0 : lower;
    if (l > h) l = h;
    lo = l;
    hi = h;
}

// 逐元素比较：可见位置必须等于输入，屏蔽位置必须等于填充值。
bool same_masked(nn::ComputeEngine& e, const nn::Tensor& t, std::size_t rows, std::size_t cols,
                 std::size_t query_block, long offset, const std::vector<long>& lower, const Vec& x,
                 double fill)
{
    auto got = download(e, t);
    if (!got || got->size() != x.size() || t.rows() != rows || t.cols() != cols) return false;
    for (std::size_t r = 0; r < rows; ++r)
    {
        long lo = 0, hi = 0;
        visible_span(r, cols, query_block, offset, lower.empty() ? 0 : lower[r], lo, hi);
        for (std::size_t c = 0; c < cols; ++c)
        {
            const bool visible = static_cast<long>(c) >= lo && static_cast<long>(c) <= hi;
            const double expect = visible ? x[r * cols + c] : fill;
            const double got_v = (*got)[r * cols + c];
            if (std::isinf(expect))
            {
                if (!(got_v == expect)) return false;
                continue;
            }
            if (!(std::abs(got_v - expect) < 2e-5)) return false;
        }
    }
    return true;
}

// 输入 → 可见域掩码（文档下界作为第二个绑定）。输出节点恒为最后一个发射的节点。
exstl::Result<GraphPtr> build_mask_graph(nn::TensorGraph::Shape shape,
                                         const nn::TensorGraph::MaskSpec& spec, bool with_docs,
                                         nn::Scalar fill)
{
    nn::TensorGraphRecorder rec;
    auto x = EX_UNWRAP(rec.input(shape));
    if (!with_docs) { EX_TRY_CHECK(rec.mask(x, spec, fill)); }
    else
    {
        auto lo = EX_UNWRAP(rec.input({shape.rows, 1}));
        EX_TRY_CHECK(rec.mask(x, spec, fill, lo));
    }
    return rec.seal();
}

exstl::Result<void> expect_mask(nn::ComputeEngine& e, const GraphPtr& graph,
                                std::span<const nn::Tensor> binds, std::size_t rows,
                                std::size_t cols, std::size_t query_block, long offset,
                                const std::vector<long>& lower, const Vec& x, double fill)
{
    EX_TRY(run, nn::execute_graph(*graph, e, binds));
    const auto id = static_cast<nn::TensorGraph::Index>(graph->node_count() - 1);
    if (!same_masked(e, run->tensor(id), rows, cols, query_block, offset, lower, x, fill))
        EX_FAIL("masked value disagrees with the visibility reference");
    return {};
}

exstl::Result<void> mask_domain(nn::ComputeEngine& e)
{
    const nn::Scalar inf = std::numeric_limits<nn::Scalar>::infinity();
    const double neg_inf = -std::numeric_limits<double>::infinity();
    Rng rng(0xA03D0Bull);

    // (a) 单块 + offset 0 与整网格三角掩码逐位一致（旧入口的语义被包含）。
    {
        const std::size_t rows = 4;
        auto xa = EX_UNWRAP(build_mask_graph({rows, rows}, {true, 0, rows, false}, false, -inf));
        nn::TensorGraphRecorder legacy;
        auto vx = EX_UNWRAP(legacy.input({rows, rows}));
        auto vy = EX_UNWRAP(legacy.lower_triangle(vx, -inf));
        auto old = EX_UNWRAP(legacy.seal());
        const Vec x = rng.values(rows * rows, 1.5);
        auto xt = EX_UNWRAP(upload(e, rows, x));
        auto run_new = EX_UNWRAP(nn::execute_graph(*xa, e, std::array{xt}));
        auto run_old = EX_UNWRAP(nn::execute_graph(*old, e, std::array{xt}));
        if (!EX_UNWRAP(same_bits(
                e, run_new.tensor(static_cast<nn::TensorGraph::Index>(xa->node_count() - 1)),
                run_old.tensor(vy.id()))))
            EX_FAIL("[9a] a single-block causal mask must equal the whole-grid triangle");
    }

    // (b) 多块（batch > 1）：每块只看自己的前缀；整网格三角掩码在这里语义不同。
    {
        const std::size_t seq = 3, blocks = 2, rows = seq * blocks;
        auto blocked = EX_UNWRAP(build_mask_graph({rows, seq}, {true, 0, seq, false}, false, -inf));
        auto whole = EX_UNWRAP(build_mask_graph({rows, seq}, {true, 0, rows, false}, false, -inf));
        const Vec x = rng.values(rows * seq, 2.0);
        auto xt = EX_UNWRAP(upload(e, rows, x));
        EX_TRY_CHECK(expect_mask(e, blocked, std::array{xt}, rows, seq, seq, 0, {}, x, neg_inf));
        if (EX_UNWRAP(same_bits(
                e,
                EX_UNWRAP(nn::execute_graph(*blocked, e, std::array{xt}))
                    .tensor(static_cast<nn::TensorGraph::Index>(blocked->node_count() - 1)),
                EX_UNWRAP(nn::execute_graph(*whole, e, std::array{xt}))
                    .tensor(static_cast<nn::TensorGraph::Index>(whole->node_count() - 1)))))
            EX_FAIL("[9b] the whole-grid triangle must not describe a multi-block domain");
    }

    // (c) offset：允许看见未来 offset 列；(d) 矩形：键多于位置 / 少于位置。
    {
        struct Case
        {
            std::size_t rows, cols, block;
            std::int32_t offset;
        };
        const Case cases[] = {{3, 5, 3, 1}, {4, 6, 4, 2}, {4, 2, 4, 0}, {6, 4, 3, 3}, {1, 4, 1, 0}};
        for (const auto& c : cases)
        {
            auto graph = EX_UNWRAP(
                build_mask_graph({c.rows, c.cols}, {true, c.offset, c.block, false}, false, -inf));
            const Vec x = rng.values(c.rows * c.cols, 1.25);
            auto xt = EX_UNWRAP(upload(e, c.rows, x));
            EX_TRY_CHECK(expect_mask(e, graph, std::array{xt}, c.rows, c.cols, c.block, c.offset,
                                     {}, x, neg_inf));
        }
    }

    // (e) 文档边界：可见域 = [本文档起点, 查询位置]（因果上界仍在）。
    {
        const std::size_t seq = 5, rows = seq;
        const std::vector<std::size_t> docs{2, 2, 2, 5, 5};
        auto host = EX_UNWRAP(nn::visibility_lower_bounds(rows, seq, seq, docs));
        const std::vector<long> lower(host.begin(), host.end());
        const std::vector<nn::Scalar> packed(host.begin(), host.end());
        auto bounds = EX_UNWRAP(nn::upload_span(e, rows, 1, nn::Precision::F32, packed));
        auto graph = EX_UNWRAP(build_mask_graph({rows, seq}, {true, 0, seq, true}, true, -inf));
        const Vec x = rng.values(rows * seq, 1.0);
        auto xt = EX_UNWRAP(upload(e, rows, x));
        EX_TRY_CHECK(
            expect_mask(e, graph, std::array{xt, bounds}, rows, seq, seq, 0, lower, x, neg_inf));
        if (!(lower[0] == 0 && lower[2] == 0 && lower[3] == 3 && lower[4] == 3))
            EX_FAIL("[9e] document starts");

        // 同一个下界配 offset：下界之外还放宽上界，两者正交。
        auto wider = EX_UNWRAP(build_mask_graph({rows, seq}, {true, 2, seq, true}, true, -inf));
        EX_TRY_CHECK(
            expect_mask(e, wider, std::array{xt, bounds}, rows, seq, seq, 2, lower, x, neg_inf));
    }

    // (f) 敌意下界（越过上界/越界）：钳位后每行**至少留一列**，不会整行填 -inf。
    {
        const std::size_t seq = 4, rows = 4;
        const std::vector<nn::Scalar> packed{9, 9, -3, 9};
        auto bounds = EX_UNWRAP(nn::upload_span(e, rows, 1, nn::Precision::F32, packed));
        auto graph = EX_UNWRAP(build_mask_graph({rows, seq}, {true, 0, seq, true}, true, -inf));
        const Vec x = rng.values(rows * seq, 1.0);
        auto xt = EX_UNWRAP(upload(e, rows, x));
        const std::vector<long> lower{9, 9, -3, 9};
        EX_TRY_CHECK(
            expect_mask(e, graph, std::array{xt, bounds}, rows, seq, seq, 0, lower, x, neg_inf));
        // 每行可见数 ≥ 1：逐行统计有限元素。
        auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{xt, bounds}));
        auto out = EX_UNWRAP(
            download(e, run.tensor(static_cast<nn::TensorGraph::Index>(graph->node_count() - 1))));
        for (std::size_t r = 0; r < rows; ++r)
        {
            std::size_t visible = 0;
            for (std::size_t c = 0; c < seq; ++c)
                if (out[r * seq + c] == out[r * seq + c]) ++visible;
            if (visible == 0) EX_FAIL("[9f] a visibility band must never be empty");
        }
    }

    // (g) 声明层/结构层拒绝：非法文档边界在进入计算前被拒；几何非法在发射前被拒。
    {
        const std::vector<std::size_t> unsorted{0, 2, 1};
        if (nn::visibility_lower_bounds(3, 3, 3, unsorted))
            EX_FAIL("[9g] non-monotonic documents accepted");
        const std::vector<std::size_t> short_ids{0, 0};
        if (nn::visibility_lower_bounds(3, 3, 3, short_ids)) EX_FAIL("[9g] short id list accepted");
        const std::vector<std::size_t> ok{0, 0, 1};
        if (nn::visibility_lower_bounds(4, 3, 3, ok)) EX_FAIL("[9g] partial row blocks accepted");

        nn::TensorGraphRecorder rec;
        auto x = EX_UNWRAP(rec.input({4, 4}));
        auto lo = EX_UNWRAP(rec.input({4, 1}));
        auto wide = EX_UNWRAP(rec.input({4, 2}));
        const auto before = rec.emissions();
        if (rec.mask(x, {true, -1, 4, false}, -inf)) EX_FAIL("[9g] negative offset accepted");
        if (rec.mask(x, {true, 0, 0, false}, -inf)) EX_FAIL("[9g] zero query block accepted");
        if (rec.mask(x, {true, 0, 5, false}, -inf)) EX_FAIL("[9g] oversized query block accepted");
        if (rec.mask(x, {true, 0, 4, true}, -inf))
            EX_FAIL("[9g] documents without bounds accepted");
        if (rec.mask(x, {true, 0, 4, false}, -inf, lo)) EX_FAIL("[9g] stray bounds accepted");
        if (rec.mask(x, {true, 0, 4, true}, std::numeric_limits<nn::Scalar>::quiet_NaN(), lo))
            EX_FAIL("[9g] NaN fill accepted");
        nn::TensorGraph::MaskSpec bad_docs{true, 0, 4, true};
        if (rec.mask(x, bad_docs, -inf, wide)) EX_FAIL("[9g] non-column bounds accepted");
        if (rec.emissions() != before) EX_FAIL("[9g] a rejected mask emitted a node");
    }

    // (h) 掩码的拉回 = 同一可见域、填充 0；可见值与存储版本在求导前后不变。
    {
        const std::size_t seq = 4, rows = 4;
        const std::vector<std::size_t> docs{0, 0, 3, 3};
        auto host = EX_UNWRAP(nn::visibility_lower_bounds(rows, seq, seq, docs));
        const std::vector<nn::Scalar> packed(host.begin(), host.end());
        auto bounds = EX_UNWRAP(nn::upload_span(e, rows, 1, nn::Precision::F32, packed));
        const std::vector<long> lower(host.begin(), host.end());

        nn::TensorGraphRecorder rec;
        auto x = EX_UNWRAP(rec.input({rows, seq}));
        auto bl = EX_UNWRAP(rec.input({rows, 1}));
        auto y = EX_UNWRAP(rec.mask(x, {true, 0, seq, true}, -inf, bl));
        auto graph = EX_UNWRAP(rec.seal());

        Vec xv = rng.values(rows * seq, 1.5);
        const Vec gv = rng.values(rows * seq, 1.0);
        auto xt = EX_UNWRAP(upload(e, rows, xv));
        auto seed = EX_UNWRAP(upload(e, rows, gv));
        const auto x_epoch = xt.write_epoch();
        const Vec stored = EX_UNWRAP(download(e, xt)); // f32 口径（与上传值比较）
        auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{xt, bounds}));
        const auto y_epoch = run.tensor(y.id()).write_epoch();

        // 拉回读的就是运行时下界（文档模式）：纯因果掩码则一个保存值都不需要。
        nn::TensorGraphRecorder pure;
        auto px = EX_UNWRAP(pure.input({rows, seq}));
        auto py = EX_UNWRAP(pure.mask(px, {true, 0, seq, false}, -inf));
        auto pgraph = EX_UNWRAP(pure.seal());
        auto pderiv = EX_UNWRAP(nn::TensorGraphDerivative::build(*pgraph, py, std::array{px}));
        if (!pderiv.saved().empty())
            EX_FAIL("[9h] a causal-only mask pullback must not save a forward value");

        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, std::array{x}));
        if (deriv.saved().size() != 1 || !(deriv.saved()[0] == bl))
            EX_FAIL("[9h] a document mask pullback rereads exactly the runtime lower bounds");
        auto grads = EX_UNWRAP(deriv.run(e, run, seed));
        // 独立参考：可见位置取上游，屏蔽位置是 0（掩码是线性的，中心差分与此同值）。
        Vec expect(rows * seq, 0.0);
        for (std::size_t r = 0; r < rows; ++r)
        {
            long a = 0, b = 0;
            visible_span(r, seq, seq, 0, lower[r], a, b);
            for (long c = a; c <= b; ++c)
                expect[r * seq + static_cast<std::size_t>(c)] =
                    gv[r * seq + static_cast<std::size_t>(c)];
        }
        auto got = EX_UNWRAP(download(e, (grads)[0]));
        for (std::size_t i = 0; i < expect.size(); ++i)
            if (!(std::abs(got[i] - expect[i]) < 2e-5))
                EX_FAIL("[9h] a masked position must receive no gradient");
        // 线性泛函的中心差分（h=1e-5）确认参考本身没写反。
        auto objective = [&]()
        {
            double total = 0.0;
            for (std::size_t r = 0; r < rows; ++r)
            {
                long a = 0, b = 0;
                visible_span(r, seq, seq, 0, lower[r], a, b);
                for (long c = a; c <= b; ++c)
                    total += xv[r * seq + static_cast<std::size_t>(c)] *
                             gv[r * seq + static_cast<std::size_t>(c)];
            }
            return total;
        };
        if (!check_gradient(e, (grads)[0], xv, objective)) EX_FAIL("[9h] mask pullback by FD");

        // 可见值 + 存储版本在求导前后不变（被读的绑定不得被反向改写）。
        if (xt.write_epoch() != x_epoch) EX_FAIL("[9h] the backward wrote its binding");
        if (run.tensor(y.id()).write_epoch() != y_epoch)
            EX_FAIL("[9h] the visible masked value changed version");
        auto after = EX_UNWRAP(download(e, xt));
        for (std::size_t i = 0; i < stored.size(); ++i)
            if (after[i] != stored[i]) EX_FAIL("[9h] the binding value changed");
    }
    return {};
}

// ── 词表投影（A03 表达式 1）：Z = W @ H，带标签与掩码的稀疏 CE ──────────────
// 独立 double 参考：逐位置算 softmax、按有效单位取均值，梯度按定义求和。
struct ProjectionRef
{
    Vec z; // (vocab, positions)
    Vec dlogits; // (vocab, positions)：CE 的均值种子
    Vec dw, dh, dw2; // 各自形状按行主序
    double loss_mean = 0.0;
    std::size_t units = 0;
};

ProjectionRef projection_reference(const Vec& w, const Vec& h, const Vec& w2, std::size_t vocab,
                                   std::size_t hidden, std::size_t pos,
                                   const std::vector<std::size_t>& labels,
                                   const std::vector<double>& mask, bool second_consumer)
{
    ProjectionRef r;
    r.z.assign(vocab * pos, 0.0);
    r.dlogits.assign(vocab * pos, 0.0);
    for (std::size_t t = 0; t < pos; ++t)
        for (std::size_t c = 0; c < vocab; ++c)
        {
            double acc = 0.0;
            for (std::size_t k = 0; k < hidden; ++k)
                acc += w[c * hidden + k] * h[k * pos + t];
            r.z[c * pos + t] = acc;
        }
    // 第二个消费者：Y = Z + Z·W2（Z 被消费两次，形状不变）。
    Vec dy(vocab * pos, 0.0);
    for (std::size_t t = 0; t < pos; ++t)
    {
        if (mask[t] < 0.5) continue;
        ++r.units;
        std::vector<double> row(vocab);
        double m = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < vocab; ++c)
        {
            double y = r.z[c * pos + t];
            if (second_consumer)
                for (std::size_t j = 0; j < pos; ++j)
                    y += r.z[c * pos + j] * w2[j * pos + t];
            row[c] = y;
            m = std::max(m, y);
        }
        double total = 0.0;
        for (double v : row)
            total += std::exp(v - m);
        const double lse = m + std::log(total);
        // 损失用 Y 的值：与 forward 的 (vocab,pos) logits 一致。
        double target = row[labels[t]];
        r.loss_mean += lse - target;
        for (std::size_t c = 0; c < vocab; ++c)
            dy[c * pos + t] = std::exp(row[c] - lse) - (c == labels[t] ? 1.0 : 0.0);
    }
    if (r.units)
    {
        r.loss_mean /= static_cast<double>(r.units);
        for (auto& v : dy)
            v /= static_cast<double>(r.units);
    }
    else r.loss_mean = 0.0;
    // dZ = dY + dY·W2ᵀ（第二个消费者的链式贡献）
    r.dlogits = dy;
    if (second_consumer)
    {
        r.dw2.assign(pos * pos, 0.0);
        for (std::size_t c = 0; c < vocab; ++c)
            for (std::size_t j = 0; j < pos; ++j)
            {
                double acc = 0.0;
                for (std::size_t t = 0; t < pos; ++t)
                    acc += dy[c * pos + t] * w2[j * pos + t];
                r.dlogits[c * pos + j] += acc;
                for (std::size_t t = 0; t < pos; ++t)
                    r.dw2[j * pos + t] += r.z[c * pos + j] * dy[c * pos + t];
            }
    }
    r.dw.assign(vocab * hidden, 0.0);
    r.dh.assign(hidden * pos, 0.0);
    for (std::size_t c = 0; c < vocab; ++c)
        for (std::size_t k = 0; k < hidden; ++k)
        {
            double acc = 0.0;
            for (std::size_t t = 0; t < pos; ++t)
                acc += r.dlogits[c * pos + t] * h[k * pos + t];
            r.dw[c * hidden + k] = acc;
        }
    for (std::size_t k = 0; k < hidden; ++k)
        for (std::size_t t = 0; t < pos; ++t)
        {
            double acc = 0.0;
            for (std::size_t c = 0; c < vocab; ++c)
                acc += w[c * hidden + k] * r.dlogits[c * pos + t];
            r.dh[k * pos + t] = acc;
        }
    return r;
}

bool close_enough(const Vec& got, const Vec& want, double tol, const char* what)
{
    if (got.size() != want.size())
    {
        std::fprintf(stderr, "%s: size %zu vs %zu\n", what, got.size(), want.size());
        return false;
    }
    for (std::size_t i = 0; i < want.size(); ++i)
        if (!(std::abs(got[i] - want[i]) <= tol * std::max(1.0, std::abs(want[i]))))
        {
            std::fprintf(stderr, "%s[%zu]: got %.9g want %.9g\n", what, i, got[i], want[i]);
            return false;
        }
    return true;
}

exstl::Result<void> vocab_projection(nn::ComputeEngine& e)
{
    Rng rng(0x5A03C1ull);
    const std::size_t vocabs[] = {3, 5, 13};
    const std::size_t hiddens[] = {2, 4, 7};
    const std::size_t positions[] = {1, 2, 4, 9};
    std::size_t combos = 0;
    for (const auto vocab : vocabs)
        for (const auto hidden : hiddens)
            for (const auto pos : positions)
            {
                // 数据：固定种子、非标准形状、掩码带洞（首尾各留至少一个有效位置）。
                const Vec w = rng.values(vocab * hidden, 1.0);
                const Vec h = rng.values(hidden * pos, 1.0);
                const Vec w2 = rng.values(pos * pos, 0.5);
                std::vector<std::size_t> labels(pos);
                std::vector<double> mask_f(pos);
                std::vector<nn::Scalar> mask(pos);
                for (std::size_t t = 0; t < pos; ++t)
                {
                    labels[t] = rng.pick(0, vocab - 1);
                    mask[t] = (rng.next() % 3 == 0) ? nn::Scalar{0} : nn::Scalar{1};
                    mask_f[t] = static_cast<double>(mask[t]);
                }
                mask[0] = nn::Scalar{1};
                mask_f[0] = 1.0;
                if (pos > 1)
                {
                    mask[pos - 1] = nn::Scalar{0}; // 尾位置无效：均值只按有效单位
                    mask_f[pos - 1] = 0.0;
                }

                for (int variant = 0; variant < 3; ++variant)
                {
                    // variant 0 = 显式取回 Z；1 = 另一个消费者读 Z（两条 Z 都保持可见与版本）；
                    // 2 = Z 仅供损失（同一结构，看的是保存集与可见性断言）。
                    const bool second = variant == 1;
                    const auto ref =
                        projection_reference(w, h, w2, vocab, hidden, pos, labels, mask_f, second);
                    nn::TensorGraphRecorder rec;
                    auto wv = EX_UNWRAP(rec.input({vocab, hidden}));
                    auto hv = EX_UNWRAP(rec.input({hidden, pos}));
                    auto z = EX_UNWRAP(rec.matmul(wv, hv));
                    if (!second)
                    {
                        auto graph = EX_UNWRAP(rec.seal());
                        auto wt = EX_UNWRAP(upload(e, vocab, w));
                        auto ht = EX_UNWRAP(upload(e, hidden, h));
                        auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wt, ht}));
                        const auto zt = run.tensor(z.id());
                        if (zt.rows() != vocab || zt.cols() != pos)
                            EX_FAIL("[10] the projection shape disagrees with its declaration");
                        // 所有形状先跑物化参考：Z 与 double 参考逐元素一致。
                        const Vec z_stored = EX_UNWRAP(download(e, zt));
                        if (!close_enough(z_stored, ref.z, 2e-5, "[10] Z"))
                            EX_FAIL("[10] the materialised projection disagrees with reference");

                        nn::CrossEntropyLoss loss;
                        std::size_t valid = 0;
                        auto total = EX_UNWRAP(loss.forward_sparse_sum(
                            e, zt, std::span<const std::size_t>(labels),
                            std::span<const nn::Scalar>(mask), vocab, valid));
                        auto seed = EX_UNWRAP(loss.backward());
                        if (valid != ref.units) EX_FAIL("[10] valid units");
                        auto total_v = EX_UNWRAP(download(e, total));
                        const double mean = valid ? -total_v[0] / static_cast<double>(valid) : 0.0;
                        if (!(std::abs(mean - ref.loss_mean) < 2e-5))
                        {
                            std::fprintf(stderr, "[10] loss mean %.9g want %.9g\n", mean,
                                         ref.loss_mean);
                            EX_FAIL("[10] loss disagrees with reference");
                        }
                        const auto epoch = zt.write_epoch();
                        auto deriv = EX_UNWRAP(
                            nn::TensorGraphDerivative::build(*graph, z, std::array{wv, hv}));
                        const auto saved = deriv.saved();
                        // Z 只供损失时它既不进保存集也不在反向里被读。
                        for (const auto& item : saved)
                            if (item == z) EX_FAIL("[10] a loss-only value was saved");
                        auto grads = EX_UNWRAP(deriv.run(e, run, seed));
                        if (!close_enough(EX_UNWRAP(download(e, (grads)[0])), ref.dw, 3e-4,
                                          "[10] dW") ||
                            !close_enough(EX_UNWRAP(download(e, (grads)[1])), ref.dh, 3e-4,
                                          "[10] dH"))
                            EX_FAIL("[10] projection gradients disagree with reference");
                        // 可见值 + 存储版本在求导前后不变。
                        if (zt.write_epoch() != epoch) EX_FAIL("[10] backward wrote the logits");
                        if (!close_enough(EX_UNWRAP(download(e, zt)), z_stored, 0.0,
                                          "[10] Z after"))
                            EX_FAIL("[10] a visible projection changed value");

                        // 只请求一侧（部分梯度）：dW 仍与完整参考一致，未请求的一侧代价不变。
                        auto only_w =
                            EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, z, std::array{wv}));
                        if (only_w.saved().size() != 1 || !(only_w.saved()[0] == hv))
                            EX_FAIL("[10] a partial request must save only the other operand");
                        auto gw_only = EX_UNWRAP(only_w.run(e, run, seed));
                        if (!close_enough(EX_UNWRAP(download(e, (gw_only)[0])), ref.dw, 3e-4,
                                          "[10] partial dW"))
                            EX_FAIL("[10] a partial request changed the gradient");
                        continue;
                    }
                    auto w2v = EX_UNWRAP(rec.input({pos, pos}));
                    auto mixed = EX_UNWRAP(rec.matmul(z, w2v));
                    auto y = EX_UNWRAP(rec.add(z, mixed));
                    auto graph = EX_UNWRAP(rec.seal());
                    auto wt = EX_UNWRAP(upload(e, vocab, w));
                    auto ht = EX_UNWRAP(upload(e, hidden, h));
                    auto w2t = EX_UNWRAP(upload(e, pos, w2));
                    auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{wt, ht, w2t}));
                    const auto zt = run.tensor(z.id());
                    const auto yt = run.tensor(y.id());
                    const Vec z_stored = EX_UNWRAP(download(e, zt));
                    if (!close_enough(z_stored, ref.z, 2e-5, "[10] Z (shared)"))
                        EX_FAIL("[10] the shared projection disagrees with reference");

                    nn::CrossEntropyLoss loss;
                    std::size_t valid = 0;
                    auto total = EX_UNWRAP(
                        loss.forward_sparse_sum(e, yt, std::span<const std::size_t>(labels),
                                                std::span<const nn::Scalar>(mask), vocab, valid));
                    auto seed = EX_UNWRAP(loss.backward());
                    if (valid != ref.units) EX_FAIL("[10] valid units (shared)");
                    auto total_v = EX_UNWRAP(download(e, total));
                    const double mean = valid ? -total_v[0] / static_cast<double>(valid) : 0.0;
                    if (!(std::abs(mean - ref.loss_mean) < 2e-5))
                        EX_FAIL("[10] loss disagrees with reference (shared)");

                    const auto z_epoch = zt.write_epoch();
                    const auto y_epoch = yt.write_epoch();
                    auto deriv = EX_UNWRAP(
                        nn::TensorGraphDerivative::build(*graph, y, std::array{wv, hv, w2v}));
                    // Z 被第二个消费者读了 ⇒ 它必须进保存集（反向要用它的值）。
                    const auto saved = deriv.saved();
                    bool z_saved = false;
                    for (const auto& item : saved)
                        if (item == z) z_saved = true;
                    if (!z_saved) EX_FAIL("[10] a shared value must be saved for its consumers");
                    auto grads = EX_UNWRAP(deriv.run(e, run, seed));
                    if (!close_enough(EX_UNWRAP(download(e, (grads)[0])), ref.dw, 3e-4,
                                      "[10] dW (shared)") ||
                        !close_enough(EX_UNWRAP(download(e, (grads)[1])), ref.dh, 3e-4,
                                      "[10] dH (shared)") ||
                        !close_enough(EX_UNWRAP(download(e, (grads)[2])), ref.dw2, 3e-4,
                                      "[10] dW2"))
                        EX_FAIL("[10] a second consumer's contribution is missing");
                    if (zt.write_epoch() != z_epoch || yt.write_epoch() != y_epoch)
                        EX_FAIL("[10] the shared value changed version");
                    if (!close_enough(EX_UNWRAP(download(e, zt)), z_stored, 0.0,
                                      "[10] Z (shared) after"))
                        EX_FAIL("[10] the shared value changed");
                }
                ++combos;
            }
    if (combos != 36) EX_FAIL("[10] expected 36 shape combinations");
    return {};
}

// ── 注意力（A03 表达式 2）：S = scale(Q·Kᵀ) → 可见域 → 行 softmax → 乘 V ────
// 这是**声明**：全部由图算子组合出来，反向由通用拉回规则导出（没有手写注意力反向）。
struct AttnDecl
{
    std::size_t seq = 0; // 查询块长度
    std::size_t keys = 0; // 键数（可 != seq：矩形网格）
    std::size_t dk = 0; // 每头宽度
    std::size_t bh = 0; // batch × heads（块数）
    double scale = 1.0;
    std::int32_t offset = 0;
    bool documents = false;
};

struct AttnGraph
{
    GraphPtr graph;
    GraphValue q, k, v, scores, masked, probs, out, bounds;
};

exstl::Result<AttnGraph> declare_attention(const AttnDecl& d)
{
    const nn::Scalar inf = -std::numeric_limits<nn::Scalar>::infinity();
    nn::TensorGraphRecorder rec;
    AttnGraph g;
    g.q = EX_UNWRAP(rec.input({d.bh * d.dk, d.seq}));
    g.k = EX_UNWRAP(rec.input({d.bh * d.dk, d.keys}));
    g.v = EX_UNWRAP(rec.input({d.bh * d.keys, d.dk}));
    const auto bh = static_cast<std::uint32_t>(d.bh);
    g.scores = EX_UNWRAP(rec.matmul(g.q, g.k, /*transpose_a=*/true, /*transpose_b=*/false, bh));
    auto scaled = EX_UNWRAP(rec.scale(g.scores, static_cast<nn::Scalar>(d.scale)));
    const nn::TensorGraph::MaskSpec spec{true, d.offset, d.seq, d.documents};
    if (d.documents)
    {
        g.bounds = EX_UNWRAP(rec.input({d.bh * d.seq, 1}));
        g.masked = EX_UNWRAP(rec.mask(scaled, spec, inf, g.bounds));
    }
    else g.masked = EX_UNWRAP(rec.mask(scaled, spec, inf));
    g.probs = EX_UNWRAP(rec.softmax_rows(g.masked));
    g.out = EX_UNWRAP(rec.matmul(g.probs, g.v, false, false, bh));
    g.graph = EX_UNWRAP(rec.seal());
    return g;
}

// 独立 double 参考：每个合法键只进一次分母、先减可见最大值、按可见域加权求和。
struct AttnRef
{
    Vec out; // (bh*seq, dk)
    Vec probs; // (bh*seq, keys)
    Vec dq; // (bh*dk, seq)
    Vec dk; // (bh*dk, keys)
    Vec dv; // (bh*keys, dk)
};

AttnRef attention_reference(const AttnDecl& d, const Vec& q, const Vec& k, const Vec& v,
                            const Vec& seed, const std::vector<long>& lower)
{
    AttnRef r;
    r.out.assign(d.bh * d.seq * d.dk, 0.0);
    r.probs.assign(d.bh * d.seq * d.keys, 0.0);
    r.dq.assign(d.bh * d.dk * d.seq, 0.0);
    r.dk.assign(d.bh * d.dk * d.keys, 0.0);
    r.dv.assign(d.bh * d.keys * d.dk, 0.0);
    std::vector<double> s(d.keys), p(d.keys), dp(d.keys), ds(d.keys);
    for (std::size_t b = 0; b < d.bh; ++b)
        for (std::size_t i = 0; i < d.seq; ++i)
        {
            const std::size_t row = b * d.seq + i;
            long lo = 0, hi = 0;
            visible_span(row, d.keys, d.seq, d.offset, lower.empty() ? 0 : lower[row], lo, hi);
            double m = -std::numeric_limits<double>::infinity();
            for (long j = lo; j <= hi; ++j)
            {
                double acc = 0.0;
                for (std::size_t c = 0; c < d.dk; ++c)
                    acc += q[(b * d.dk + c) * d.seq + i] *
                           k[(b * d.dk + c) * d.keys + static_cast<std::size_t>(j)];
                s[static_cast<std::size_t>(j)] = d.scale * acc;
                m = std::max(m, s[static_cast<std::size_t>(j)]);
            }
            double denom = 0.0;
            for (long j = lo; j <= hi; ++j)
            {
                p[static_cast<std::size_t>(j)] = std::exp(s[static_cast<std::size_t>(j)] - m);
                denom += p[static_cast<std::size_t>(j)];
            }
            for (long j = lo; j <= hi; ++j)
            {
                const auto jj = static_cast<std::size_t>(j);
                p[jj] /= denom;
                r.probs[row * d.keys + jj] = p[jj];
            }
            for (std::size_t c = 0; c < d.dk; ++c)
            {
                double acc = 0.0;
                for (long j = lo; j <= hi; ++j)
                    acc += p[static_cast<std::size_t>(j)] *
                           v[(b * d.keys + static_cast<std::size_t>(j)) * d.dk + c];
                r.out[row * d.dk + c] = acc;
            }
            // 反向：上游种子由测试提供，经同一可见域回到 Q/K/V。
            double dot = 0.0;
            for (long j = lo; j <= hi; ++j)
            {
                const auto jj = static_cast<std::size_t>(j);
                double acc = 0.0;
                for (std::size_t c = 0; c < d.dk; ++c)
                    acc += v[(b * d.keys + jj) * d.dk + c] * seed[row * d.dk + c];
                dp[jj] = acc;
                dot += p[jj] * acc;
                for (std::size_t c = 0; c < d.dk; ++c)
                    r.dv[(b * d.keys + jj) * d.dk + c] += p[jj] * seed[row * d.dk + c];
            }
            for (long j = lo; j <= hi; ++j)
            {
                const auto jj = static_cast<std::size_t>(j);
                ds[jj] = p[jj] * (dp[jj] - dot);
                for (std::size_t c = 0; c < d.dk; ++c)
                {
                    r.dq[(b * d.dk + c) * d.seq + i] +=
                        d.scale * ds[jj] * k[(b * d.dk + c) * d.keys + jj];
                    r.dk[(b * d.dk + c) * d.keys + jj] +=
                        d.scale * ds[jj] * q[(b * d.dk + c) * d.seq + i];
                }
            }
        }
    return r;
}

exstl::Result<void> attention(nn::ComputeEngine& e)
{
    Rng rng(0x5A77E7ull);

    // 形状集：多块（batch>1）、偏移、文档、矩形（键多/键少）、极短。
    struct Case
    {
        const char* name;
        AttnDecl decl;
        bool docs;
    };
    const Case cases[] = {
        {"square multi-block", {4, 4, 3, 2, 0.5773502691896258, 0, false}, false},
        {"offset", {3, 3, 2, 1, 0.7071067811865476, 1, false}, false},
        {"documents", {4, 4, 2, 2, 0.7071067811865476, 0, true}, true},
        {"keys beyond reach", {3, 5, 3, 2, 0.5773502691896258, 0, false}, false},
        {"keys shorter", {4, 2, 2, 3, 0.7071067811865476, 0, false}, false},
        {"length one", {1, 1, 1, 1, 1.0, 0, false}, false},
        {"one row many keys", {1, 3, 1, 3, 1.0, 0, false}, false},
        {"offset rectangle", {2, 4, 3, 2, 0.5773502691896258, 2, false}, false},
    };

    for (const auto& c : cases)
    {
        const auto& d = c.decl;
        Vec q = rng.values(d.bh * d.dk * d.seq, 1.0);
        Vec k = rng.values(d.bh * d.dk * d.keys, 1.0);
        Vec v = rng.values(d.bh * d.keys * d.dk, 1.0);
        const Vec seed = rng.values(d.bh * d.seq * d.dk, 1.0);
        std::vector<long> lower;
        if (c.docs)
        {
            // 文档划分（固定种子：把位置切成连续的几段）。
            std::vector<std::size_t> ids(d.seq, 0);
            std::size_t next = 1;
            for (std::size_t i = 1; i < d.seq; ++i)
                ids[i] = (rng.next() % 2 == 0) ? ids[i - 1] : next++;
            // 行块覆盖：bounds 逐 (块,位置) 展开。
            auto host = EX_UNWRAP(nn::visibility_lower_bounds(d.bh * d.seq, d.keys, d.seq, ids));
            lower.assign(host.begin(), host.end());
        }
        const auto ref = attention_reference(d, q, k, v, seed, lower);
        auto g = EX_UNWRAP(declare_attention(d));

        auto qt = EX_UNWRAP(upload(e, d.bh * d.dk, q));
        auto kt = EX_UNWRAP(upload(e, d.bh * d.dk, k));
        auto vt = EX_UNWRAP(upload(e, d.bh * d.keys, v));
        auto seed_t = EX_UNWRAP(upload(e, d.bh * d.seq, seed));
        std::vector<nn::Tensor> binds{qt, kt, vt};
        std::vector<nn::Scalar> lower_packed;
        if (c.docs)
        {
            lower_packed.assign(lower.begin(), lower.end());
            binds.push_back(
                EX_UNWRAP(nn::upload_span(e, d.bh * d.seq, 1, nn::Precision::F32, lower_packed)));
        }
        auto run = EX_UNWRAP(nn::execute_graph(*g.graph, e, binds));
        // 前向：O 与 P 逐元素对拍；被屏蔽位置的概率必须是精确 0。
        if (!close_enough(EX_UNWRAP(download(e, run.tensor(g.out.id()))), ref.out, 3e-4, "[11] O"))
            EX_FAIL("[11] the attention output disagrees with reference");
        const Vec probs = EX_UNWRAP(download(e, run.tensor(g.probs.id())));
        if (!close_enough(probs, ref.probs, 2e-5, "[11] P"))
            EX_FAIL("[11] the row distribution disagrees with reference");
        for (std::size_t r = 0; r < d.bh * d.seq; ++r)
            for (std::size_t j = 0; j < d.keys; ++j)
                if (ref.probs[r * d.keys + j] == 0.0 && probs[r * d.keys + j] != 0.0)
                    EX_FAIL("[11] an invisible key must receive exactly zero probability");
        for (double value : probs)
            if (!std::isfinite(value)) EX_FAIL("[11] a probability is not finite");

        // 可见系数与 P 的存储版本在求导前后不变。
        const auto p_epoch = run.tensor(g.probs.id()).write_epoch();
        const std::array<GraphValue, 3> targets{g.q, g.k, g.v};
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*g.graph, g.out, targets));
        auto grads = EX_UNWRAP(deriv.run(e, run, seed_t));
        if (!close_enough(EX_UNWRAP(download(e, (grads)[0])), ref.dq, 3e-4, "[11] dQ") ||
            !close_enough(EX_UNWRAP(download(e, (grads)[1])), ref.dk, 3e-4, "[11] dK") ||
            !close_enough(EX_UNWRAP(download(e, (grads)[2])), ref.dv, 3e-4, "[11] dV"))
            EX_FAIL("[11] attention gradients disagree with reference");
        if (run.tensor(g.probs.id()).write_epoch() != p_epoch)
            EX_FAIL("[11] the backward wrote the visible row distribution");

        // 中心差分抽查**参考本身**（double、h=1e-5）：参考的前向 vs 参考的反向。
        // 图的 O 已与参考逐元素对拍、图的反向也已与参考对拍 ⇒ 这条链把"参考的导数
        // 规则写反"也排除掉（f32 前向做差分只会被自身的舍入噪声淹没）。
        {
            constexpr double h = 1e-5;
            const auto ref_objective = [&](const Vec& qq, const Vec& kk2, const Vec& vv) -> double
            {
                const auto r2 = attention_reference(d, qq, kk2, vv, seed, lower);
                double total = 0.0;
                for (std::size_t i = 0; i < seed.size(); ++i)
                    total += seed[i] * r2.out[i];
                return total;
            };
            const auto probe = [&](const Vec& base, std::size_t index, const nn::Tensor& got,
                                   const Vec& want, const char* what, int which)
            {
                auto actual = download(e, got);
                if (!actual) return false;
                const double saved = base[index];
                Vec up_v = base, down_v = base;
                up_v[index] = saved + h;
                down_v[index] = saved - h;
                const double up = which == 0   ? ref_objective(up_v, k, v)
                                  : which == 1 ? ref_objective(q, up_v, v)
                                               : ref_objective(q, k, up_v);
                const double down = which == 0   ? ref_objective(down_v, k, v)
                                    : which == 1 ? ref_objective(q, down_v, v)
                                                 : ref_objective(q, k, down_v);
                const double fd = (up - down) / (2 * h);
                if (!(std::abs(fd - want[index]) < 2e-5))
                {
                    std::fprintf(stderr, "[11] reference %s[%zu] analytic %.9g fd %.9g (%s)\n",
                                 what, index, want[index], fd, c.name);
                    return false;
                }
                if (!(std::abs((*actual)[index] - fd) < 3e-4))
                {
                    std::fprintf(stderr, "[11] %s[%zu] graph %.9g fd %.9g (%s)\n", what, index,
                                 (*actual)[index], fd, c.name);
                    return false;
                }
                return true;
            };
            if (!probe(q, (q.size() / 3) % q.size(), (grads)[0], ref.dq, "dQ", 0) ||
                !probe(k, (d.dk / 2) * d.keys + (d.keys - 1), (grads)[1], ref.dk, "dK", 1) ||
                !probe(v, (d.keys - 1) * d.dk + (d.dk / 2), (grads)[2], ref.dv, "dV", 2))
                EX_FAIL("[11] a gradient disagrees with the finite difference of the forward");
        }

        // 完全不可见的键：对任何行都无贡献（概率、dV、dK 全为精确 0，O 的对应行不受影响）。
        if (std::string_view(c.name) == "keys beyond reach")
        {
            auto dv = EX_UNWRAP(download(e, (grads)[2]));
            auto dk = EX_UNWRAP(download(e, (grads)[1]));
            const std::size_t invisible = d.keys - 1; // 键 4 超出所有行的上界
            for (std::size_t b = 0; b < d.bh; ++b)
                for (std::size_t c = 0; c < d.dk; ++c)
                {
                    if (dv[(b * d.keys + invisible) * d.dk + c] != 0.0)
                        EX_FAIL("[11] an invisible key must get zero dV");
                    if (dk[(b * d.dk + c) * d.keys + invisible] != 0.0)
                        EX_FAIL("[11] an invisible key must get zero dK");
                }
            // 改这个键的 V 行：所有可见行（O 的每一行）逐位不变。
            Vec v2 = v;
            for (std::size_t b = 0; b < d.bh; ++b)
                for (std::size_t c = 0; c < d.dk; ++c)
                    v2[(b * d.keys + invisible) * d.dk + c] += 3.5;
            auto v2t = EX_UNWRAP(upload(e, d.bh * d.keys, v2));
            std::vector<nn::Tensor> b2{qt, kt, v2t};
            auto run2 = EX_UNWRAP(nn::execute_graph(*g.graph, e, b2));
            if (!EX_UNWRAP(same_bits(e, run2.tensor(g.out.id()), run.tensor(g.out.id()))))
                EX_FAIL("[11] an invisible key's V row changed the output");
        }
        std::printf("[11] %-18s bh=%zu seq=%zu keys=%zu dk=%zu\n", c.name, d.bh, d.seq, d.keys,
                    d.dk);
    }

    // 敌意文档下界（越过上界）：钳位保证每行至少一个可见键 ⇒ 输出有限，不会吞 NaN。
    {
        AttnDecl d{3, 3, 2, 1, 0.7071067811865476, 0, true};
        auto g = EX_UNWRAP(declare_attention(d));
        Vec q = rng.values(d.bh * d.dk * d.seq, 1.0);
        Vec k = rng.values(d.bh * d.dk * d.keys, 1.0);
        Vec v = rng.values(d.bh * d.keys * d.dk, 1.0);
        std::vector<nn::Scalar> bad{9, -5, 9};
        auto qt = EX_UNWRAP(upload(e, d.bh * d.dk, q));
        auto kt = EX_UNWRAP(upload(e, d.bh * d.dk, k));
        auto vt = EX_UNWRAP(upload(e, d.bh * d.keys, v));
        auto bt = EX_UNWRAP(nn::upload_span(e, d.bh * d.seq, 1, nn::Precision::F32, bad));
        auto run = EX_UNWRAP(nn::execute_graph(*g.graph, e, std::array{qt, kt, vt, bt}));
        auto out = EX_UNWRAP(download(e, run.tensor(g.out.id())));
        auto probs = EX_UNWRAP(download(e, run.tensor(g.probs.id())));
        for (double x : out)
            if (!std::isfinite(x)) EX_FAIL("[11] an out-of-domain bound produced a non-finite O");
        for (double x : probs)
            if (!std::isfinite(x)) EX_FAIL("[11] an out-of-domain bound produced NaN in P");
        for (std::size_t r = 0; r < d.bh * d.seq; ++r)
        {
            double sum = 0.0;
            for (std::size_t j = 0; j < d.keys; ++j)
                sum += probs[r * d.keys + j];
            if (!(std::abs(sum - 1.0) < 2e-5))
                EX_FAIL("[11] every row must keep a normalised distribution");
        }
    }

    // 声明/结构拒绝：空键数、零行块、文档 id 非连续都在进入之前被拒。
    {
        nn::TensorGraphRecorder rec;
        auto q = EX_UNWRAP(rec.input({2, 3}));
        static_cast<void>(q);
        if (nn::TensorGraph::Shape{2, 0}.valid()) EX_FAIL("[11] empty key count accepted");
        if (rec.input({2, 0})) EX_FAIL("[11] empty key binding accepted");
        const std::vector<std::size_t> bad_ids{0, 2, 1, 2};
        if (nn::visibility_lower_bounds(4, 4, 4, bad_ids))
            EX_FAIL("[11] non-contiguous documents accepted");
    }
    return {};
}

// ── 共享权重（A03 第三个组合）：同一权重用于编码与转置解码，再带残差 ──────────
//   enc = W·x    (d, N)
//   dec = Wᵀ·enc (d, N)
//   y   = dec + x
// 两个使用点对 dW 的局部贡献各自可算，参数只接收它们的和，并且一个 update 只写一次。
exstl::Result<nn::TensorTape::Value> encode_decode(nn::TensorTape& tape,
                                                   const nn::TensorTape::Value& input,
                                                   const nn::TensorTape::Value& weight)
{
    EX_TRY(encoded, tape.matmul(weight, input));
    EX_TRY(decoded, tape.matmul(weight, *encoded, /*transpose_a=*/true));
    EX_TRY(out, tape.add(*decoded, input));
    return out;
}

struct SharedRef
{
    Vec enc; // (d, N)
    Vec dlogits; // (d, N)：CE 的均值种子
    Vec dec_term; // dW 中来自 dec = Wᵀ·enc 的贡献（(d,d) 行主序）
    Vec enc_term; // dW 中来自 enc = W·x 的贡献
    Vec dw; // 两个使用点之和
    Vec dx; // 残差 + 编码两条路径
    double loss_mean = 0.0;
    std::size_t units = 0;
};

SharedRef shared_reference(const Vec& w, const Vec& x, std::size_t d, std::size_t pos,
                           const std::vector<std::size_t>& labels, const std::vector<double>& mask)
{
    SharedRef r;
    r.enc.assign(d * pos, 0.0);
    r.dlogits.assign(d * pos, 0.0);
    for (std::size_t t = 0; t < pos; ++t)
        for (std::size_t i = 0; i < d; ++i)
        {
            double acc = 0.0;
            for (std::size_t k = 0; k < d; ++k)
                acc += w[i * d + k] * x[k * pos + t];
            r.enc[i * pos + t] = acc;
        }
    for (std::size_t t = 0; t < pos; ++t)
    {
        if (mask[t] < 0.5) continue;
        ++r.units;
        std::vector<double> y(d);
        double m = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < d; ++c)
        {
            double acc = x[c * pos + t]; // 残差
            for (std::size_t j = 0; j < d; ++j)
                acc += w[j * d + c] * r.enc[j * pos + t];
            y[c] = acc;
            m = std::max(m, acc);
        }
        double total = 0.0;
        for (double v : y)
            total += std::exp(v - m);
        const double lse = m + std::log(total);
        r.loss_mean += lse - y[labels[t]];
        for (std::size_t c = 0; c < d; ++c)
            r.dlogits[c * pos + t] = std::exp(y[c] - lse) - (c == labels[t] ? 1.0 : 0.0);
    }
    if (r.units)
    {
        r.loss_mean /= static_cast<double>(r.units);
        for (auto& v : r.dlogits)
            v /= static_cast<double>(r.units);
    }
    else r.loss_mean = 0.0;
    // denc = W·dlogits（dec = Wᵀ·enc 的链式项）；dW 的两个使用点分别是
    //   dec 处：enc ⊗ dlogits（(j,i) 累加 enc[j]·dlogits[i]）
    //   enc 处：denc ⊗ x    （(i,k) 累加 denc[i]·x[k]）
    Vec denc(d * pos, 0.0);
    for (std::size_t j = 0; j < d; ++j)
        for (std::size_t t = 0; t < pos; ++t)
        {
            double acc = 0.0;
            for (std::size_t c = 0; c < d; ++c)
                acc += w[j * d + c] * r.dlogits[c * pos + t];
            denc[j * pos + t] = acc;
        }
    r.dec_term.assign(d * d, 0.0);
    r.enc_term.assign(d * d, 0.0);
    for (std::size_t j = 0; j < d; ++j)
        for (std::size_t i = 0; i < d; ++i)
        {
            double acc = 0.0;
            for (std::size_t t = 0; t < pos; ++t)
                acc += r.enc[j * pos + t] * r.dlogits[i * pos + t];
            r.dec_term[j * d + i] = acc;
        }
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t k = 0; k < d; ++k)
        {
            double acc = 0.0;
            for (std::size_t t = 0; t < pos; ++t)
                acc += denc[i * pos + t] * x[k * pos + t];
            r.enc_term[i * d + k] = acc;
        }
    r.dw.assign(d * d, 0.0);
    for (std::size_t i = 0; i < d * d; ++i)
        r.dw[i] = r.dec_term[i] + r.enc_term[i];
    r.dx.assign(d * pos, 0.0);
    for (std::size_t k = 0; k < d; ++k)
        for (std::size_t t = 0; t < pos; ++t)
        {
            double acc = r.dlogits[k * pos + t]; // 残差路径
            for (std::size_t i = 0; i < d; ++i)
                acc += w[i * d + k] * denc[i * pos + t];
            r.dx[k * pos + t] = acc;
        }
    return r;
}

exstl::Result<void> shared_weight(nn::ComputeEngine& e)
{
    Rng rng(0x5A11EDull);
    const std::size_t d = 3, pos = 4;
    const Vec w0 = rng.values(d * d, 1.0);
    const Vec xv = rng.values(d * pos, 1.0);
    std::vector<std::size_t> labels(pos);
    std::vector<double> mask_f(pos);
    std::vector<nn::Scalar> mask(pos);
    for (std::size_t t = 0; t < pos; ++t)
    {
        labels[t] = rng.pick(0, d - 1);
        mask[t] = (t % 3 == 2) ? nn::Scalar{0} : nn::Scalar{1};
        mask_f[t] = static_cast<double>(mask[t]);
    }
    mask[0] = nn::Scalar{1};
    mask_f[0] = 1.0;
    const auto ref = shared_reference(w0, xv, d, pos, labels, mask_f);

    // (a) 图级：两个使用点的局部贡献之和就是参数的梯度（不是其中一个、也不是两倍）。
    {
        nn::TensorGraphRecorder rec;
        auto x = EX_UNWRAP(rec.input({d, pos}));
        auto w = EX_UNWRAP(rec.input({d, d}));
        auto enc = EX_UNWRAP(rec.matmul(w, x));
        auto dec = EX_UNWRAP(rec.matmul(w, enc, true, false));
        auto y = EX_UNWRAP(rec.add(dec, x));
        auto graph = EX_UNWRAP(rec.seal());
        if (!close_enough(
                EX_UNWRAP(download(
                    e, EX_UNWRAP(nn::execute_graph(*graph, e,
                                                   std::array{EX_UNWRAP(upload(e, d, xv)),
                                                              EX_UNWRAP(upload(e, d, w0))}))
                           .tensor(enc.id()))),
                ref.enc, 2e-5, "[12] enc"))
            EX_FAIL("[12] the encoding disagrees with reference");

        auto xt = EX_UNWRAP(upload(e, d, xv));
        auto wt = EX_UNWRAP(upload(e, d, w0));
        auto run = EX_UNWRAP(nn::execute_graph(*graph, e, std::array{xt, wt}));
        auto seed = EX_UNWRAP(upload(e, d, rng.values(d * pos, 1.0))); // 上游由测试提供
        auto deriv = EX_UNWRAP(nn::TensorGraphDerivative::build(*graph, y, std::array{w, x}));
        auto grads = EX_UNWRAP(deriv.run(e, run, seed));
        const Vec gwa = EX_UNWRAP(download(e, (grads)[0]));
        const Vec gxa = EX_UNWRAP(download(e, (grads)[1]));
        // 同一组上游种子在 double 里重算（两个使用点分别累加后相加）。
        Vec seed_v(d * pos);
        {
            auto host = EX_UNWRAP(download(e, seed));
            for (std::size_t i = 0; i < seed_v.size(); ++i)
                seed_v[i] = host[i];
        }
        // 用种子替换 CE 种子：直接按定义重算两份贡献。
        auto terms = [&](const Vec& seeds, const Vec& wv, const Vec& xw)
        {
            SharedRef r;
            r.dec_term.assign(d * d, 0.0);
            r.enc_term.assign(d * d, 0.0);
            Vec enc(d * pos, 0.0), denc(d * pos, 0.0);
            for (std::size_t t = 0; t < pos; ++t)
                for (std::size_t i = 0; i < d; ++i)
                {
                    double acc = 0.0;
                    for (std::size_t k = 0; k < d; ++k)
                        acc += wv[i * d + k] * xw[k * pos + t];
                    enc[i * pos + t] = acc;
                }
            for (std::size_t j = 0; j < d; ++j)
                for (std::size_t t = 0; t < pos; ++t)
                {
                    double acc = 0.0;
                    for (std::size_t c = 0; c < d; ++c)
                        acc += wv[j * d + c] * seeds[c * pos + t];
                    denc[j * pos + t] = acc;
                }
            for (std::size_t j = 0; j < d; ++j)
                for (std::size_t i = 0; i < d; ++i)
                {
                    double acc = 0.0;
                    for (std::size_t t = 0; t < pos; ++t)
                        acc += enc[j * pos + t] * seeds[i * pos + t];
                    r.dec_term[j * d + i] = acc;
                }
            for (std::size_t i = 0; i < d; ++i)
                for (std::size_t k = 0; k < d; ++k)
                {
                    double acc = 0.0;
                    for (std::size_t t = 0; t < pos; ++t)
                        acc += denc[i * pos + t] * xw[k * pos + t];
                    r.enc_term[i * d + k] = acc;
                }
            r.dw.assign(d * d, 0.0);
            for (std::size_t i = 0; i < d * d; ++i)
                r.dw[i] = r.dec_term[i] + r.enc_term[i];
            r.dx.assign(d * pos, 0.0);
            for (std::size_t k = 0; k < d; ++k)
                for (std::size_t t = 0; t < pos; ++t)
                {
                    double acc = seeds[k * pos + t];
                    for (std::size_t i = 0; i < d; ++i)
                        acc += wv[i * d + k] * denc[i * pos + t];
                    r.dx[k * pos + t] = acc;
                }
            return r;
        }(seed_v, w0, xv);
        if (!close_enough(gwa, terms.dw, 3e-4, "[12] dW (shared sites)"))
            EX_FAIL("[12] the shared weight's gradient is not the sum of its use sites");
        if (!close_enough(gxa, terms.dx, 3e-4, "[12] dX"))
            EX_FAIL("[12] the residual path's input gradient disagrees");
        // 只有 dec 使用点或只有 enc 使用点的贡献都**不能**单独解释总梯度。
        const auto differs = [](const Vec& a, const Vec& b)
        {
            double worst = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i)
                worst = std::max(worst, std::abs(a[i] - b[i]));
            return worst > 1e-3;
        };
        if (!differs(gwa, terms.dec_term) || !differs(gwa, terms.enc_term))
            EX_FAIL("[12] one use site alone explains the shared gradient");
    }

    // (b) 会话路径：一个 update 只写一次参数（写两次会得到 2·lr·g）。
    {
        nn::Model model(e);
        auto layer = std::make_unique<nn::ExpressionLayer>(d, d);
        EX_TRY_CHECK(layer->set_declaration(&encode_decode));
        {
            std::vector<nn::Scalar> packed(w0.begin(), w0.end());
            EX_TRY_CHECK(layer->set_initial_weight(std::span<const nn::Scalar>(packed)));
        }
        EX_TRY_CHECK(model.add_layer(std::move(layer)));
        nn::TrainingConfig cfg;
        cfg.optimizer = "sgd";
        cfg.lr = 0.1f;
        cfg.weight_decay = 0.0f;
        cfg.grad_accum_steps = 1;
        auto session = EX_UNWRAP(nn::TrainingSession::create(std::move(model), cfg));
        if (session.model().parameters().size() != 1)
            EX_FAIL("[12] the shared weight must stay a single parameter");
        if (session.model().param_gradients().size() != 1)
            EX_FAIL("[12] the shared weight must have a single gradient slot");

        auto step = [&]() -> exstl::Result<Vec>
        {
            auto input = EX_UNWRAP(upload(e, d, xv));
            nn::CrossEntropyLoss loss;
            nn::TrainingStepOptions opts;
            opts.lr = 0.1f;
            opts.normalization_units = 1; // 回调给的就是均值梯度：不再二次缩放
            auto report = EX_UNWRAP(session.train_step(
                input, opts,
                [&](nn::Model& inner, nn::ComputeEngine& eng,
                    const nn::Tensor& in) -> exstl::Result<nn::TrainingStepOutput>
                {
                    EX_TRY(logits, inner.forward(in));
                    std::size_t units = 0;
                    EX_TRY(loss_sum, loss.forward_sparse_sum(
                                         eng, *logits, std::span<const std::size_t>(labels),
                                         std::span<const nn::Scalar>(mask), d, units));
                    // 交出的是**种子**：模型的反向由会话按自己的事务顺序调用，
                    // 测试不从回调里干预（A01 的接入契约）。
                    EX_TRY(seed, loss.backward());
                    return nn::TrainingStepOutput{std::move(*seed), 1, std::move(*loss_sum), units};
                }));
            if (report.microsteps_accumulated != 1) EX_FAIL("[12] accumulation count");
            if (!report.loss_sum.valid()) EX_FAIL("[12] the session dropped the loss");
            return download(e, session.model().parameters()[0].get());
        };

        // 第一步：参考在 w0 处算出的 CE 均值梯度。
        const double lr = 0.1;
        const Vec first = EX_UNWRAP(step());
        Vec expect1(d * d);
        for (std::size_t i = 0; i < d * d; ++i)
            expect1[i] = w0[i] - lr * ref.dw[i];
        if (!close_enough(first, expect1, 3e-4, "[12] W after one step"))
            EX_FAIL("[12] one update must apply the shared gradient exactly once");

        // 第二步：参考在第一步之后的权重处重算（非零初态掩盖不了断路）。
        const auto ref2 = shared_reference(expect1, xv, d, pos, labels, mask_f);
        const Vec second = EX_UNWRAP(step());
        Vec expect2(d * d);
        for (std::size_t i = 0; i < d * d; ++i)
            expect2[i] = expect1[i] - lr * ref2.dw[i];
        if (!close_enough(second, expect2, 3e-4, "[12] W after two steps"))
            EX_FAIL("[12] the second update must also write the parameter exactly once");
        if (session.state().optimizer_step != 2) EX_FAIL("[12] optimizer step count");
    }
    return {};
}

exstl::Result<void> device_domain(nn::ComputeEngine& gpu)
{
    // 只在 GPU 变体里跑：CPU 张量绑到 GPU 图上必须被拒绝（设备域不符）。
    auto cpu = nn::create_cpu_engine();
    if (!cpu) EX_FAIL("cpu engine unavailable");
    const Vec wv{0.5, -1, 0.25, 2, -0.5, 0.75}, xv{1, -0.25, 0.5, -2, 1.5, 0.25};
    auto wt = EX_UNWRAP(upload(*cpu, 2, wv));
    auto xt = EX_UNWRAP(upload(*cpu, 3, xv));
    nn::TensorGraphRecorder rec;
    auto w = EX_UNWRAP(rec.input({2, 3}));
    auto x = EX_UNWRAP(rec.input({3, 2}));
    auto y = EX_UNWRAP(rec.matmul(w, x));
    auto graph = EX_UNWRAP(rec.seal());
    if (nn::execute_graph(*graph, gpu, std::array{wt, xt}))
        EX_FAIL("cross-device binding accepted");
    return {};
}
} // namespace

int main(int argc, char** argv)
{
    std::cout << std::unitbuf;
    std::shared_ptr<nn::ComputeEngine> engine;
    bool gpu = false;
    if (argc == 2 && std::string_view(argv[1]) == "--gpu")
    {
#ifdef NN_GPU_ENGINE
        engine = nn::create_gpu_engine("");
#endif
        if (!engine) return 77;
        gpu = true;
    }
    else engine = nn::create_cpu_engine();

    using Case = exstl::Result<void> (*)(nn::ComputeEngine&);
    struct Entry
    {
        const char* name;
        Case run;
    };
    const Entry cases[] = {{"statement_modes", statement_modes},
                           {"contractions", contractions},
                           {"elementary", elementary},
                           {"boundary", boundary},
                           {"save_set", save_set},
                           {"capture_replay", capture_replay},
                           {"rejections", rejections},
                           {"tape_delegation", tape_delegation},
                           {"mask_domain", mask_domain},
                           {"vocab_projection", vocab_projection},
                           {"attention", attention},
                           {"shared_weight", shared_weight}};
    for (const auto& item : cases)
    {
        std::cout << "[run] " << item.name << '\n';
        auto result = item.run(*engine);
        if (!result)
        {
            std::fprintf(stderr, "%s\n", result.error().message.c_str());
            return 1;
        }
    }
    if (gpu)
    {
        auto result = device_domain(*engine);
        if (!result)
        {
            std::fprintf(stderr, "%s\n", result.error().message.c_str());
            return 1;
        }
    }
    return 0;
}
