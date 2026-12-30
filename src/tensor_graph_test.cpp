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
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <exstl/error_macros.hpp>
import nn.engine;
import nn.expr;
import nn.loss;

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
            x.transpose_b != y.transpose_b || x.factor != y.factor || x.fill != y.fill)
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
    const Case cases[] = {statement_modes, contractions,   elementary, boundary,
                          save_set,        capture_replay, rejections, tape_delegation};
    for (auto test : cases)
    {
        auto result = test(*engine);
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
