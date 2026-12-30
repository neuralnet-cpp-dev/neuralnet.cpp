#pragma once

// 可派生、可解释、可捕获的一阶自动微分表达（A02）。
//
// 三层边界：
//   · `TensorGraph` 只描述**结构**：操作、操作数下标、属性与形状。它不存任何一次
//     运行的 Tensor 句柄、Tape 地址或临时宿主指针，因此可以被冻结、比对、重放。
//   · `TensorGraphRecorder` 是唯一前端：同一份发射代码既可只记录（无引擎），也可
//     边记录边求值（即时）。每个操作的数学只有一处（`detail::evaluate_graph_node`），
//     局部拉回规则也只有一处（`TensorGraphDerivative::build` 的 switch），因此不存在
//     "解释一份、图一份"的重复实现。
//   · `TensorGraphDerivative` 把求导变成**一次性的建程序**：拉回规则只向同一套发射器
//     （matmul / add / scale / 边界原语）发出操作，得到的反向程序由同一个解释器
//     （`execute_graph`）执行 ⇒ 记录器与解释器消费同一份导数表达；第二步重放既不再
//     建前向图，也不再求导。
//
// 前向值的用途（导数的输入由**拉回规则读了谁**决定，不另设声明）：
//   · `Input`：外部绑定（参数 / 当批激活），既不可重算也无保存意义；
//   · 计算节点的输出：反向按需保存——matmul 拉回读两侧操作数、行 softmax 拉回读自己
//     的输出 P、add / scale / 三角掩码拉回只读上游，故它们的输出不进入保存集。
// 保存值"用到才取"，取时记下该张量当时的写版本；反向执行前逐个复核，因此"前向后
// 有人改写了保存值"在最早可行处报错，而不是静默算错。
//
// 本层只做结构、调度与求导：算子仍全部委托引擎（matmul / dsl::compute），与
// `TensorTape` 原有调用面逐字相同，不新增设备路径，也不复制引擎 IR。
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "tensor_math.hpp"

namespace nn
{

// 建图 / 求导 / 解释执行的累计计数。前向图与它的导数程序**共享同一份**，
// 所以"第二步只重放"可以直接用计数证明（四个计数在重放窗口里零增量）。
struct TensorGraphCounters
{
    std::uint64_t emissions = 0;            // 前向前端发射的节点
    std::uint64_t derivative_emissions = 0; // 导数程序发射的节点
    std::uint64_t derivations = 0;          // 求导次数
    std::uint64_t evaluations = 0;          // 解释器执行的节点数（不含 Input）
};

class TensorGraph
{
public:
    using Index = std::uint32_t;

    struct Shape
    {
        std::size_t rows = 0;
        std::size_t cols = 0;

        [[nodiscard]] bool valid() const noexcept { return rows != 0 && cols != 0; }
        friend bool operator==(const Shape&, const Shape&) = default;
    };

    // SoftmaxRowsVjp 只由拉回规则发射（读前向输出 P 与上游 dP），前端没有对应方法：
    // 行 softmax 的导数需要行内归约，无法由 add / scale / matmul 组合，属于保留的
    // 原语边界（理由与验算见 docs/internal/42 §5 A02 的"局部规则验算表"）。
    enum class Op : std::uint8_t
    {
        Input,
        Matmul,
        Add,
        Scale,
        Triangle,
        SoftmaxRows,
        SoftmaxRowsVjp,
    };

    struct Node
    {
        Op op = Op::Input;
        Index a = 0; // 第一个操作数（Input 节点无操作数）
        Index b = 0; // 第二个操作数（仅 Matmul / Add / SoftmaxRowsVjp）
        bool transpose_a = false;
        bool transpose_b = false;
        Scalar factor = 1; // Scale 的系数
        Scalar fill = 0;   // Triangle 的上三角填充值
        Shape shape;       // 该值的形状（由前向描述派生，不在运行期猜）
    };

    // 值句柄。带 owner 标记 ⇒ 跨图（另一个 recorder / 另一张图）的值在最早处被拒绝。
    class Value
    {
        friend class TensorGraph;
        friend class TensorGraphRecorder;
        friend class TensorGraphDerivative;
        std::shared_ptr<const void> owner_;
        Index id_ = 0;

        Value(std::shared_ptr<const void> owner, Index id) : owner_(std::move(owner)), id_(id) {}

    public:
        Value() = default;
        [[nodiscard]] Index id() const noexcept { return id_; }
        [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(owner_); }
        friend bool operator==(const Value&, const Value&) = default;
    };

    [[nodiscard]] static bool reads_second(const Op op) noexcept
    { return op == Op::Matmul || op == Op::Add || op == Op::SoftmaxRowsVjp; }

    [[nodiscard]] std::span<const Node> nodes() const noexcept { return nodes_; }
    [[nodiscard]] std::span<const Index> input_nodes() const noexcept { return inputs_; }
    [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }
    [[nodiscard]] std::size_t input_count() const noexcept { return inputs_.size(); }
    [[nodiscard]] bool owns(const Value& v) const noexcept { return v.owner_ == owner_; }

    [[nodiscard]] const Node& node(Index id) const
    {
        EX_ASSERT_ALWAYS(id < nodes_.size(), "tensor graph: value index out of range");
        return nodes_[id];
    }
    [[nodiscard]] Shape shape_of(Index id) const { return node(id).shape; }
    [[nodiscard]] const TensorGraphCounters& counters() const noexcept { return *counters_; }
    // 解释器按节点累加求值计数（只增）；计数句柄与图同生共死。
    [[nodiscard]] std::shared_ptr<TensorGraphCounters> counters_handle() const noexcept
    { return counters_; }

private:
    friend class TensorGraphRecorder;
    friend class TensorGraphDerivative;

    std::vector<Node> nodes_;
    std::vector<Index> inputs_;
    std::shared_ptr<const void> owner_;
    std::shared_ptr<TensorGraphCounters> counters_;
};

namespace detail
{
// 标量乘的唯一数学定义：图里的 Scale 节点、以及图外把"和"折算成均值（损失边界）
// 都走这里。
[[nodiscard]] inline exstl::Result<Tensor> scale_tensor(ComputeEngine& engine, const Tensor& x,
                                                        Scalar factor)
{
    return dsl::compute(engine, dsl::leaf(x) * dsl::rparam(factor), x.rows(), x.cols(),
                        Precision::F32);
}

// 单个操作的**唯一**数学定义：即时前端与重放解释器都只走这里。
[[nodiscard]] inline exstl::Result<Tensor> evaluate_graph_node(const TensorGraph::Node& node,
                                                               std::span<const Tensor> args,
                                                               ComputeEngine& engine)
{
    using Op = TensorGraph::Op;
    const auto rows = node.shape.rows;
    const auto cols = node.shape.cols;
    switch (node.op)
    {
    case Op::Matmul:
        return engine.matmul(args[0], args[1], node.transpose_a, node.transpose_b);
    case Op::Add:
        return dsl::compute(engine, dsl::leaf(args[0]) + dsl::leaf(args[1]), rows, cols,
                            Precision::F32);
    case Op::Scale:
        return scale_tensor(engine, args[0], node.factor);
    case Op::Triangle:
        return dsl::compute(engine,
                            dsl::select(dsl::col() > dsl::row(), node.fill, dsl::leaf(args[0])),
                            rows, cols, Precision::F32);
    case Op::SoftmaxRows:
        return softmax_rows(engine, args[0], Precision::F32);
    case Op::SoftmaxRowsVjp:
        return softmax_rows_vjp(engine, args[0], args[1], Precision::F32);
    case Op::Input:
        break;
    }
    EX_FAIL("tensor graph: input is not a computed node");
}
} // namespace detail

// 一次执行的产出：每个值一个张量 + 产出时的写版本。
class TensorGraphRun
{
public:
    TensorGraphRun() = default;

    // 由一次执行、或由记录器（即时模式）的全部值装配。覆盖必须完整。
    [[nodiscard]] static exstl::Result<TensorGraphRun>
    adopt(std::shared_ptr<const TensorGraph> graph, std::vector<Tensor> tensors,
          std::vector<std::uint64_t> epochs)
    {
        if (!graph || tensors.size() != graph->node_count() || epochs.size() != tensors.size())
            EX_FAIL("tensor graph: run does not cover the whole graph");
        for (std::size_t i = 0; i < tensors.size(); ++i)
            if (!tensors[i].valid())
                EX_FAIL("tensor graph: run is missing value " + std::to_string(i));
        return TensorGraphRun(std::move(graph), std::move(tensors), std::move(epochs));
    }

    [[nodiscard]] const TensorGraph& graph() const
    {
        EX_ASSERT_ALWAYS(graph_ != nullptr, "tensor graph: empty run");
        return *graph_;
    }
    [[nodiscard]] std::size_t size() const noexcept { return tensors_.size(); }

    [[nodiscard]] const Tensor& tensor(TensorGraph::Index id) const
    {
        EX_ASSERT_ALWAYS(graph_ != nullptr && id < tensors_.size(),
                         "tensor graph: run value out of range");
        return tensors_[id];
    }
    [[nodiscard]] std::uint64_t epoch(TensorGraph::Index id) const
    {
        EX_ASSERT_ALWAYS(graph_ != nullptr && id < epochs_.size(),
                         "tensor graph: run value out of range");
        return epochs_[id];
    }
    [[nodiscard]] const Tensor& tensor(const TensorGraph::Value& value) const
    {
        EX_ASSERT_ALWAYS(graph_ != nullptr && graph_->owns(value),
                         "tensor graph: value belongs to another graph");
        return tensor(value.id());
    }
    [[nodiscard]] std::uint64_t epoch(const TensorGraph::Value& value) const
    {
        EX_ASSERT_ALWAYS(graph_ != nullptr && graph_->owns(value),
                         "tensor graph: value belongs to another graph");
        return epoch(value.id());
    }

private:
    TensorGraphRun(std::shared_ptr<const TensorGraph> graph, std::vector<Tensor> tensors,
                   std::vector<std::uint64_t> epochs)
        : graph_(std::move(graph)), tensors_(std::move(tensors)), epochs_(std::move(epochs))
    {
    }

    std::shared_ptr<const TensorGraph> graph_;
    std::vector<Tensor> tensors_;
    std::vector<std::uint64_t> epochs_;
};

// 唯一的解释器：按节点序（发射序 = 拓扑序）执行。绑定校验发生在最早可行处
// （数量、F32、设备域、形状），每次求值都核对结果形状与图描述一致。
[[nodiscard]] inline exstl::Result<TensorGraphRun>
execute_graph(const TensorGraph& graph, ComputeEngine& engine, std::span<const Tensor> inputs)
{
    if (inputs.size() != graph.input_count()) EX_FAIL("tensor graph: binding count mismatch");
    std::vector<Tensor> values(graph.node_count());
    std::vector<std::uint64_t> epochs(graph.node_count());
    for (std::size_t k = 0; k < inputs.size(); ++k)
    {
        const auto id = graph.input_nodes()[k];
        const auto& node = graph.node(id);
        const auto& t = inputs[k];
        if (!t.valid() || t.precision() != Precision::F32 || t.device() != engine.device() ||
            t.rows() != node.shape.rows || t.cols() != node.shape.cols)
            EX_FAIL("tensor graph: incompatible binding " + std::to_string(k));
        values[id] = t;
        epochs[id] = t.write_epoch();
    }

    const auto counters = graph.counters_handle();
    std::vector<Tensor> args;
    for (std::size_t i = 0; i < graph.node_count(); ++i)
    {
        const auto& node = graph.node(static_cast<TensorGraph::Index>(i));
        if (node.op == TensorGraph::Op::Input) continue;
        args.clear();
        args.push_back(values[node.a]);
        if (TensorGraph::reads_second(node.op)) args.push_back(values[node.b]);
        EX_TRY(result, detail::evaluate_graph_node(node, args, engine));
        if (result->rows() != node.shape.rows || result->cols() != node.shape.cols)
            EX_FAIL("tensor graph: node " + std::to_string(i) +
                    " result shape disagrees with its description");
        values[i] = std::move(*result);
        epochs[i] = values[i].write_epoch();
        ++counters->evaluations;
    }
    return TensorGraphRun::adopt(std::make_shared<const TensorGraph>(graph), std::move(values),
                                 std::move(epochs));
}

// 前端：同一份建模语句既可以只记录（默认构造），也可以边记录边求值（传入引擎）。
// 两种模式发射的节点序列逐字段相同——"记录"不是另一条实现，而是同一条发射代码。
class TensorGraphRecorder
{
public:
    using Value = TensorGraph::Value;
    using Shape = TensorGraph::Shape;

    TensorGraphRecorder() : counters_(std::make_shared<TensorGraphCounters>()) {}

    explicit TensorGraphRecorder(ComputeEngine& engine)
        : engine_(&engine), counters_(std::make_shared<TensorGraphCounters>())
    {
    }

    // derivative = 这份发射属于导数程序（计数单独累加，便于证明"重放不重建"）。
    TensorGraphRecorder(ComputeEngine* engine, std::shared_ptr<TensorGraphCounters> counters,
                        bool derivative = false)
        : engine_(engine), counters_(std::move(counters)), derivative_(derivative)
    { EX_ASSERT_ALWAYS(counters_ != nullptr, "tensor graph: missing counters"); }

    TensorGraphRecorder(const TensorGraphRecorder&) = delete;
    TensorGraphRecorder& operator=(const TensorGraphRecorder&) = delete;
    TensorGraphRecorder(TensorGraphRecorder&&) = default;
    TensorGraphRecorder& operator=(TensorGraphRecorder&&) = delete;

    [[nodiscard]] bool eager() const noexcept { return engine_ != nullptr; }
    [[nodiscard]] std::size_t emissions() const noexcept { return counters_->emissions; }
    [[nodiscard]] const TensorGraphCounters& counters() const noexcept { return *counters_; }
    [[nodiscard]] std::shared_ptr<TensorGraphCounters> counters_handle() const noexcept
    { return counters_; }

    // 每个值一个张量（即时模式全部有效；只记录模式为占位），与节点下标对齐。
    [[nodiscard]] std::span<const Tensor> values() const noexcept { return values_; }
    [[nodiscard]] std::span<const std::uint64_t> epochs() const noexcept { return epochs_; }

    // 符号输入（只记录模式：形状即全部信息）。
    [[nodiscard]] exstl::Result<Value> input(TensorGraph::Shape shape)
    {
        if (engine_) EX_FAIL("tensor graph: the eager recorder binds tensors, not bare shapes");
        if (!shape.valid()) EX_FAIL("tensor graph: expected a nonempty input shape");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::Input;
        node.shape = shape;
        return emit_(node, {});
    }

    // 绑定输入（即时模式：形状来自张量，同时校验设备域与精度）。
    [[nodiscard]] exstl::Result<Value> input(const Tensor& x)
    {
        if (!engine_) EX_FAIL("tensor graph: binding a tensor requires the eager recorder");
        if (!compatible_(x)) EX_FAIL("tensor graph: expected a nonempty F32 input on this device");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::Input;
        node.shape = {x.rows(), x.cols()};
        const Tensor args[] = {x};
        return emit_(node, args);
    }

    [[nodiscard]] exstl::Result<Value> matmul(const Value& a, const Value& b,
                                              bool transpose_a = false, bool transpose_b = false)
    {
        EX_TRY_CHECK(require_(a));
        EX_TRY_CHECK(require_(b));
        const auto left = nodes_[a.id_].shape;
        const auto right = nodes_[b.id_].shape;
        if ((transpose_a ? left.rows : left.cols) != (transpose_b ? right.cols : right.rows))
            EX_FAIL("tensor graph: incompatible contraction axes");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::Matmul;
        node.a = a.id_;
        node.b = b.id_;
        node.transpose_a = transpose_a;
        node.transpose_b = transpose_b;
        node.shape = {transpose_a ? left.cols : left.rows, transpose_b ? right.rows : right.cols};
        return emit_(node, operands_(node));
    }

    [[nodiscard]] exstl::Result<Value> add(const Value& a, const Value& b)
    {
        EX_TRY_CHECK(require_(a));
        EX_TRY_CHECK(require_(b));
        if (!(nodes_[a.id_].shape == nodes_[b.id_].shape))
            EX_FAIL("tensor graph: addition requires equal shapes on one graph");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::Add;
        node.a = a.id_;
        node.b = b.id_;
        node.shape = nodes_[a.id_].shape;
        return emit_(node, operands_(node));
    }

    [[nodiscard]] exstl::Result<Value> scale(const Value& x, Scalar factor)
    {
        EX_TRY_CHECK(require_(x));
        if (!std::isfinite(factor)) EX_FAIL("tensor graph: invalid scalar product");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::Scale;
        node.a = x.id_;
        node.factor = factor;
        node.shape = nodes_[x.id_].shape;
        return emit_(node, operands_(node));
    }

    // 0 基下标：把上三角（col > row）替换成常量。
    [[nodiscard]] exstl::Result<Value> lower_triangle(const Value& x, Scalar fill)
    {
        EX_TRY_CHECK(require_(x));
        if (std::isnan(fill)) EX_FAIL("tensor graph: invalid triangular fill");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::Triangle;
        node.a = x.id_;
        node.fill = fill;
        node.shape = nodes_[x.id_].shape;
        return emit_(node, operands_(node));
    }

    [[nodiscard]] exstl::Result<Value> softmax_rows(const Value& x)
    {
        EX_TRY_CHECK(require_(x));
        TensorGraph::Node node;
        node.op = TensorGraph::Op::SoftmaxRows;
        node.a = x.id_;
        node.shape = nodes_[x.id_].shape;
        return emit_(node, operands_(node));
    }

    // 前缀快照：把 [0, end) 冻结成计划，之后仍可继续发射（Tape 求导时用）。
    [[nodiscard]] exstl::Result<std::shared_ptr<const TensorGraph>> snapshot(std::size_t end) const
    {
        if (end == 0 || end > nodes_.size()) EX_FAIL("tensor graph: invalid snapshot range");
        auto graph = std::make_shared<TensorGraph>();
        graph->nodes_.assign(nodes_.begin(), nodes_.begin() + static_cast<std::ptrdiff_t>(end));
        for (auto id : input_ids_)
            if (id < end) graph->inputs_.push_back(id);
        graph->owner_ = owner_;
        graph->counters_ = counters_;
        return graph;
    }

    // 终态：冻结整张图，此后不可再发射。
    [[nodiscard]] exstl::Result<std::shared_ptr<const TensorGraph>> seal()
    {
        if (nodes_.empty()) EX_FAIL("tensor graph: empty graph");
        EX_TRY(graph, snapshot(nodes_.size()));
        sealed_ = true;
        return *graph;
    }

    [[nodiscard]] Shape shape_of(const Value& v) const
    {
        EX_ASSERT_ALWAYS(owns(v) && v.id_ < nodes_.size(),
                         "tensor graph: shape of a foreign value");
        return nodes_[v.id_].shape;
    }
    [[nodiscard]] const Tensor& tensor(const Value& v) const
    {
        EX_ASSERT_ALWAYS(owns(v) && v.id_ < values_.size(),
                         "tensor graph: tensor of a foreign value");
        return values_[v.id_];
    }
    [[nodiscard]] bool owns(const Value& v) const noexcept { return v.owner_ == owner_; }

private:
    friend class TensorGraphDerivative;

    // 行 softmax 的拉回是保留的原语边界（读前向输出 P 与上游 dP），只由求导发射。
    [[nodiscard]] exstl::Result<Value> emit_softmax_vjp(const Value& p, const Value& dp)
    {
        EX_TRY_CHECK(require_(p));
        EX_TRY_CHECK(require_(dp));
        if (!(nodes_[p.id_].shape == nodes_[dp.id_].shape))
            EX_FAIL("tensor graph: softmax pullback requires equal shapes");
        TensorGraph::Node node;
        node.op = TensorGraph::Op::SoftmaxRowsVjp;
        node.a = p.id_;
        node.b = dp.id_;
        node.shape = nodes_[p.id_].shape;
        return emit_(node, operands_(node));
    }

    bool compatible_(const Tensor& t) const
    {
        return t.valid() && t.rows() && t.cols() && t.precision() == Precision::F32 &&
               t.device() == engine_->device();
    }

    exstl::Result<void> require_(const Value& v) const
    {
        if (!owns(v)) EX_FAIL("tensor graph: value belongs to another graph");
        if (v.id_ >= nodes_.size()) EX_FAIL("tensor graph: unknown value");
        return {};
    }

    std::span<const Tensor> operands_(const TensorGraph::Node& node)
    {
        operand_buf_.clear();
        operand_buf_.push_back(values_[node.a]);
        if (TensorGraph::reads_second(node.op)) operand_buf_.push_back(values_[node.b]);
        return operand_buf_;
    }

    // 唯一的发射口：追加节点；即时模式下立刻用同一份数学求值。
    exstl::Result<Value> emit_(TensorGraph::Node node, std::span<const Tensor> args)
    {
        if (sealed_) EX_FAIL("tensor graph: the graph is already sealed");
        const auto id = static_cast<TensorGraph::Index>(nodes_.size());
        if (node.op != TensorGraph::Op::Input)
        {
            if (node.a >= id || (TensorGraph::reads_second(node.op) && node.b >= id))
                EX_FAIL("tensor graph: operands must precede their use");
        }
        if (!node.shape.valid()) EX_FAIL("tensor graph: empty output shape");
        nodes_.push_back(node);
        if (node.op == TensorGraph::Op::Input) input_ids_.push_back(id);
        (derivative_ ? counters_->derivative_emissions : counters_->emissions) += 1;

        Tensor value;
        if (engine_)
        {
            if (node.op == TensorGraph::Op::Input) value = args[0];
            else
            {
                EX_TRY(result, detail::evaluate_graph_node(node, args, *engine_));
                if (result->rows() != node.shape.rows || result->cols() != node.shape.cols)
                    EX_FAIL("tensor graph: node result shape disagrees with its description");
                value = std::move(*result);
                ++counters_->evaluations;
            }
        }
        values_.push_back(std::move(value));
        epochs_.push_back(values_.back().write_epoch());
        return Value(owner_, id);
    }

    ComputeEngine* engine_ = nullptr;
    bool sealed_ = false;
    std::shared_ptr<const void> owner_ = std::make_shared<const int>(0);
    std::shared_ptr<TensorGraphCounters> counters_;
    bool derivative_ = false;
    std::vector<TensorGraph::Node> nodes_;
    std::vector<TensorGraph::Index> input_ids_;
    std::vector<Tensor> values_;
    std::vector<std::uint64_t> epochs_;
    std::vector<Tensor> operand_buf_;
};

// 一次性建成的导数程序。它自己也是一张 `TensorGraph`（同一个解释器执行），
// 输入依次是 [上游种子, 保存的前向值…]，输出按请求序排列。
class TensorGraphDerivative
{
public:
    // 标记顺序：先由显式输出回溯标记祖先，再从求导目标前向标记需要梯度的分支，
    // 取交集后按逆拓扑序累加每个入边的贡献（稳定序 = 逆节点序、节点内 a 先于 b），
    // 只对需要梯度的操作数发射拉回。所有贡献都是新值（add 合成），不就地改写种子、
    // 输入或任何调用返回值。
    [[nodiscard]] static exstl::Result<TensorGraphDerivative>
    build(const TensorGraph& forward, const TensorGraph::Value& output,
          std::span<const TensorGraph::Value> wrt);

    [[nodiscard]] const TensorGraph& program() const
    {
        EX_ASSERT_ALWAYS(program_ != nullptr, "tensor graph: empty derivative program");
        return *program_;
    }
    [[nodiscard]] std::span<const TensorGraph::Value> saved() const noexcept { return saved_; }
    [[nodiscard]] std::span<const TensorGraph::Value> targets() const noexcept { return targets_; }
    [[nodiscard]] std::size_t node_count() const noexcept
    { return program_ ? program_->node_count() : 0; }
    [[nodiscard]] const TensorGraphCounters& counters() const noexcept
    {
        EX_ASSERT_ALWAYS(program_ != nullptr, "tensor graph: empty derivative program");
        return program_->counters();
    }

    // 用一次前向执行的结果 + 上游种子重放反向程序。保存值的写版本在此复核。
    [[nodiscard]] exstl::Result<std::vector<Tensor>>
    run(ComputeEngine& engine, const TensorGraphRun& forward_run, const Tensor& seed) const
    {
        if (!program_) EX_FAIL("tensor graph: empty derivative program");
        if (forward_run.graph().owner_ != forward_owner_)
            EX_FAIL("tensor graph: the run belongs to another graph");
        for (const auto& v : saved_)
            if (forward_run.epoch(v) != forward_run.tensor(v).write_epoch())
                EX_FAIL("tensor graph: a saved value was written after the forward pass");
        std::vector<Tensor> inputs;
        inputs.reserve(1 + saved_.size());
        inputs.push_back(seed);
        for (const auto& v : saved_)
            inputs.push_back(forward_run.tensor(v));
        EX_TRY(run, execute_graph(*program_, engine, inputs));
        std::vector<Tensor> gradients;
        gradients.reserve(slots_.size());
        for (auto slot : slots_)
            gradients.push_back(run->tensor(slot));
        return gradients;
    }

private:
    TensorGraphDerivative() = default;

    std::shared_ptr<const TensorGraph> program_;
    std::shared_ptr<const void> forward_owner_;
    std::shared_ptr<TensorGraphCounters> forward_counters_;
    std::vector<TensorGraph::Value> saved_;   // 反向程序读的前向值（首用序）
    std::vector<TensorGraph::Value> targets_; // 请求序
    std::vector<TensorGraph::Index> slots_;   // 每个 target 在反向程序里的值
};

inline exstl::Result<TensorGraphDerivative>
TensorGraphDerivative::build(const TensorGraph& forward, const TensorGraph::Value& output,
                             std::span<const TensorGraph::Value> wrt)
{
    using Op = TensorGraph::Op;
    using Value = TensorGraph::Value;
    const auto nodes = forward.nodes();
    if (!output.valid() || !forward.owns(output) || output.id() >= nodes.size())
        EX_FAIL("tensor graph: output belongs to another graph");
    for (const auto& x : wrt)
        if (!x.valid() || !forward.owns(x) || x.id() > output.id())
            EX_FAIL("tensor graph: invalid derivative target");

    const std::size_t last = output.id();
    // 1) 输出的祖先（反向可达）：只有它们可能有伴随。
    std::vector<bool> ancestor(last + 1, false);
    ancestor[last] = true;
    for (std::size_t i = last + 1; i-- > 0;)
    {
        if (!ancestor[i]) continue;
        const auto& node = nodes[i];
        if (node.op == Op::Input) continue;
        ancestor[node.a] = true;
        if (TensorGraph::reads_second(node.op)) ancestor[node.b] = true;
    }
    // 2) 目标的前向祖先：只有它们需要梯度（与 1 的交集 = 实际遍历集）。
    std::vector<bool> feeds(last + 1, false);
    for (const auto& x : wrt)
        feeds[x.id()] = true;
    for (std::size_t i = 0; i <= last; ++i)
    {
        const auto& node = nodes[i];
        if (node.op == Op::Input) continue;
        feeds[i] = feeds[i] || feeds[node.a];
        if (TensorGraph::reads_second(node.op)) feeds[i] = feeds[i] || feeds[node.b];
    }
    if (!feeds[last]) EX_FAIL("tensor graph: no connected derivative targets");

    TensorGraphDerivative result;
    result.forward_owner_ = forward.owner_;
    result.forward_counters_ = forward.counters_handle();
    TensorGraphRecorder program(nullptr, result.forward_counters_, true);
    ++result.forward_counters_->derivations;

    EX_TRY(seed, program.input(forward.shape_of(last)));
    std::vector<std::optional<Value>> adjoint(last + 1);
    std::vector<std::vector<Value>> incoming(last + 1);
    adjoint[last] = *seed;

    // 保存值：拉回规则读了谁，就把谁变成反向程序的一个输入（首用序）。
    // 两张表同序：`saved_` 记前向值（执行时绑定），`saved_inputs` 记反向程序里的输入值。
    constexpr std::size_t kUnbound = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> saved_at(last + 1, kUnbound);
    std::vector<Value> saved_inputs;
    auto saved = [&](std::size_t id) -> exstl::Result<Value>
    {
        if (saved_at[id] != kUnbound) return saved_inputs[saved_at[id]];
        EX_TRY(value, program.input(forward.shape_of(id)));
        saved_at[id] = result.saved_.size();
        result.saved_.push_back(Value(forward.owner_, static_cast<TensorGraph::Index>(id)));
        saved_inputs.push_back(*value);
        return *value;
    };

    for (std::size_t i = last + 1; i-- > 0;)
    {
        if (i != last)
        {
            if (incoming[i].empty()) continue; // 没有上游 ⇒ 无需拉回
            Value g = incoming[i].front();
            for (std::size_t k = 1; k < incoming[i].size(); ++k)
            {
                EX_TRY(sum, program.add(g, incoming[i][k]));
                g = *sum;
            }
            adjoint[i] = g;
        }
        // 交集：既是输出的祖先（有伴随）又供某个目标（需要梯度）。两者缺一都跳过。
        if (!ancestor[i] || !feeds[i]) continue;
        const auto& node = nodes[i];
        const Value& g = *adjoint[i];
        switch (node.op)
        {
        case Op::Input:
            break;
        case Op::Matmul:
            if (feeds[node.a])
            {
                EX_TRY(b, saved(node.b));
                EX_TRY(da, node.transpose_a ? program.matmul(*b, g, node.transpose_b, true)
                                            : program.matmul(g, *b, false, !node.transpose_b));
                incoming[node.a].push_back(*da);
            }
            if (feeds[node.b])
            {
                EX_TRY(a, saved(node.a));
                EX_TRY(db, node.transpose_b ? program.matmul(g, *a, true, node.transpose_a)
                                            : program.matmul(*a, g, !node.transpose_a, false));
                incoming[node.b].push_back(*db);
            }
            break;
        case Op::Add:
            if (feeds[node.a]) incoming[node.a].push_back(g);
            if (feeds[node.b]) incoming[node.b].push_back(g);
            break;
        case Op::Scale:
            if (feeds[node.a])
            {
                EX_TRY(dx, program.scale(g, node.factor));
                incoming[node.a].push_back(*dx);
            }
            break;
        case Op::Triangle:
            if (feeds[node.a])
            {
                EX_TRY(dx, program.lower_triangle(g, 0));
                incoming[node.a].push_back(*dx);
            }
            break;
        case Op::SoftmaxRows:
            if (feeds[node.a])
            {
                EX_TRY(p, saved(i)); // 反向读自己的前向输出 P
                EX_TRY(dx, program.emit_softmax_vjp(*p, g));
                incoming[node.a].push_back(*dx);
            }
            break;
        case Op::SoftmaxRowsVjp:
            EX_FAIL("tensor graph: a pullback program cannot be differentiated again");
        }
    }

    for (const auto& x : wrt)
    {
        if (!adjoint[x.id()]) EX_FAIL("tensor graph: disconnected derivative target");
        result.targets_.push_back(x);
        result.slots_.push_back(adjoint[x.id()]->id());
    }
    EX_TRY(graph, program.seal());
    result.program_ = std::move(*graph);
    return result;
}
} // namespace nn
