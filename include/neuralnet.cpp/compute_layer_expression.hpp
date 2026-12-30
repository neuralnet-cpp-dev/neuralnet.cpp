#pragma once

// ExpressionLayer — 层兼容边界：让 `TensorTape` 记录的前向与局部 VJP 由既有的
// `Layer::forward/backward` 契约承载，从而直接跑在
// RunDriver → CrossEntropyBatch → TrainingSession 这条产品事务路径上。
//
// 职责边界（A01 卡 §4）：
//   · forward 只记录"当批输入 + 持久参数"并交出 logits，不碰损失、不碰优化器；
//   · backward 只调一次 `TensorTape::vjp`，把参数梯度**累加**进 `param_gradients()`，
//     返回输入梯度；不设 lr、不清梯度、不调优化器（会话负责缩放/裁剪/更新）；
//   · 一次记录只服务一次反向：反向即取走记录，二次反向必须重新前向（fail-fast），
//     因此不会出现"终端求导 + 模型第二次反传"的重复反向。
//
// 为什么每个前向新建一条 Tape：Tape 是纯宿主图，节点数随前向线性增长；复用一条
// Tape 会让推理（只前向）无限累积记录（A01 卡 §2 的"推理不积累求导记录"）。
// 覆盖旧记录即释放旧图 ⇒ 第二微批 / 梯度检查点重算 / 失败重试都由"下一次前向"
// 自然重置，不需要额外状态。
//
// 精度：v1 只声明 F32。Tape 的存储契约就限 F32（`tensor_tape.hpp` 的
// `compatible_`：非空、F32、同设备），声明 f16 会在 `Layer::init` 的能力校验处
// 报错，而不是在第一次反向时静默截断。
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "compute_layer_base.hpp"
#include "tensor_tape.hpp"

namespace nn
{

class ExpressionLayer final : public Layer
{
public:
    // 形状约定与 `Linear` 同：权重 (out_features, in_features)，输入 (in_features, batch)。
    ExpressionLayer(std::size_t in_features, std::size_t out_features)
        : in_features_(in_features), out_features_(out_features)
    {
    }

    // init 之前注入显式权重初值（行主序 (out, in)）。init 之后注入 = 调用方错误。
    [[nodiscard]] exstl::Result<void> set_initial_weight(std::span<const Scalar> values)
    {
        if (binding_state() != BindingState::unbound)
            EX_FAIL("ExpressionLayer: 权重初值必须在 init(engine) 之前注入");
        if (values.size() != out_features_ * in_features_)
            EX_FAIL("ExpressionLayer: 初值元素数与 (out_features, in_features) 不匹配");
        initial_.assign(values.begin(), values.end());
        return {};
    }

    [[nodiscard]] const char* layer_name() const noexcept override { return "ExpressionLayer"; }

    // 声明式前向：调用方给出"当批输入 + 持久参数 → logits"的纯组合，只允许调用
    // `TensorTape` 的发射方法（同一份发射代码也解释了"图长什么样"）。未设置 = A01 的
    // 单一投影 W·x。形状契约仍由层的 (in_features, out_features) 保证：输入行数 =
    // in_features、输出行数 = out_features，列数随批。
    //
    // 参数仍是**一个**张量：同一权重在声明里用多次（编码 + 转置解码、残差等）不改变
    // 参数数量，梯度按参数绑定累加一次 ⇒ 每个 update 只写一次参数。
    using Declaration = exstl::Result<TensorTape::Value> (*)(TensorTape& tape,
                                                             const TensorTape::Value& input,
                                                             const TensorTape::Value& weight);

    [[nodiscard]] exstl::Result<void> set_declaration(Declaration fn)
    {
        if (binding_state() != BindingState::unbound)
            EX_FAIL("ExpressionLayer: 声明必须在 init(engine) 之前设置");
        if (fn == nullptr) EX_FAIL("ExpressionLayer: 空声明");
        decl_ = fn;
        decl_token_ = register_declaration_(fn);
        return {};
    }

    // 数学就是这个函数体 ⇒ 结构身份必须含它（同名同形的两个层可以是不同数学）。
    [[nodiscard]] std::size_t structure_token() const noexcept override { return decl_token_; }

    [[nodiscard]] PrecisionSupport precision_support() const override
    {
        const PrecisionSet f32 = PrecisionSet::of({Precision::F32});
        return PrecisionSupport{f32, f32, f32, f32};
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    {
        if (initial_.empty())
        {
            w_ = engine.create_tensor(out_features_, in_features_, p_.param, InitSpec::zero());
            if (!w_.valid()) EX_FAIL("ExpressionLayer: 权重初始化失败");
            return {};
        }
        // 显式初值走 span 宿主桥（层自算/调用方给定的参数数据，铁律 #12 的合法通道）
        EX_TRY(w_r, upload_span(engine, out_features_, in_features_, p_.param,
                                std::span<const Scalar>(initial_)));
        w_ = std::move(*w_r);
        return {};
    }

    [[nodiscard]] std::vector<TensorRef> parameters() override { return {w_}; }

    [[nodiscard]] std::vector<TensorRef> param_gradients() override
    {
        ensure_grad_();
        return {grad_w_};
    }

    [[nodiscard]] bool grad_buffers_allocated() const noexcept override { return grad_w_.valid(); }

    void clear_cache() override { ctx_.reset(); }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        if (input.rows() != in_features_)
            EX_FAIL("ExpressionLayer forward: 输入行数与 in_features 不符");
        auto tape = std::make_unique<TensorTape>(engine_ref());
        EX_TRY(x, tape->input(input));
        EX_TRY(w, tape->input(w_));
        EX_TRY(y, decl_ != nullptr ? decl_(*tape, *x, *w) : tape->matmul(*w, *x));
        if (y->tensor().rows() != out_features_ || y->tensor().cols() != input.cols())
            EX_FAIL("ExpressionLayer forward: 声明的输出形状与 (out_features, 批) 不符");
        Tensor logits = y->tensor();
        ctx_ = Ctx{std::move(tape), *x, *w, *y};
        return logits;
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        if (!ctx_)
            EX_FAIL("ExpressionLayer backward: 没有匹配的 forward 记录（二次反向必须重新前向）");
        Ctx ctx = std::move(*ctx_);
        ctx_.reset();
        if (grad_output.rows() != out_features_ || grad_output.cols() != ctx.y.tensor().cols())
            EX_FAIL("ExpressionLayer backward: grad_output 形状与 logits 不符");
        EX_TRY(grads, ctx.tape->vjp(ctx.y, grad_output, {ctx.x, ctx.w}));   // {dX, dW}
        ensure_grad_();
        // 梯度累加（会话的 micro-batch 语义）：缩放/裁剪在会话侧，本层不介入
        EX_TRY_CHECK(engine_ref().accumulate(grad_w_, (*grads)[1]));
        return std::move((*grads)[0]);
    }

private:
    void ensure_grad_()
    {
        if (grad_w_.valid()) return;
        grad_w_ =
            engine_ref().create_tensor(out_features_, in_features_, p_.param, InitSpec::zero());
        EX_UNWRAP(grad_w_.valid(), "ExpressionLayer: 梯度缓冲（惰性）初始化失败");
    }

    // 一次前向的求导上下文：Tape 持有节点，Value 持有对应张量句柄（保活到反向）。
    struct Ctx
    {
        std::unique_ptr<TensorTape> tape;
        TensorTape::Value x;
        TensorTape::Value w;
        TensorTape::Value y;
    };

    // 声明函数的**进程内身份** = 首次登记序号（同一函数恒得同一编号）。函数指针
    // 的值本身不参与比较：它跨进程/跨 PIE 不稳定，而计划身份从不落盘。
    [[nodiscard]] static std::size_t register_declaration_(Declaration fn)
    {
        static std::mutex mutex;
        static std::vector<Declaration> known;
        const std::lock_guard<std::mutex> lock(mutex);
        for (std::size_t i = 0; i < known.size(); ++i)
            if (known[i] == fn) return i + 1;
        known.push_back(fn);
        return known.size();
    }

    std::size_t in_features_;
    std::size_t out_features_;
    Declaration decl_ = nullptr;
    std::size_t decl_token_ = 0;
    std::vector<Scalar> initial_;
    Tensor w_;
    Tensor grad_w_;
    std::optional<Ctx> ctx_;
};

} // namespace nn
