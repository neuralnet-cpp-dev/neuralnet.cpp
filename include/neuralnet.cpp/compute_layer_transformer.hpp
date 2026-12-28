#pragma once

#include "compute_layer_base.hpp"
#include "compute_layer_mlp.hpp"
#include "compute_layer_attention.hpp"
#include "compute_layer_feedforward.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "compute_engine.hpp"
#include "compute_tensor.hpp"
#include "model_spec.hpp"
#include "expr_dsl.hpp"

namespace nn
{

// ══════════════════════════════════════════════════════════════════════════
// PositionalEncoding — 固定的正弦位置编码**层**（ViT 用）
//
// 与 compute_position_encoding.hpp 的 `PositionEncoder` 族分工：
//   · PositionEncoder = 策略对象（非 Layer），按注入点（嵌入侧/Q-K 侧/分数侧）
//     选择性覆写，由工厂在构造期选定；覆盖 Learned/Sinusoidal/RoPE/ALiBi/None。
//   · 本类 = 一个可放进 `Model` 的**叶子 Layer**：把 (d_model, N) 的编码表加到
//     序列上，无参数、无反向（梯度直接穿透）。只在 ViT 的编码器前使用。
// ══════════════════════════════════════════════════════════════════════════
class PositionalEncoding final : public Layer
{
private:
    std::size_t d_model_;
    std::size_t max_len_;
    std::size_t tile_size_;   // >0: 启用 tiling（每个样本的序列长度）
    Tensor encoding_cache_;
    std::size_t cached_total_ = 0;

    [[nodiscard]] exstl::Result<void> rebuild_encoding(ComputeEngine& engine, std::size_t total_len)
    {
        const std::size_t base_len = (tile_size_ > 0) ? tile_size_ : total_len;
        const std::size_t batch = (tile_size_ > 0) ? total_len / tile_size_ : 1;

        std::vector<Scalar> enc(d_model_ * total_len);   // 宿主桥（17 §3 D11）
        const std::size_t half = d_model_ / 2;
        std::vector<Scalar> freqs(half);
        for (std::size_t i = 0; i < half; ++i)
            freqs[i] = Scalar{1} / std::pow(Scalar{10000}, static_cast<Scalar>(2 * i) /
                                                               static_cast<Scalar>(d_model_));

        for (std::size_t b = 0; b < batch; ++b)
        {
            const std::size_t col_off = b * base_len;
            for (std::size_t pos = 0; pos < base_len; ++pos)
            {
                const Scalar pos_d = static_cast<Scalar>(pos);
                for (std::size_t i = 0; i < half; ++i)
                {
                    const Scalar angle = pos_d * freqs[i];
                    enc[(2 * i) * total_len + col_off + pos] = std::sin(angle);
                    enc[(2 * i + 1) * total_len + col_off + pos] = std::cos(angle);
                }
                if (d_model_ % 2 == 1)
                {
                    const Scalar freq_last =
                        Scalar{1} / std::pow(Scalar{10000}, static_cast<Scalar>(2 * half) /
                                                                static_cast<Scalar>(d_model_));
                    enc[(d_model_ - 1) * total_len + col_off + pos] = std::sin(pos_d * freq_last);
                }
            }
        }
        EX_TRY(r, nn::upload_span(engine, d_model_, total_len, p_.param, std::span(enc)));
        encoding_cache_ = std::move(*r);
        cached_total_ = total_len;
        return {};
    }

public:
    [[nodiscard]] const char* layer_name() const noexcept override { return "PositionalEncoding"; }

    PositionalEncoding(std::size_t d_model, std::size_t max_len = 5000, std::size_t tile_size = 0)
        : d_model_(d_model), max_len_(max_len), tile_size_(tile_size)
    {
    }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        if (input.rows() != d_model_) EX_FAIL("PE forward: d_model mismatch");
        const std::size_t total_len = input.cols();
        if (tile_size_ > 0 && total_len % tile_size_ != 0)
            EX_FAIL("PE forward: total_len not divisible by tile_size");
        if (tile_size_ == 0 && total_len > max_len_) EX_FAIL("PE forward: seq_len exceeds max_len");
        if (cached_total_ != total_len) { EX_TRY(r, rebuild_encoding(engine, total_len)); }

        return dsl::compute(engine, dsl::leaf(input) + dsl::leaf(encoding_cache_), input.rows(),
                            input.cols(), p_.compute);
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        return grad_output;  // 位置编码不可学习，梯度直接穿透
    }
};

// TransformerEncoderLayer — Pre-Norm 编码器层（批量化）
//
// 算法（只在此处，不在 Engine/Shader）：
//   x = x + SelfAttn(LN₁(x))
//   x = x + FFN(LN₂(x))
//
// 输入/输出形状：(d_model, batch * seq_len)
// seq_len > 0 时启用 MHA 批量化路径（消除 per-head 和 per-sample 循环）。
// ══════════════════════════════════════════════════════════════════════════
class TransformerEncoderLayer final : public Layer
{
private:
    MultiHeadAttention self_attn_;
    std::unique_ptr<Layer> norm1_;   // make_norm_layer(d_model, norm_type)
    FeedForward ff_;
    std::unique_ptr<Layer> norm2_;

    Tensor residual2_cache_;

public:
    [[nodiscard]] const char* layer_name() const noexcept override
    { return "TransformerEncoderLayer"; }

    TransformerEncoderLayer(std::size_t d_model, std::size_t num_heads, std::size_t d_ff,
                            std::size_t seq_len = 0, NormType norm_type = NormType::LayerNorm)
        : self_attn_(d_model, num_heads, seq_len), norm1_(make_norm_layer(d_model, norm_type)),
          ff_(d_model, d_ff), norm2_(make_norm_layer(d_model, norm_type))
    {
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    {
        EX_TRY(r1, self_attn_.init(engine));
        EX_TRY(r2, norm1_->init(engine));
        EX_TRY(r3, ff_.init(engine));
        EX_TRY(r4, norm2_->init(engine));
        return {};
    }

    // ── D7：精度配置下传（§9.2）：复合层必须把 profile 给到全部子层 ──────
    void set_precision_profile(const PrecisionProfile& profile) override
    {
        Layer::set_precision_profile(profile);
        self_attn_.set_precision_profile(profile);
        norm1_->set_precision_profile(profile);
        ff_.set_precision_profile(profile);
        norm2_->set_precision_profile(profile);
    }

    std::vector<TensorRef> parameters() override
    {
        return collect_refs(self_attn_.parameters(), norm1_->parameters(), ff_.parameters(),
                            norm2_->parameters());
    }

    // 子层结构（部署格式的完整遍历；顺序 = 上面 `parameters()` 的拼接顺序）
    [[nodiscard]] std::vector<Layer*> param_children() noexcept override
    { return {&self_attn_, norm1_.get(), &ff_, norm2_.get()}; }

    std::vector<TensorRef> param_gradients() override
    {
        return collect_refs(self_attn_.param_gradients(), norm1_->param_gradients(),
                            ff_.param_gradients(), norm2_->param_gradients());
    }

    // 梯度检查点：把模式传播给内部注意力/归一化/FFN
    void set_checkpoint_mode(bool enabled) override
    {
        Layer::set_checkpoint_mode(enabled);
        self_attn_.set_checkpoint_mode(enabled);
        norm1_->set_checkpoint_mode(enabled);
        ff_.set_checkpoint_mode(enabled);
        norm2_->set_checkpoint_mode(enabled);
    }

    [[nodiscard]] bool recompute_supported() const override { return true; }

    [[nodiscard]] exstl::Result<Tensor> forward_recompute(const Tensor& saved_input) override
    {
        // 临时关闭本层及其子层的 checkpoint 模式使 forward 重建缓存，随后恢复
        // 进入前的前值（失败路径同样恢复——本层的标志位不该被这次重算改写）。
        const bool prev_ckpt = checkpoint_mode_;
        set_checkpoint_mode(false);
        auto r = forward(saved_input);
        set_checkpoint_mode(prev_ckpt);
        return r;
    }

    void clear_cache() override
    {
        self_attn_.clear_cache();
        norm1_->clear_cache();
        ff_.clear_cache();
        norm2_->clear_cache();
        residual2_cache_ = Tensor{};
    }

    // 训练/推理双态（Model::set_training → 本层 → 归一化子层）：
    // norm_type = BatchNorm 时子层必须拿到该开关，否则恒用 batch 统计。
    void set_training(bool training) override
    {
        Layer::set_training(training);
        self_attn_.set_training(training);
        norm1_->set_training(training);
        ff_.set_training(training);
        norm2_->set_training(training);
    }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        // 残差分支 1（Pre-Norm + 自注意力），与 GPTBlock/RAPTBlock 同骨架
        EX_TRY(r2, prenorm_residual_forward_(engine, input, *norm1_, self_attn_, p_.compute));
        Tensor res2 = std::move(*r2);
        if (!checkpoint_mode_) residual2_cache_ = res2;
        // 残差分支 2（Pre-Norm + FFN）
        return detail::saved_forward(engine, [&] { return !checkpoint_mode_ && detail::capture_f32(p_); },
            [&] { return prenorm_residual_forward_(engine, res2, *norm2_, ff_, p_.compute); });
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        ComputeEngine& engine = engine_ref();
        // 两处残差分流 + 子层反向（与 GPTBlock / RAPTBlock 同一骨架）
        return prenorm_residual_backward_(engine, grad_output, *norm1_, self_attn_, *norm2_, ff_,
                                          p_.compute);
    }
};

// ══════════════════════════════════════════════════════════════════════════
// TransformerEncoder — ViT 风格的 Transformer 编码器（全批量化）
//
// 算法（只在此处，不在 Engine/Shader）：
//   1. 输入 (d_model, batch * num_patches) — PatchEmbedding 输出，batch-major 列
//   2. + tiled PE → (d_model, batch * num_patches)
//   3. 一次性通过 N 个 EncoderLayer（MHA 内部用 rearrange_3d 批量化）
//   4. 全局平均池化（按样本聚合 num_patches 维度）→ (d_model, batch)
//
// 全 GPU 批量化策略：
//   - 整个 batch 同时通过所有层，无 per-sample 循环
//   - 池化用 rearrange_3d + row_reduce_sum + rearrange_3d，纯 GPU 原语
//   - 反向池化用 rearrange_3d + matmul(grad, ones_row_)，纯 GPU 原语
//   - 无 batch 边界 PCIe 传输（输入输出均为 GPU 张量流）
//
// 输入: (d_model, batch * num_patches)  — PatchEmbedding 输出
// 输出: (d_model, batch)                 — 池化后的序列表示
// ══════════════════════════════════════════════════════════════════════════
class TransformerEncoder final : public Layer
{
private:
    std::size_t d_model_;
    std::size_t num_patches_;
    Scalar inv_num_patches_;
    std::vector<TransformerEncoderLayer> layers_;
    PositionalEncoding pos_encoding_;
    // final norm（NormPlace::Final 时创建）：编码器末端、全局池化之前的 ln_f
    std::unique_ptr<Layer> ln_f_;

    std::size_t batch_size_ = 0;
    Tensor ones_row_;  // (1, num_patches) 全1，用于 backward 池化梯度广播

public:
    [[nodiscard]] const char* layer_name() const noexcept override { return "TransformerEncoder"; }

    TransformerEncoder(std::size_t d_model, std::size_t num_heads, std::size_t d_ff,
                       std::size_t num_layers, std::size_t num_patches,
                       NormType norm_type = NormType::LayerNorm, bool final_norm = false)
        : d_model_(d_model), num_patches_(num_patches),
          inv_num_patches_(Scalar{1} / static_cast<Scalar>(num_patches)),
          // PE 启用 tiling：每个样本独立使用 (d_model, num_patches) 的编码
          pos_encoding_(d_model, num_patches, num_patches)
    {
        // 所有 EncoderLayer 传入 seq_len=num_patches，启用 MHA 批量化路径
        for (std::size_t i = 0; i < num_layers; ++i)
            layers_.emplace_back(d_model, num_heads, d_ff, num_patches, norm_type);
        if (final_norm) ln_f_ = make_norm_layer(d_model, norm_type);
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    {
        for (auto& layer : layers_)
        {
            EX_TRY(r, layer.init(engine));
        }
        // M6 段 C：pos_encoding_ 是子 Layer，engine 由 init 绑定
        {
            EX_TRY(r, pos_encoding_.init(engine));
        }
        // 预创建 ones_row_ (1, num_patches) 全1，用于 backward 广播
        // （M2 声明式：引擎填数，原 from_matrix 口径 = F32）
        if (ln_f_) { EX_TRY(rn, ln_f_->init(engine)); }
        ones_row_ = engine.create_tensor(1, num_patches_, Precision::F32, InitSpec::constant(1));
        if (!ones_row_.valid()) EX_FAIL("TransformerEncoder: ones_row_ 初始化失败");
        return {};
    }

    // ── D7：精度配置下传（§9.2）：逐层 EncoderLayer + 位置编码 ──────────
    void set_precision_profile(const PrecisionProfile& profile) override
    {
        Layer::set_precision_profile(profile);
        for (auto& l : layers_)
            l.set_precision_profile(profile);
        if (ln_f_) ln_f_->set_precision_profile(profile);
        pos_encoding_.set_precision_profile(profile);
    }

    // 训练/推理双态：Model::set_training 只打到本层，须继续下传
    // （pre-norm 槽位与 final norm 都可能是 BatchNorm）。
    void set_training(bool training) override
    {
        Layer::set_training(training);
        for (auto& l : layers_)
            l.set_training(training);
        if (ln_f_) ln_f_->set_training(training);
    }

    // 缓存释放同 GPTModel/RAPTModel：逐层下传（含 final norm）
    void clear_cache() override
    {
        for (auto& l : layers_)
            l.clear_cache();
        if (ln_f_) ln_f_->clear_cache();
    }

    std::vector<TensorRef> parameters() override
    {
        auto refs = collect_block_refs_(layers_, &TransformerEncoderLayer::parameters);
        if (ln_f_)
        {
            auto n = ln_f_->parameters();
            refs.insert(refs.end(), n.begin(), n.end());
        }
        return refs;
    }

    // 子层结构（部署格式的完整遍历；顺序 = 上面 `parameters()` 的拼接顺序）
    [[nodiscard]] std::vector<Layer*> param_children() noexcept override
    {
        std::vector<Layer*> r;
        r.reserve(layers_.size() + 1);
        for (auto& l : layers_)
            r.push_back(&l);
        if (ln_f_) r.push_back(ln_f_.get());
        return r;
    }

    std::vector<TensorRef> param_gradients() override
    {
        auto refs = collect_block_refs_(layers_, &TransformerEncoderLayer::param_gradients);
        if (ln_f_)
        {
            auto n = ln_f_->param_gradients();
            refs.insert(refs.end(), n.begin(), n.end());
        }
        return refs;
    }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        // input: (d_model, batch * num_patches)
        if (input.rows() != d_model_) EX_FAIL("TransformerEncoder: row count mismatch");
        if (input.cols() % num_patches_ != 0)
            EX_FAIL("TransformerEncoder: cols not divisible by num_patches");
        batch_size_ = input.cols() / num_patches_;

        // 1. 添加 tiled 位置编码 → (d_model, batch * num_patches)
        EX_TRY(pe, pos_encoding_.forward(input));
        Tensor x = std::move(*pe);

        // 2. 一次性通过所有 EncoderLayer [全批量化 GPU]
        for (std::size_t li = 0; li < layers_.size(); ++li)
        {
            NN_PROF_SCOPE(nn::prof::interned("fwd.enc", li));
            EX_TRY(lr, layers_[li].forward(x));
            x = std::move(*lr);
        }

        // final norm（NormPlace::Final）：在全局池化之前对每个 token 归一化
        if (ln_f_)
        {
            EX_TRY(nf, ln_f_->forward(x));
            x = std::move(*nf);
        }
        // x: (d_model, batch * num_patches)

        // 3. 全局平均池化（按样本聚合 num_patches 维度）→ (d_model, batch)
        //   使用 rearrange_3d 把 (d_model, batch*num_patches) 重排为
        //   (batch*d_model, num_patches)，每行块对应一个样本，
        //   row_reduce_sum 后得到 (batch*d_model, 1)，
        //   再 rearrange_3d inverse 回 (d_model, batch)。
        EX_TRY(re, engine.rearrange_3d(x, d_model_, batch_size_, num_patches_, false));
        // 归约步走 dsl::compute_reduce（输出与输入同形）
        auto row_sum = dsl::compute_reduce(engine, dsl::row_reduce_sum(dsl::leaf(*re)), re->rows(),
                                           re->cols(), p_.compute);
        EX_TRY_CHECK(row_sum);
        EX_TRY(rs_re, engine.rearrange_3d(*row_sum, d_model_, batch_size_, 1, true));
        // 原地缩放走 dsl::compute_into（inv_num_patches_ 走 rparam，值不进 key）
        auto r =
            dsl::compute_into(engine, dsl::leaf(*rs_re) * dsl::rparam(inv_num_patches_), *rs_re);
        EX_TRY_CHECK(r);
        return *rs_re;
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        ComputeEngine& engine = engine_ref();
        // grad_output: (d_model, batch) — 来自下游 Linear.backward

        // 1. 反向池化：(d_model, batch) → (d_model, batch * num_patches)
        //   每个样本的池化梯度广播到 num_patches 列：
        //   grad_x[d, b*num_patches + p] = grad_out[d, b] * inv_num_patches
        //   实现：rearrange_3d(grad, d_model, batch, 1, false) → (batch*d_model, 1)
        //         原地 scale(inv_n) → matmul(grad_col_vec, ones_row_) → (batch*d_model, num_patches)
        //         rearrange_3d(result, d_model, batch, num_patches, true) → (d_model, batch*num_patches)
        EX_TRY(g_re, engine.rearrange_3d(grad_output, d_model_, batch_size_, 1, false));
        // 原地缩放走 dsl::compute_into（inv_num_patches_ 走 rparam，值不进 key）
        auto r = dsl::compute_into(engine, dsl::leaf(*g_re) * dsl::rparam(inv_num_patches_), *g_re);
        EX_TRY_CHECK(r);
        // (*g_re): (batch*d_model, 1) × ones_row_ (1, num_patches) → (batch*d_model, num_patches)
        // 纯 matmul 走 DSL 直写（GPU 首次执行时按结构 key 现编 GLSL 并写
        // `.nnk` 缓存；本调用在 pooling 路径，结构由一个 1×num_patches 行广播组成）
        auto unpooled = dsl::compute(engine, dsl::matmul(*g_re, ones_row_, false, false),
                                     g_re->rows(), ones_row_.cols(), p_.compute);
        EX_TRY_CHECK(unpooled);
        EX_TRY(grad, engine.rearrange_3d(*unpooled, d_model_, batch_size_, num_patches_, true));
        Tensor grad_x = std::move(*grad);

        // 2. 反向通过所有 EncoderLayer [全批量化 GPU]
        // final norm 反向：次序 = forward 的逆（池化反向之后、逐层反向之前）
        if (ln_f_)
        {
            EX_TRY(gb, ln_f_->backward(grad_x));
            grad_x = std::move(*gb);
        }

        for (auto it = layers_.rbegin(); it != layers_.rend(); ++it)
        {
            const std::size_t li = static_cast<std::size_t>(layers_.rend() - it) - 1;
            NN_PROF_SCOPE(nn::prof::interned("bwd.enc", li));
            EX_TRY(br, it->backward(grad_x));
            grad_x = std::move(*br);
        }

        // 3. 反向 PE（梯度直接穿透）
        return grad_x;
    }
};

// ══════════════════════════════════════════════════════════════════════════
// PatchEmbedding — 图像 patch 嵌入
//
// 算法（只在此处，不在 Engine/Shader）：
//   1. 将 (img_size², batch) 展平图像提取 num_patches 个不重叠 patch
//   2. 每个展平 patch (patch_size²) 经 Linear 投影到 d_model 维
//   3. 重排为 (d_model, batch * num_patches) —— batch-major 列布局
//      [r, b * num_patches + p] = 样本 b 的 patch p 的第 r 维特征
//      这样下游 TransformerEncoder 可整体批量化（消除 per-sample 循环）。
//
// 实现（纯引擎原语 + DSL）：
//   不重叠 patch 展开 = `im2col` 的 k=patch_size / stride=patch_size / pad=0 特例。
//   im2col 要求 x 为 (C*H*W, B)，故先把 (img², batch) 经 rearrange_3d 转成
//   (batch*img², 1)、把 **batch 当作通道轴**（C=batch、B=1）——每行天然是
//   「样本 b 的展平图像」，col 的行即「样本 b 的 patch 展平」，再由一次
//   rearrange_3d(inverse) 给出 batch-major 列序。反向对称：rearrange_3d →
//   `col2im`（伴随散射）→ rearrange_3d 还原 (img², batch)。
//   全程纯数据搬运（无算术），与原宿主循环逐位一致；无宿主循环、无 PCIe 往返。
// ══════════════════════════════════════════════════════════════════════════
class PatchEmbedding final : public Layer
{
private:
    std::size_t img_size_;
    std::size_t patch_size_;
    std::size_t grid_size_;
    std::size_t num_patches_;
    std::size_t patch_dim_;
    std::size_t d_model_;
    // 投影层走线性层工厂（与 AttentionBase/FeedForward 同一形态）。ViT 明确
    // 拒绝 T1_58，故工厂恒返回 Linear；成员用 unique_ptr 是为了与其余复合层同构。
    std::unique_ptr<Layer> projection_;
    Tensor input_cache_;

public:
    [[nodiscard]] const char* layer_name() const noexcept override { return "PatchEmbedding"; }

    PatchEmbedding(std::size_t img_size, std::size_t patch_size, std::size_t d_model)
        : img_size_(img_size), patch_size_(patch_size), grid_size_(img_size / patch_size),
          num_patches_(grid_size_ * grid_size_), patch_dim_(patch_size * patch_size),
          d_model_(d_model), projection_(make_linear_layer(patch_dim_, d_model))
    {
        // RV-01：不整除 → num_patches_ 少算、后续按错误形状索引 → 无条件终止
        EX_ASSERT_ALWAYS(img_size % patch_size == 0,
                         "PatchEmbedding: img_size must be divisible by patch_size");
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    { return projection_->init(engine); }

    // ── D7：精度配置下传（§9.2）：投影层是复合层的唯一子层 ───────────────
    void set_precision_profile(const PrecisionProfile& profile) override
    {
        Layer::set_precision_profile(profile);
        projection_->set_precision_profile(profile);
    }

    [[nodiscard]] std::size_t num_patches() const noexcept { return num_patches_; }
    [[nodiscard]] std::size_t d_model() const noexcept { return d_model_; }

    std::vector<TensorRef> parameters() override { return projection_->parameters(); }

    // 子层结构（部署格式的完整遍历；顺序 = 上面 `parameters()` 的拼接顺序）
    [[nodiscard]] std::vector<Layer*> param_children() noexcept override
    { return {projection_.get()}; }

    std::vector<TensorRef> param_gradients() override { return projection_->param_gradients(); }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        input_cache_ = input;
        const std::size_t batch = input.cols();
        if (batch == 0) EX_FAIL("PatchEmbedding forward: batch must be > 0");
        if (input.rows() != img_size_ * img_size_)
            EX_FAIL("PatchEmbedding forward: input rows must be img_size²");

        // Step 0: (img², batch) → (batch*img², 1)：样本作通道轴、每列一个"批"，
        //   out[b*img² + pix, 0] = input[pix, b]（rearrange_3d 纯布局重排）。
        // Step 1: patch 展开（引擎原语）：im2col（C=batch, k=stride=patch_size, pad=0）
        //   → col (batch*patch_dim, num_patches)：
        //      col[b*patch_dim + pr*patch_size + pc, p] = 样本 b 的 patch p 的第 (pr,pc) 像素
        //   （patch_dim 行序 pr*patch_size + pc 与展开后 patch 的行序一致）
        // Step 2: rearrange_3d(inverse) → (patch_dim, batch*num_patches)：
        //   out[flat, b*num_patches + p] = col[b*patch_dim + flat, p]，即 batch-major 列序，
        //   样本 b 占连续列块 [b*num_patches, (b+1)*num_patches)，便于下游 MHA
        //   的 rearrange_3d 按 batch 切分列块。
        // 精度：patch 展开结果固定为 F32（投影层输入的既有口径；图像入口本就是
        //   F32，非 F32 输入先显式升位）。
        Tensor src = input;
        Tensor cast_in;
        if (input.precision() != Precision::F32)
        {
            EX_TRY(c, engine.cast(input, Precision::F32));
            cast_in = std::move(*c);
            src = cast_in;
        }
        EX_TRY(x, engine.rearrange_3d(src, img_size_ * img_size_, batch, 1, /*inverse=*/false));
        EX_TRY(col, engine.im2col(*x, batch, img_size_, img_size_, patch_size_, patch_size_, 0,
                                  grid_size_, grid_size_));
        EX_TRY(ap, engine.rearrange_3d(*col, patch_dim_, batch, num_patches_, /*inverse=*/true));
        return projection_->forward(*ap);
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        ComputeEngine& engine = engine_ref();
        // grad_output: (d_model, batch * num_patches) — batch-major
        const std::size_t batch = grad_output.cols() / num_patches_;

        // Step 1: 投影层反向 → (patch_dim, batch*num_patches) — batch-major
        EX_TRY(bp, projection_->backward(grad_output));

        // Step 2: 散射梯度回输入 —— forward 的逆序：
        //   rearrange_3d → (batch*patch_dim, num_patches) → col2im（伴随后向）
        //   → (batch*img², 1) → rearrange_3d(inverse) → (img_size², batch)
        // 不重叠窗口下每个输入像素只有一个 tap 贡献，col2im 内是"0 + 该值"，
        // 与原宿主循环的逐像素累加（初值 0 + 单次贡献）逐位相同。
        Tensor src = *bp;
        Tensor cast_in;
        if (bp->precision() != Precision::F32)
        {
            EX_TRY(c, engine.cast(*bp, Precision::F32));
            cast_in = std::move(*c);
            src = cast_in;
        }
        EX_TRY(gcol, engine.rearrange_3d(src, patch_dim_, batch, num_patches_, /*inverse=*/false));
        EX_TRY(gx, engine.col2im(*gcol, batch, img_size_, img_size_, patch_size_, patch_size_, 0,
                                 grid_size_, grid_size_));
        return engine.rearrange_3d(*gx, img_size_ * img_size_, batch, 1, /*inverse=*/true);
    }
};

} // namespace nn
