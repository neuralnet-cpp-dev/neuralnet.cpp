#pragma once

#include "compute_layer_base.hpp"
#include "compute_layer_mlp.hpp"
#include "compute_layer_feedforward.hpp"
#include "compute_layer_attention.hpp"
#include "compute_layer_rla.hpp"
#include "compute_position_encoding.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "compute_engine.hpp"
#include "compute_tensor.hpp"
#include "model_spec.hpp"
#include "expr_dsl.hpp"

namespace nn
{
class GPTBlock final : public Layer
{
private:
    std::unique_ptr<DecoderAttention> self_attn_;
    // Only Full Attention participates in CLA. Non-owning view established at construction.
    CausalSelfAttention* full_ = nullptr;
    std::unique_ptr<Layer> norm1_;
    FeedForward ff_;
    std::unique_ptr<Layer> norm2_;
    // 三值模式（P1.5，docs 21 §4.8.3）：构造期定型 → 决定 self_attn_/ff_ 内部
    // 线性层是 Linear 还是 BitLinear，以及 profile 的分流口径。
    WeightQuant weight_quant_ = WeightQuant::None;

    Tensor residual2_cache_;

    // ── CLA（Cross-Layer Attention）：本块若为跟随层，K/V 来自组长块 ──
    // kv_leader_ 非空 = 跟随层（self_attn_ 以 external_kv 构造，无 w_k/w_v）：
    //   forward 走 forward_with_kv（组长的 RoPE 后 K/V 缓存），backward 把
    //   dK/dV 交回组长，组长整组只做一次 w_k/w_v 反向。
    // 组长 = 组内首块；GPTModel 构造后 set_kv_leader() 接线。
    GPTBlock* kv_leader_ = nullptr;

    // ── activation offload（L1-offload）状态 ──
    // 实现见 compute_layer_base.hpp 的 ActivationOffloader（通用激活卸载）
    ActivationOffloader offloader_;

public:
    GPTBlock(std::size_t d_model, std::size_t num_heads, std::size_t d_ff,
             std::size_t max_len = 1024, std::size_t seq_len = 0,
             PosEncodingType pos_enc = PosEncodingType::Learned,
             ActivationType activation = ActivationType::GeLU,
             NormType norm_type = NormType::LayerNorm,
             PrecisionProfile precision = PrecisionProfile{}, bool subln = false,
             std::size_t n_head_kv = 0, WeightQuant weight_quant = WeightQuant::None,
             bool inference_only = false, bool kv_external = false,
             AttentionKind kind = AttentionKind::Full, bool causal = true,
             ContextPolicy context = {})
        : norm1_(make_norm_layer(d_model, norm_type)),
          ff_(d_model, d_ff, activation, subln, norm_type, weight_quant, inference_only),
          norm2_(make_norm_layer(d_model, norm_type)), weight_quant_(weight_quant)
    {
        if (kind == AttentionKind::RLA)
        {
            EX_ASSERT_ALWAYS(!kv_external && !subln && weight_quant == WeightQuant::None &&
                                 pos_enc == PosEncodingType::RoPE && n_head_kv == 0,
                             "RLA requires RoPE, dense projections and independent heads");
            self_attn_ = std::make_unique<ReLULinearAttention>(d_model, num_heads, seq_len, causal,
                                                               pos_enc, context);
        }
        else
        {
            auto full = std::make_unique<CausalSelfAttention>(
                d_model, num_heads, max_len, seq_len, pos_enc, subln, norm_type, n_head_kv,
                weight_quant, inference_only, kv_external, context);
            full_ = full.get();
            self_attn_ = std::move(full);
        }
        // D7：将精度配置注入所有子层（§9.2）—— override 内已逐子层下传
        set_precision_profile(precision);
    }

    [[nodiscard]] const char* layer_name() const noexcept override { return "GPTBlock"; }

    // ── D3(a)：块内下传（构造器已注入；这里补"构造之后再设定"的语义）────────
    // 没有这条 override，`GPTModel::set_precision_profile` 只能打到块自身，
    // 块内 6 个叶子层（Q/K/V/O + fc1/fc2 + 2 个 norm）仍是旧 profile。
    // ── P1.5 三值分流（§4.8.3）：本块自身与两个 norm 拿 param 归一化为 f32 的
    // 那一份；attention/FF 是"线性层持有者"，拿三值那一份（它们各自再分流）。
    void set_precision_profile(const PrecisionProfile& profile) override
    {
        const TernaryProfileSplit sp =
            split_ternary_profile(layer_name(), profile, weight_quant_ == WeightQuant::T1_58);
        Layer::set_precision_profile(sp.self);
        self_attn_->set_precision_profile(sp.linear);
        if (norm1_) norm1_->set_precision_profile(sp.self);
        ff_.set_precision_profile(sp.linear);
        if (norm2_) norm2_->set_precision_profile(sp.self);
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    {
        for (auto* child : param_children())
        {
            EX_TRY(r, child->init(engine));
        }
        return {};
    }

    // Preserve the historical parameter and optimizer slot order of each architecture.
    [[nodiscard]] std::vector<Layer*> param_children() noexcept override
    {
        if (!full_) return {norm1_.get(), self_attn_.get(), norm2_.get(), &ff_};
        return {self_attn_.get(), norm1_.get(), &ff_, norm2_.get()};
    }

    std::vector<TensorRef> parameters() override { return ordered_refs_(&Layer::parameters); }
    std::vector<TensorRef> param_gradients() override
    { return ordered_refs_(&Layer::param_gradients); }
    void set_doc_ids(std::span<const std::size_t> ids) override { self_attn_->set_doc_ids(ids); }

private:
    std::vector<TensorRef> ordered_refs_(std::vector<TensorRef> (Layer::*get)())
    {
        std::vector<TensorRef> refs;
        for (auto* child : param_children())
        {
            auto part = (child->*get)();
            refs.insert(refs.end(), part.begin(), part.end());
        }
        return refs;
    }

public:
    // 梯度检查点：把模式传播给内部注意力/归一化/FFN
    void set_checkpoint_mode(bool enabled) override
    {
        Layer::set_checkpoint_mode(enabled);
        self_attn_->set_checkpoint_mode(enabled);
        norm1_->set_checkpoint_mode(enabled);
        ff_.set_checkpoint_mode(enabled);
        norm2_->set_checkpoint_mode(enabled);
    }

    // GPTBlock 可作为“重计算单元”：从保存的块输入重算 forward 重建缓存
    [[nodiscard]] bool recompute_supported() const override { return true; }

    [[nodiscard]] exstl::Result<Tensor> forward_recompute(const Tensor& saved_input) override
    {
        // 临时关闭本块及其子层的 checkpoint 模式使 forward 重建缓存，随后恢复
        // 进入前的前值（失败路径同样恢复——本块的标志位不该被这次重算改写）。
        const bool prev_ckpt = checkpoint_mode_;
        set_checkpoint_mode(false);
        auto r = forward(saved_input);
        set_checkpoint_mode(prev_ckpt);
        return r;
    }

    void clear_cache() override
    {
        self_attn_->clear_cache();
        norm1_->clear_cache();
        ff_.clear_cache();
        norm2_->clear_cache();
        residual2_cache_ = Tensor{};
    }

    std::vector<TensorRef> activation_cache() override
    {
        std::vector<TensorRef> r;
        auto a = self_attn_->activation_cache();
        r.insert(r.end(), a.begin(), a.end());
        auto n1 = norm1_->activation_cache();
        r.insert(r.end(), n1.begin(), n1.end());
        auto f = ff_.activation_cache();
        r.insert(r.end(), f.begin(), f.end());
        auto n2 = norm2_->activation_cache();
        r.insert(r.end(), n2.begin(), n2.end());
        if (residual2_cache_.valid()) r.emplace_back(residual2_cache_);
        return r;
    }

    // ── activation offload（L1-offload）────────────────────────────────
    void set_offload_enabled(bool enabled) { offloader_.set_enabled(enabled); }
    [[nodiscard]] bool offload_enabled() const noexcept { return offloader_.enabled(); }
    [[nodiscard]] bool retains_training_activations() const noexcept override
    { return !checkpoint_mode() && !offload_enabled(); }

    // 导出/导入：委托给通用 ActivationOffloader（见 compute_layer_base.hpp）。
    // 参与 offload 的缓存集合 = 本块 activation_cache()。
    [[nodiscard]] exstl::Result<void> export_activations(ComputeEngine& engine)
    { return offloader_.export_activations(engine, activation_cache()); }

    [[nodiscard]] exstl::Result<void> import_activations(ComputeEngine& engine)
    { return offloader_.import_activations(engine); }

    // 实际 slab 字节数（诊断用；未创建时 0）
    [[nodiscard]] std::size_t offload_slab_bytes() const noexcept
    { return offloader_.slab_bytes(); }

    // 新一轮 forward 入口：上一轮导出未被 backward 消费（推理/评估）时作废
    void discard_offloaded_activations() noexcept { offloader_.discard(); }

    // ── CLA 接线（GPTModel 构造后调用；仅跟随层需要）──────────────────
    void full_cache_layout()
    {
        // 前置校验（RV-01 口径）：dense 槽位映射只对 Full 块有意义；
        // 当前调用方保证组长必为 Full，RLA 永不当组长——此处兜底防构造不变量变动。
        EX_ASSERT_ALWAYS(full_ != nullptr,
                         "GPTBlock: full_cache_layout requires a Full attention block");
        full_->use_dense_slots();
    }
    void set_kv_leader(GPTBlock* leader)
    {
        EX_ASSERT_ALWAYS(leader != nullptr && full_ && leader->full_,
                         "GPTBlock: CLA leader required");
        kv_leader_ = leader;
    }
    [[nodiscard]] bool is_kv_follower() const noexcept { return kv_leader_ != nullptr; }
    [[nodiscard]] const DecoderAttention& attention() const noexcept { return *self_attn_; }
    [[nodiscard]] DecoderAttention& attention() noexcept { return *self_attn_; }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        // 残差分支 1（Pre-Norm + 自注意力），与 TransformerEncoderLayer 同骨架
        // CLA 跟随层：注意力改用组长的（RoPE 后）K/V 缓存
        if (kv_leader_ != nullptr)
        {
            const CausalSelfAttention& la = *kv_leader_->full_;
            EX_TRY(n1, norm1_->forward(input));
            EX_TRY(a, full_->forward_with_kv(*n1, la.cached_k(), la.cached_v()));
            auto r2 = dsl::compute(engine, dsl::leaf(input) + dsl::leaf(*a), input.rows(),
                                   input.cols(), p_.compute);
            EX_TRY_CHECK(r2);
            Tensor res2 = std::move(*r2);
            if (!checkpoint_mode_) residual2_cache_ = res2;
            return prenorm_residual_forward_(engine, res2, *norm2_, ff_, p_.compute);
        }
        EX_TRY(r2, prenorm_residual_forward_(engine, input, *norm1_, *self_attn_, p_.compute));
        Tensor res2 = std::move(*r2);
        if (!checkpoint_mode_) residual2_cache_ = res2;
        // 残差分支 2（Pre-Norm + FFN）
        // 注意力内部的重排和文档边界上传属于段外操作。
        return detail::saved_forward(engine, [&] {
            return !checkpoint_mode_ && !offload_enabled() && full_ &&
                   weight_quant_ == WeightQuant::None && detail::capture_f32(p_);
        }, [&] { return prenorm_residual_forward_(engine, res2, *norm2_, ff_, p_.compute); });
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        ComputeEngine& engine = engine_ref();
        // activation offload：从 host 恢复激活再反向（替代重计算）
        if (offloader_.offloaded()) { EX_TRY(im, import_activations(engine)); }

        // 两处残差分流 + 子层正反向（与 TransformerEncoderLayer 同一骨架）
        if (kv_leader_ != nullptr)
        {
            // 跟随层：dK/dV 交回组长累加（组长 backward 时整组只反向一次投影）
            EX_TRY(grad_s2, ff_.backward(grad_output));
            EX_TRY(b_n2, norm2_->backward(*grad_s2));
            auto gx2 = dsl::compute(engine, dsl::leaf(grad_output) + dsl::leaf(*b_n2),
                                    grad_output.rows(), grad_output.cols(), p_.compute);
            EX_TRY_CHECK(gx2);
            Tensor grad_s1, grad_K, grad_V;
            EX_TRY(ab, full_->backward_with_kv(*gx2, grad_s1, grad_K, grad_V));
            // 交回**组长**的累加器（组长 backward 时整组只反向一次投影）
            EX_TRY(acc, kv_leader_->full_->add_shared_kv_grad(engine, grad_K, grad_V));
            EX_TRY(b_n1, norm1_->backward(grad_s1));
            return dsl::compute(engine, dsl::leaf(*gx2) + dsl::leaf(*b_n1), gx2->rows(),
                                gx2->cols(), p_.compute);
        }
        return prenorm_residual_backward_(engine, grad_output, *norm1_, *self_attn_, *norm2_, ff_,
                                          p_.compute);
    }

    // ── 增量推理（KV cache）──────────────────────────────────────────
    // Pre-Norm 单 token 前向：
    //   x = x_new + CausalSelfAttn(LN₁(x_new), kv_cache)
    //   x = x + FFN(LN₂(x))
    // 输入: x_new (d_model, 1)
    // 输出: (d_model, 1)
    [[nodiscard]] exstl::Result<Tensor> forward_step(ComputeEngine& engine, const Tensor& x_new,
                                              Tensor& k_cache, Tensor& v_cache, std::size_t cur_len)
    {
        EX_TRY(n1, norm1_->forward(x_new));

        // CLA 跟随层：只算 Q，K/V 读组长的共享 cache（组长在同一步先写入）
        auto a = (kv_leader_ != nullptr)
                     ? full_->forward_step_with_kv(engine, *n1, k_cache, v_cache, cur_len)
                     : self_attn_->forward_step(engine, *n1, k_cache, v_cache, cur_len);
        EX_TRY_CHECK(a);

        auto r2 = dsl::compute(engine, dsl::leaf(x_new) + dsl::leaf(*a), x_new.rows(), x_new.cols(),
                               p_.compute);
        EX_TRY_CHECK(r2);

        EX_TRY(n2, norm2_->forward(*r2));

        EX_TRY(f, ff_.forward(*n2));

        return dsl::compute(engine, dsl::leaf(*r2) + dsl::leaf(*f), r2->rows(), r2->cols(),
                            p_.compute);
    }
};

// GPTModel — Decoder-only Transformer 语言模型
//
// 算法（只在此处，不在 Engine/Shader）：
//   组件: TokenEmb [+ PosEmb] + N × GPTBlock + LayerNorm + LM Head
//   输入: (seq_len, batch_size) — token ID 矩阵（每列为一个序列）
//   输出: (vocab_size, seq_len × batch_size) — 每个位置的 logits
//
// 通过 PosEncodingType 参数支持三种位置编码模式：
//   - Learned:    可学习位置嵌入（默认）
//   - Sinusoidal: 正弦波固定位置编码（冻结）
//   - ALiBi:      无位置嵌入，通过 CausalSelfAttention 的线性偏置注入位置信息
//
// 注意: token embedding 查表（gather_rows）与位置 embedding 相加全程由
//       引擎原语在设备端完成；反向用 scatter_add_rows 稀疏累加回嵌入表，
//       无 CPU 中间拷贝。
// ══════════════════════════════════════════════════════════════════════════
class GPTModel : public Layer
{
private:
    std::size_t vocab_size_;
    std::size_t d_model_;
    std::size_t seq_len_;

    // 嵌入
    Tensor token_emb_;       // (vocab_size, d_model)
    Tensor grad_token_emb_;
    std::unique_ptr<PositionEncoder> pos_encoder_;  // 位置编码（多态：Learned/Sinusoidal/无）

    std::vector<GPTBlock> blocks_;
    std::unique_ptr<Layer> ln_f_;
    // LM head 走线性层工厂（P1.5，docs 21 §4.8.3）：三值模式下是 BitLinear。
    // tied 时该对象不 init、不进 parameters()（参数全部来自 token_emb_）。
    std::unique_ptr<Layer> lm_head_;
    // 三值模式（构造期定型；`precision.param == T1_58` 也等价于它，见
    // `effective_weight_quant`）
    WeightQuant weight_quant_ = WeightQuant::None;

    // ── tied embedding（docs/internal/22 §3.3）────────────────────────
    // true：head 复用 token_emb_（logits = W_embᵀ·x），lm_head_ 不建参数、
    //       不进 parameters()；head 侧 dW 累加进 grad_token_emb_（与嵌入侧
    //       的 scatter_add_rows 同一张缓冲，优化器每步只清一次）。
    // false（默认）：lm_head_ 是独立 Linear —— 既有路径逐位不变。
    bool tie_embeddings_ = false;
    Tensor head_input_cache_;   // tied 时 head 侧求 dW 所需的输入（ln_f 输出）

    // 反向缓存
    Tensor stored_tokens_tensor_;          // token IDs 的 Tensor 版本 (total, 1)
    std::size_t batch_size_ = 0;

    // 文档感知：当前 step 每样本文档 id（batch-major b*seq+t → doc id），
    // 由调用方在 forward 前 set_doc_ids 设置，转发给各 GPTBlock。
    std::vector<std::size_t> doc_ids_;

    // batch 录制粒度：每隔 flush_interval_ 个 Transformer block 提交一次
    // 0 = 不在 block 间 flush（默认），>0 = 每 N 个 block flush 一次
    std::size_t flush_interval_ = 0;

    // 梯度检查点（激活重计算 L1）：每隔 checkpoint_every_ 个 GPTBlock 保存一次
    // 块输入，backward 时重算以省去驻留整层激活。0 = 不启用。
    std::size_t checkpoint_every_ = 0;
    // CLA 分组大小（1 = 关闭）：每 N 块共用一组 K/V（见构造器注释）
    // Legacy RAPT saved its head at compute precision, GPT uses stable logits.
    bool legacy_rapt_head_ = false;
    std::size_t cla_group_ = 1;
    // 逐层排布（解析后）：share 层复用最近 own 层的 K/V；kv_leader_index_[i]
    // 指向该组长（kNoLeader = 本层自持 K/V）
    static constexpr std::size_t kNoLeader = static_cast<std::size_t>(-1);
    std::vector<GptLayerEntry> layout_;
    std::vector<std::size_t> kv_leader_index_;
    bool has_shared_kv_ = false;
    std::vector<Tensor> checkpoint_inputs_;  // 各 checkpoint 块的输入 (d_model, batch*seq)

    // activation offload（L1-offload）：把每块内部激活搬 host-visible，backward 拷回
    bool activation_offload_ = false;

    // ── LM head 前向（tied / 独立两条路）─────────────────────────────────
    // tied：logits = token_emb_ · x —— token_emb_ (V,D) **就是** head 的权重
    // （weight tying：logits[v] = <emb_v, x>），因此不做转置。
    // 输出精度取 p_.stable —— 与独立 head 的 head_prof.compute = stable 同款
    // 理由（docs 21 §9.2：logits 是最大张量、被 loss 链多次读取，留 f16 会物化
    // 多份 f32 副本 → OOM）。
    [[nodiscard]] exstl::Result<Tensor> head_forward_(ComputeEngine& engine, const Tensor& x)
    {
        if (!tie_embeddings_) return lm_head_->forward(x);
        return dsl::compute(engine, dsl::matmul(token_emb_, x, /*transA=*/false, /*transB=*/false),
                            vocab_size_, x.cols(), p_.stable);
    }

public:
    GPTModel(std::size_t vocab_size, std::size_t d_model, std::size_t seq_len,
             std::size_t num_heads, std::size_t d_ff, std::size_t num_layers,
             PosEncodingType pos_enc_type = PosEncodingType::Learned,
             ActivationType activation = ActivationType::GeLU,
             NormType norm_type = NormType::LayerNorm,
             PrecisionProfile precision = PrecisionProfile{}, bool subln = false,
             std::size_t n_head_kv = 0, bool tie_embeddings = false,
             WeightQuant weight_quant = WeightQuant::None, bool inference_only = false,
             std::size_t cla_group = 1, std::vector<GptLayerEntry> layer_layout = {},
             bool rla_causal = true, bool legacy_rapt_head = false)
        : vocab_size_(vocab_size), d_model_(d_model), seq_len_(seq_len),
          ln_f_(make_norm_layer(d_model, norm_type)),
          // 三值模式：`precision.param == T1_58` 与显式 weight_quant 等价（唯一判据）
          lm_head_(make_linear_layer(d_model, vocab_size,
                                     effective_weight_quant(precision, weight_quant),
                                     inference_only)),
          weight_quant_(effective_weight_quant(precision, weight_quant)),
          tie_embeddings_(tie_embeddings), legacy_rapt_head_(legacy_rapt_head)
    {
        // D7：将精度配置注入自身和所有子层（§9.2）
        // P1.5：三值 profile 的分流口径由 `split_ternary_profile` 统一给出
        //（param=T1_58 只对 BitLinear 有意义）——构造器里两处"辅助对象/LM head"
        // 的注入必须用同一份口径，否则会把 T1_58 打到 norm / 位置编码表上
        //（它们要建张量 → 引擎拒绝"非存储精度"）。
        const TernaryProfileSplit sp =
            split_ternary_profile(layer_name(), precision, weight_quant_ == WeightQuant::T1_58);
        set_precision_profile(precision);
        // ── 位置编码器（**嵌入侧**）：模型只负责"加到 token 嵌入上"那一半 ────
        // Learned / Sinusoidal 在此实做；RoPE / ALiBi 映射为恒等策略——它们的
        // 注入点在注意力层（Q/K 旋转 / 分数偏置），由 CausalSelfAttention
        // **自持**（经 make_attention_position_encoder），模型不再下发。
        pos_encoder_ = make_embedding_position_encoder(pos_enc_type, d_model, seq_len);

        // ── 逐层排布（自定义层级排布）───────────────────────────────────
        // layer_layout 空 → 由 cla_group 派生同构 layout（每 N 层一组的 CLA）；
        // 非空 → 逐层 share/own + 逐层 GQA 头数（cla_group 必须为 1，避免双口径）。
        // own 层持 w_k/w_v；share 层不建 K/V 投影，复用**最近一个 own 层**
        //   （CLA），反向时把 dK/dV 交回该组长、整组只反向一次投影。
        cla_group_ = (cla_group <= 1) ? 1 : cla_group;
        EX_ASSERT_ALWAYS(layer_layout.empty() || cla_group_ == 1,
                         "GPTModel: arch_layout 与 cla_group 不能同时指定");
        if (layer_layout.empty())
        {
            layer_layout.resize(num_layers);
            for (std::size_t i = 0; i < num_layers; ++i)
            {
                layer_layout[i].share_kv = (cla_group_ > 1) && (i % cla_group_ != 0);
                layer_layout[i].n_head_kv = n_head_kv;
            }
        }
        EX_ASSERT_ALWAYS(layer_layout.size() == num_layers,
                         "GPTModel: layer_layout 项数必须等于 num_layers");
        layout_ = std::move(layer_layout);
        kv_leader_index_.assign(num_layers, kNoLeader);
        std::size_t last_own = kNoLeader;
        for (std::size_t i = 0; i < num_layers; ++i)
        {
            GptLayerEntry& e = layout_[i];
            if (e.attention == AttentionKind::RLA)
            {
                // RLA 三约束的构造期兜底（L4 build_gpt_model 已校验；此处覆盖
                // 直接构造 GPTModel 的库外路径——偶数每头维在 RLA 层内另有断言）
                EX_ASSERT_ALWAYS(pos_enc_type == PosEncodingType::RoPE,
                                 "GPTModel: RLA layers require RoPE positional encoding");
                EX_ASSERT_ALWAYS(precision.param != Precision::T1_58 &&
                                     weight_quant_ != WeightQuant::T1_58,
                                 "GPTModel: RLA layers do not support ternary (T1_58) weights");
            }
            if (e.share_kv)
            {
                EX_ASSERT_ALWAYS(last_own != kNoLeader,
                                 "GPTModel: 首层不能是 share（无共享 K/V 来源）");
                e.n_head_kv = layout_[last_own].n_head_kv; // 跟随层继承组长头数
                kv_leader_index_[i] = last_own;
                has_shared_kv_ = true;
            }
            else
            {
                last_own = e.attention == AttentionKind::RLA ? kNoLeader : i;
            }
        }
        // Heterogeneous CLA groups require a common physical slot mapping.
        std::vector<bool> dense(num_layers);
        for (std::size_t i = 0; i < num_layers; ++i)
        {
            const auto leader = kv_leader_index_[i];
            if (leader != kNoLeader && layout_[leader].context != layout_[i].context)
                dense[leader] = true;
        }
        blocks_.reserve(num_layers);
        for (std::size_t i = 0; i < num_layers; ++i)
        {
            const bool follower = layout_[i].share_kv;
            blocks_.emplace_back(d_model, num_heads, d_ff, seq_len, seq_len, pos_enc_type,
                                 activation, norm_type, precision, subln, layout_[i].n_head_kv,
                                 weight_quant_, inference_only, follower, layout_[i].attention,
                                 rla_causal, layout_[i].context);
            if (dense[follower ? kv_leader_index_[i] : i]) blocks_.back().full_cache_layout();
        }
        for (std::size_t i = 0; i < num_layers; ++i)
        {
            if (kv_leader_index_[i] != kNoLeader)
                blocks_[i].set_kv_leader(&blocks_[kv_leader_index_[i]]);
        }

        // 位置编码器是辅助对象（非 Layer）→ profile 需单独下传：
        // 否则其内部 DSL 求值（gather→transpose→加性融合）退回 F32。
        // 注意用 `sp.self`（param 归一化）——它的编码表是**张量**，拿 T1_58 建表
        // 会被引擎拒绝（T1_58 不是存储精度，见 docs 21 §4.3）。
        pos_encoder_->set_precision_profile(sp.self);
    }

    [[nodiscard]] const char* layer_name() const noexcept override { return "GPTModel"; }

    // ── D3(a)：精度配置注入 —— 递归下传到全部子层（§4.3.1/§4.3.2）────────
    // GPT 词表投影直接生成 stable logits，避免 loss 链反复物化全词表转换。
    void set_precision_profile(const PrecisionProfile& profile) override
    {
        // P1.5 三值分流（§4.8.3）：本模型自身（token 嵌入按 param 建张量）与
        // 各 norm/位置编码拿 param 归一化为 f32 的那一份；LM head 是线性层，
        // 三值模式下拿 param=T1_58；块是"线性层持有者"，拿同一份（块内再分流）。
        const TernaryProfileSplit sp =
            split_ternary_profile(layer_name(), profile, weight_quant_ == WeightQuant::T1_58);
        Layer::set_precision_profile(sp.self);
        if (ln_f_) ln_f_->set_precision_profile(sp.self);
        if (!tie_embeddings_)
        {
            PrecisionProfile head_prof = sp.linear;
            if (!legacy_rapt_head_) head_prof.compute = sp.self.stable;
            lm_head_->set_precision_profile(head_prof);
        }
        for (auto& b : blocks_)
            b.set_precision_profile(sp.self);
        if (pos_encoder_) pos_encoder_->set_precision_profile(sp.self);
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    {
        // 初始化 token_emb_——M2 声明式：N(0, 0.02) 层算参数、引擎填数
        constexpr Scalar emb_init_std = 0.02;
        token_emb_ = engine.create_tensor(vocab_size_, d_model_, p_.param,
                                          InitSpec::normal(0, emb_init_std, kInitSeed));
        if (!token_emb_.valid()) EX_FAIL("GPTModel: token_emb 初始化失败");
        grad_token_emb_ = engine.create_tensor(vocab_size_, d_model_, p_.param, InitSpec::zero());
        if (!grad_token_emb_.valid()) EX_FAIL("GPTModel: token_emb 梯度缓冲初始化失败");
        // 初始化子层
        if (pos_encoder_) { EX_TRY(r, pos_encoder_->init(engine)); }
        for (auto& block : blocks_)
        {
            EX_TRY(r, block.init(engine));
        }
        if (ln_f_) { EX_TRY(r, ln_f_->init(engine)); }
        if (!tie_embeddings_) { EX_TRY(r, lm_head_->init(engine)); }
        return {};
    }

    std::vector<TensorRef> parameters() override
    {
        auto refs =
            collect_refs(token_emb_, pos_encoder_->parameters(),
                         collect_block_refs_(blocks_, &GPTBlock::parameters), ln_f_->parameters());
        if (!tie_embeddings_)
        {
            auto h = lm_head_->parameters();
            refs.insert(refs.end(), h.begin(), h.end());
        }
        return refs;
    }

    // 子层结构（部署格式的完整遍历；顺序 = 上面 `parameters()` 的拼接顺序；
    // token_emb_（Tensor）与 pos_encoder_（PositionEncoder，**不是 Layer**）都是
    // GPTModel 的"自身参数" → 由遍历器按"自身参数在前"处理，落成普通矩阵条目）
    [[nodiscard]] std::vector<Layer*> param_children() noexcept override
    {
        std::vector<Layer*> r;
        r.reserve(r.size() + blocks_.size() + 2);
        for (auto& b : blocks_)
            r.push_back(static_cast<Layer*>(&b));
        if (ln_f_) r.push_back(static_cast<Layer*>(ln_f_.get()));
        if (!tie_embeddings_ && lm_head_) r.push_back(static_cast<Layer*>(lm_head_.get()));
        return r;
    }

    std::vector<TensorRef> param_gradients() override
    {
        auto refs = collect_refs(grad_token_emb_, pos_encoder_->param_gradients(),
                                 collect_block_refs_(blocks_, &GPTBlock::param_gradients),
                                 ln_f_->param_gradients());
        if (!tie_embeddings_)
        {
            auto h = lm_head_->param_gradients();
            refs.insert(refs.end(), h.begin(), h.end());
        }
        return refs;
    }

    // 文档感知：设置当前 step 每样本文档 id（batch-major b*seq+t → doc id）。
    // 传入空 span 清除文档感知（退化为纯因果）。在 forward 前调用。
    void set_doc_ids(std::span<const std::size_t> ids) override
    {
        if (ids.empty())
        {
            doc_ids_.clear();
            return;
        }
        doc_ids_.assign(ids.begin(), ids.end());
    }

    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        // 新一轮 forward：上一轮 offload 的激活若未被 backward 消费（推理/评估
        // 路径），其 slab 数据已作废——入口统一丢弃，保证 export 状态机从
        // Idle 开始；否则本轮 export 会被 fail-fast 拒绝 / backward 导回旧激活。
        if (activation_offload_)
            for (auto& b : blocks_)
                b.discard_offloaded_activations();
        const std::size_t seq_len = input.rows();
        batch_size_ = input.cols();
        // ── 1. gather 所有 token 的 embedding（统一采用 batch-major 列序） ──
        // 下方注意力（AttentionBase::forward 的 rearrange_3d + batched_matmul + 因果掩码）
        // 假定扁平列为 batch-major（b*seq + t）。因此先把输入 (seq, batch) 转置为
        // (batch, seq)，使 gather_rows 的 flat 序即为 batch-major：i = b*seq + t。
        auto input_T = engine.transpose(input);   // (batch, seq)，flat 索引 = b*seq+t
        EX_TRY_CHECK(input_T);

        // gather_rows(token_emb_, input_T) → (batch*seq, d_model)
        //   row i = token_emb[input_T[i]], i 是 batch-major 索引 b*seq+t
        EX_TRY(all_emb, engine.gather_rows(token_emb_, *input_T));

        // ── 2. 保存 token IDs 的 Tensor 拷贝（供 backward 的 scatter_add_rows） ──
        // 用 batch-major 序的 input_T，使 scatter 行号与 grad_T（transpose(grad_x)）对齐。
        // 全程 GPU：clone 在 GPU 内执行，无 PCIe 传输
        EX_TRY(st_t, engine.clone(*input_T));
        stored_tokens_tensor_ = std::move(*st_t);

        // ── 3. 构造 x: (d_model, batch*seq)（batch-major 列序） ──
        EX_TRY(all_T, engine.transpose(*all_emb));

        // ── 3. 施加位置编码（Learned/Sinusoidal 相加；ALiBi/RoPE 为 no-op） ──
        EX_TRY(x_result, pos_encoder_->apply(engine, *all_T, batch_size_, seq_len));
        // ── 4. 通过 Transformer 块（全批量化，无 per-sample 循环） ──
        Tensor x = std::move(*x_result);
        checkpoint_inputs_.clear();
        const bool ckpt = (checkpoint_every_ > 0);
        for (std::size_t bi = 0; bi < blocks_.size(); ++bi)
        {
            NN_PROF_SCOPE(nn::prof::interned("fwd.blk", bi));
            // 文档感知：把本 step 每样本文档 id 传给各 block 的注意力
            blocks_[bi].set_doc_ids(doc_ids_);
            // 梯度检查点：每 checkpoint_every_ 个块保存一次输入；
            // 该块及其子层以 checkpoint 模式运行（不驻留中间激活）
            if (ckpt && (bi % checkpoint_every_ == 0))
            {
                EX_TRY(save, engine.clone(x));
                checkpoint_inputs_.push_back(std::move(*save));
                blocks_[bi].set_checkpoint_mode(true);
            }
            else
            {
                blocks_[bi].set_checkpoint_mode(false);
            }
            EX_TRY(r, blocks_[bi].forward(x));
            x = std::move(*r);
            // activation offload：forward 后把本块内部激活搬 host-visible，释放 GPU 显存。
            // 混合模式（offload + checkpoint 共存）：checkpoint 块 forward 不驻留激活
            // （checkpoint_mode=true），无可导出的缓存，必须跳过 export（否则会创建
            // 空 slab 而失败）；非 checkpoint 块才导出。
            if (activation_offload_ && !blocks_[bi].checkpoint_mode())
            {
                EX_TRY(ex, blocks_[bi].export_activations(engine));
            }
            // 按间隔 flush，将大录制拆分为多个小提交（防 TDR）
            if (flush_interval_ > 0 && (bi + 1) % flush_interval_ == 0 && bi + 1 < blocks_.size())
            {
                EX_TRY(fr, engine.flush_batch());
            }
        }

        // ── 5. 最终 LayerNorm/RMSNorm ──
        EX_TRY(ln, ln_f_->forward(x));
        x = std::move(*ln);

        // ── 6. LM Head → (vocab_size, seq*batch) batch-major ──
        // tied：缓存 head 输入（backward 求 dW_emb 用），再走 head_forward_
        if (tie_embeddings_)
        {
            EX_TRY(hc, engine.clone(x));
            head_input_cache_ = std::move(*hc);
        }
        return head_forward_(engine, x);
    }

    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        ComputeEngine& engine = engine_ref();
        const std::size_t seq_len = seq_len_;

        // ⚠ 注意：不用在这里 zero grad_token_emb_！
        //   grad_token_emb_ 已注册到优化器的 param_gradients() 中，
        //   由优化器的 zero_grad() 统一清零。这里如果额外清零会破坏
        //   梯度积累（accum_steps > 1 时前几轮的梯度信号全部丢失）。
        //   位置编码梯度同理（pos_encoder_->param_gradients() 已注册，勿在此清零）。
        // (void)engine.zero(grad_token_emb_);

        // ── 1. LM Head 反向 → (d_model, seq*batch) ──
        Tensor grad_x;
        if (tie_embeddings_)
        {
            // dX = W_embᵀ·g
            auto dx = dsl::compute(
                engine, dsl::matmul(token_emb_, grad_output, /*transA=*/true, /*transB=*/false),
                d_model_, grad_output.cols(), p_.stable);
            EX_TRY_CHECK(dx);
            grad_x = std::move(*dx);
            // dW_emb += g·xᵀ —— 与第 5 步的 scatter_add_rows **累加到同一张
            // grad_token_emb_**（token_emb_ 同时充当输入嵌入与输出权重）。
            auto dw =
                dsl::compute_into(engine,
                                  dsl::leaf(grad_token_emb_) +
                                      dsl::matmul(grad_output, head_input_cache_, /*transA=*/false,
                                                  /*transB=*/true),
                                  grad_token_emb_);
            EX_TRY_CHECK(dw);
        }
        else
        {
            EX_TRY(b_lm, lm_head_->backward(grad_output));
            grad_x = std::move(*b_lm);
        }

        // ── 2. LayerNorm/RMSNorm 反向 ──
        EX_TRY(b_ln, ln_f_->backward(grad_x));
        grad_x = std::move(*b_ln);

        // ── 3. 逐块反向（全批量化） ──
        {
            const std::size_t n = blocks_.size();
            for (std::size_t bi = 0; bi < n; ++bi)
            {
                const std::size_t idx = n - 1 - bi;
                NN_PROF_SCOPE(nn::prof::interned("bwd.blk", idx));
                // 梯度检查点：若是 checkpoint 块，先重算 forward 重建缓存再反向
                if (checkpoint_every_ > 0 && (idx % checkpoint_every_ == 0))
                {
                    const std::size_t seg = idx / checkpoint_every_;
                    // RV-01：越界索引 checkpoint_inputs_[seg] → 无条件终止
                    EX_ASSERT_ALWAYS(seg < checkpoint_inputs_.size(),
                                     "GPTModel backward: checkpoint input missing");
                    EX_TRY(cr, blocks_[idx].forward_recompute(checkpoint_inputs_[seg]));
                }
                EX_TRY(br, blocks_[idx].backward(grad_x));
                grad_x = std::move(*br);
                // 显存：backward 后**立即释放该块已消费的激活缓存**——否则每块
                // 激活会驻留到整个 backward 结束（探针实测为 backward 段峰值
                // 主项；torch 的等价行为是"用完即释放"）。释放后该块的内存可被
                // 后续块的 backward 临时量复用；下一轮 forward 会重新填充缓存。
                blocks_[idx].clear_cache();
                if (flush_interval_ > 0 && (bi + 1) % flush_interval_ == 0 && bi + 1 < n)
                {
                    EX_TRY(fr, engine.flush_batch());
                }
            }
        }

        // ── 3.5 重计算完成：释放保存的块输入（供 L2 整块归还） ──
        checkpoint_inputs_.clear();

        // ── 4. 转置 grad_x + pos_grad GPU 计算 ──
        //   grad_x: (d_model, batch*seq)（batch-major 列序）
        //   grad_T = transpose(grad_x) → (total, d_model) — 用于 scatter_add_rows
        EX_TRY(grad_T, engine.transpose(grad_x));

        // 位置编码反向（Learned 累计 grad_pos_emb_；Sinusoidal/ALiBi/RoPE no-op）
        EX_TRY(pr, pos_encoder_->backward(engine, *grad_T, batch_size_, seq_len_));

        // ── 5. scatter_add_rows: grad_token_emb_[tokens] += grad_T ──
        EX_TRY(sr, engine.scatter_add_rows(grad_token_emb_, stored_tokens_tensor_, *grad_T));

        // grad_input: token IDs 无梯度，返回零张量（仅用于接口一致性）
        Tensor grad_input =
            engine.create_tensor(seq_len, batch_size_, Precision::F32, InitSpec::zero());
        if (!grad_input.valid()) EX_FAIL("GPT token_emb backward: 梯度张量分配失败");
        return grad_input;
    }

    // ── batch 录制粒度控制 ──
    void set_flush_interval(std::size_t interval) override { flush_interval_ = interval; }
    [[nodiscard]] std::size_t flush_interval() const noexcept { return flush_interval_; }

    // ── 梯度检查点（激活重计算 L1）粒度控制 ──
    // stride：每 N 个 GPTBlock 保存一次块输入，backward 时重算该块 forward。
    // 0 = 不启用（默认）。stride=1 时显存收益最大（仅保留块输入 + 单块激活）。
    void set_checkpoint_every(std::size_t stride) override
    {
        // CLA 跟随层的 K/V 由组长缓存，重算顺序（反向逐块回放）无法保证组长
        // 的缓存已重建 → 组合未定义，fail-fast（要用检查点就关掉 CLA）。
        EX_ASSERT_ALWAYS(!has_shared_kv_ || stride == 0,
                         "GPTModel: 共享 K/V（CLA / arch_layout 的 share 层）与梯度检查点不兼容");
        checkpoint_every_ = stride;
    }
    [[nodiscard]] std::size_t cla_group() const noexcept { return cla_group_; }
    [[nodiscard]] const std::vector<GptLayerEntry>& layer_layout() const noexcept { return layout_; }
    [[nodiscard]] std::string layer_layout_text() const
    { return format_gpt_layout(std::span<const GptLayerEntry>(layout_)); }
    [[nodiscard]] std::size_t checkpoint_every() const noexcept { return checkpoint_every_; }

    // ── activation offload（L1-offload）开关 ──
    // 启用后：forward 把每块内部激活搬 host-visible（释放 device-local VRAM），
    // backward 拷回再反向（不重算，FLOPs 保持 1.0×，代价是 PCIe 传输）。
    void set_activation_offload(bool enabled) override
    {
        // Leader KV must survive all dependent blocks; per-block offload clears it early.
        EX_ASSERT_ALWAYS(!has_shared_kv_ || !enabled,
                         "GPTModel: shared K/V (CLA / arch_layout share) is incompatible with activation offload");
        activation_offload_ = enabled;
        for (auto& b : blocks_)
            b.set_offload_enabled(enabled);
    }
    [[nodiscard]] bool activation_offload() const noexcept { return activation_offload_; }
    [[nodiscard]] bool retains_training_activations() const noexcept override
    { return !checkpoint_mode() && !checkpoint_every_ && !activation_offload_; }

    // 实际 offload RAM 字节数：各块已创建 slab 大小之和（诊断用）
    [[nodiscard]] std::size_t offload_ram_bytes() override
    {
        std::size_t total = 0;
        for (auto& b : blocks_)
            total += b.offload_slab_bytes();
        return total;
    }

    // 梯度检查点：把模式传播给所有块与末级归一化/LM Head
    // （当本 GPTModel 整体作为 Model 的一层被置于 checkpoint 模式时生效）
    void set_checkpoint_mode(bool enabled) override
    {
        Layer::set_checkpoint_mode(enabled);
        for (auto& b : blocks_)
            b.set_checkpoint_mode(enabled);
        ln_f_->set_checkpoint_mode(enabled);
        lm_head_->set_checkpoint_mode(enabled);
    }

    void clear_cache() override
    {
        for (auto& b : blocks_)
            b.clear_cache();
        ln_f_->clear_cache();
        lm_head_->clear_cache();
        head_input_cache_ = Tensor{};
        checkpoint_inputs_.clear();
    }

    using DecodeStates = std::pair<std::vector<Tensor>, std::vector<Tensor>>;
    [[nodiscard]] exstl::Result<DecodeStates> create_decode_states(ComputeEngine& engine) const
    {
        DecodeStates states;
        auto& [k_caches, v_caches] = states;
        k_caches.reserve(blocks_.size());
        v_caches.reserve(blocks_.size());
        for (std::size_t i = 0; i < blocks_.size(); ++i)
        {
            // CLA：跟随块与组长共用同一对 cache（Tensor 浅拷贝 = 同一缓存；
            // 组长先写、跟随层后读，1 份 cache 服务整组）
            if (kv_leader_index_[i] != kNoLeader)
            {
                const std::size_t li = kv_leader_index_[i];
                Tensor kc = k_caches[li];
                Tensor vc = v_caches[li];
                k_caches.push_back(std::move(kc));
                v_caches.push_back(std::move(vc));
                continue;
            }
            EX_TRY(state, blocks_[i].attention().create_decode_state(engine));
            k_caches.push_back(std::move(state->first));
            v_caches.push_back(std::move(state->second));
        }

        return states;
    }

    // ── 增量推理：单 token 前向（KV cache）──────────────────────────
    // 流程: token_emb[token] [+ pos_emb[pos]] → N × GPTBlock.forward_step
    //       → ln_f → lm_head → (vocab_size, 1)
    // 每层的 KV cache 由调用方维护，forward_step 只负责写入和计算。
    [[nodiscard]] exstl::Result<Tensor> forward_step(ComputeEngine& engine, std::size_t token_id,
                                              std::size_t pos, std::vector<Tensor>& k_caches,
                                              std::vector<Tensor>& v_caches, std::size_t cur_len)
    {
        if (k_caches.size() != blocks_.size() || v_caches.size() != blocks_.size())
            EX_FAIL("GPTModel: decode state count does not match layer layout");
        if (cur_len >= seq_len_ || pos >= seq_len_) EX_FAIL("GPTModel: decode window exceeded");
        // 1. token embedding 查表 → (1, d_model) → transpose → (d_model, 1)
        std::vector<Scalar> id_v(1);                  // 宿主桥（17 §3 D11）
        id_v[0] = static_cast<Scalar>(token_id);
        EX_TRY(id_t, nn::upload_span(engine, 1, 1, Precision::F32, std::span(id_v)));
        EX_TRY(emb, engine.gather_rows(token_emb_, *id_t));
        EX_TRY(x_new, engine.transpose(*emb));

        // 2. 位置编码（Learned/Sinusoidal 相加；ALiBi/RoPE no-op）
        EX_TRY(x_wp, pos_encoder_->apply_step(engine, *x_new, pos));
        x_new = std::move(*x_wp);

        // 3. 逐块增量前向
        Tensor x = std::move(*x_new);
        for (std::size_t i = 0; i < blocks_.size(); ++i)
        {
            auto r = blocks_[i].forward_step(engine, x, k_caches[i], v_caches[i], cur_len);
            EX_TRY_CHECK(r);
            x = std::move(*r);
            // 按 flush_interval 拆分提交（防 TDR）
            if (flush_interval_ > 0 && (i + 1) % flush_interval_ == 0 && i + 1 < blocks_.size())
            {
                EX_TRY(fr, engine.flush_batch());
            }
        }

        // 4. 最终 LayerNorm + LM Head → (vocab_size, 1)
        EX_TRY(ln, ln_f_->forward(x));
        return head_forward_(engine, *ln);
    }

    // ── 采样生成（KV cache 增量推理）────────────────────────────────
    // 性能策略（P0 + P1 + KV cache）：
    //   P0: begin_batch/end_batch 包裹 forward_step，单次 GPU 提交。
    //   P1: 每步只上传 1 个 token ID，无需重传整个 seq_len。
    //   KV cache: 每步 attention 只计算 Q×K_history（O(seq_len) 而非 O(seq_len²)），
    //             历史 K/V 复用缓存，不重复投影。
    //   logits 直接是 (vocab_size, 1)，无需 transpose+slice。
    //
    // 滑动窗口：先用完整窗口 logits 采样，再纳入新 token 并重建最后 seq_len_ 个 token。
    // 采样配置版（P0-5）：temperature / top-k / top-p / 重复惩罚 / 种子。
    // `cfg.has_seed = true` 时用 `cfg.seed` 播种 ⇒ 同 prompt + 同 seed 输出
    // 可复现（采样器只消耗一次 dist(rng)，见 sample_next_token_ 的注释）。
    [[nodiscard]] exstl::Result<std::vector<std::size_t>>
    generate(ComputeEngine& engine, const std::vector<std::size_t>& prompt,
             std::size_t max_new_tokens, const SamplingConfig& cfg,
             std::size_t eos_token_id = static_cast<std::size_t>(-1),
             std::size_t min_new_tokens = 0)
    {
        std::vector<std::size_t> context(prompt);
        std::vector<std::size_t> generated;
        if (max_new_tokens == 0) return generated;
        if (context.empty() || seq_len_ == 0)
            EX_FAIL("GPTModel: generation requires a nonempty prompt and decode window");
        std::uint64_t seed = cfg.seed;
        if (!cfg.has_seed)
        {
            std::random_device rd;
            seed = (static_cast<std::uint64_t>(rd()) << 32) | static_cast<std::uint64_t>(rd());
        }
        std::mt19937_64 rng{seed};
        std::uniform_real_distribution<Scalar> dist(0.0, 1.0);

        EX_TRY(states, create_decode_states(engine));
        auto& [k_caches, v_caches] = *states;

        // ── prefill: 截断到 seq_len_ 长度（滑动窗口初始） ──────────────
        std::size_t start_init = 0;
        if (context.size() > seq_len_) start_init = context.size() - seq_len_;
        std::size_t cur_len = 0;
        Tensor last_logits_t;

        // ── 逐 token 填充 KV cache（prefill 与滑动窗口重建共用） ──────
        // 从 context[start..end) 逐个 forward_step，更新 cur_len 与 last_logits_t。
        // 整段包进单次 begin_batch/end_batch：GPU 下避免 O(seq) 次独立提交
        // （铁律 6）。forward_step 为纯 device-resident（不触发 host 同步），
        // 且内部按 flush_interval_ 调用 flush_batch 防 TDR。
        auto fill_cache_ = [&](std::size_t start) -> exstl::Result<void>
        {
            EX_TRY(br, engine.begin_batch());
            for (std::size_t i = start; i < context.size(); ++i)
            {
                auto r = forward_step(engine, context[i], cur_len, k_caches, v_caches, cur_len);
                if (!r)
                {
                    (void)engine.end_batch();  // 出错也收尾，避免录制状态泄漏
                    EX_TRY_CHECK(r);
                }
                last_logits_t = *r;
                ++cur_len;
            }
            EX_TRY(er, engine.end_batch());
            return {};
        };

        {
            EX_TRY(r, fill_cache_(start_init));
        }

        for (std::size_t step = 0; step < max_new_tokens; ++step)
        {
            // Sample before eviction: last_logits_t describes the entire current window.
            auto logits_v = nn::download_vector(engine, last_logits_t);  // 宿主桥
            EX_TRY_CHECK(logits_v);

            std::vector<Scalar> last_logits(vocab_size_);
            for (std::size_t v = 0; v < vocab_size_; ++v)
                last_logits[v] = (*logits_v)[v];

            // 重复惩罚 → temperature → top-k/top-p → softmax → 采样/贪心
            // （三模型共用的采样器；history = prompt + 已生成 token）
            const std::size_t next_token = sample_next_token_(
                last_logits, cfg, rng, dist, std::span<const std::size_t>(context));

            context.push_back(next_token);

            if (step >= min_new_tokens && next_token == eos_token_id) break;

            generated.push_back(next_token);
            if (step + 1 == max_new_tokens) break;

            if (cur_len == seq_len_)
            {
                // CLA followers alias the leader state; clear only independent caches.
                for (std::size_t i = 0; i < blocks_.size(); ++i)
                {
                    if (kv_leader_index_[i] != kNoLeader) continue;
                    EX_TRY_CHECK(engine.zero(k_caches[i]));
                    EX_TRY_CHECK(engine.zero(v_caches[i]));
                }
                cur_len = 0;
                EX_TRY_CHECK(fill_cache_(context.size() - seq_len_));
                continue;
            }
            // Run forward_step for next_token to write KV cache and get new logits
            EX_TRY(br, engine.begin_batch());

            auto logits_res =
                forward_step(engine, next_token, cur_len, k_caches, v_caches, cur_len);
            if (!logits_res)
            {
                (void)engine.end_batch();
                EX_TRY_CHECK(logits_res);
            }

            EX_TRY(er, engine.end_batch());

            last_logits_t = std::move(*logits_res);
            ++cur_len;
        }
        return generated;
    }

    // 旧签名（纯 temperature 采样）：语义 = SamplingConfig 全默认
    [[nodiscard]] exstl::Result<std::vector<std::size_t>>
    generate(ComputeEngine& engine, const std::vector<std::size_t>& prompt,
             std::size_t max_new_tokens, Scalar temperature = 1.0,
             std::size_t eos_token_id = static_cast<std::size_t>(-1),
             std::size_t min_new_tokens = 0)
    {
        SamplingConfig cfg;
        cfg.temperature = temperature;
        return generate(engine, prompt, max_new_tokens, cfg, eos_token_id, min_new_tokens);
    }
};
// Source-compatible all-RLA preset. No separate training or generation path.
class RAPTModel final : public GPTModel
{
public:
    RAPTModel(std::size_t vocab, std::size_t dim, std::size_t seq, std::size_t heads,
              std::size_t ff, std::size_t layers, PosEncodingType pos = PosEncodingType::RoPE,
              ActivationType activation = ActivationType::GeLU, NormType norm = NormType::LayerNorm,
              bool causal = true, PrecisionProfile precision = {})
        : GPTModel(vocab, dim, seq, heads, ff, layers, pos, activation, norm, precision, false, 0,
                   false, WeightQuant::None, false, 1,
                   std::vector<GptLayerEntry>(layers, {false, 0, AttentionKind::RLA}), causal, true)
    {
    }
    [[nodiscard]] const char* layer_name() const noexcept override { return "RAPTModel"; }
};
} // namespace nn
