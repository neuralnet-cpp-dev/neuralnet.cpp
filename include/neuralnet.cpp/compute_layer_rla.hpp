#pragma once

#include "compute_layer_base.hpp"
#include "compute_layer_mlp.hpp"
#include "compute_layer_feedforward.hpp"
#include "compute_layer_attention.hpp"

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
// ══════════════════════════════════════════════════════════════════════════
// ReLULinearAttention — RLA-2：极简硬截断线性注意力（docs/development/08-rapt-algorithm.md）
//
// 算法（RLA-2，修正版；causal / bidirectional 均支持）：
//   q' = ReLU(RoPE(q)), k' = ReLU(RoPE(k)), v = W_v·x（V 不做 ReLU）
//   分子 num_t  = B_t · q'_t,   B_t = Σ_{i∈S_t} v_i k'_i^T
//   分母 den_t  = q'_t · z_t + ε,  z_t = Σ_{i∈S_t} k'_i
//   out_t = num_t / den_t
//   其中 S_t = { i<=t }（causal）或 { 全部 }（bidirectional）。
//
// 与原版 RLA 的关键差异（08-rapt-algorithm.md §3 家族演进）：
//   * 分母：Sum 归一化（加权平均）替代 L2 归一化（余弦约束）
//     → 输出量级恒定（不随 √L 增长），梯度流更平稳。
//   * 无 A 状态（Σ k'k'^T）：分母仅依赖 z = Σk'，无需二次型。
//   * 推理：O(d²) 每步（B 状态 + z 状态，替代原版 A + B）。
//
// 关键性质：
//   * 训练复杂度 O(L·d_k²)，推理每步 O(d_k²)，无 O(L²) 物化。
//   * 施加顺序：RoPE → ReLU（先旋转后截断，否则丢位置信息）。
//   * 文档感知：文档边界处重置运行态（前缀/后缀在同文档内）。
//
// 增量推理（forward_step）：
//   维护 B_state (d_model, d_k) 和 z_state (d_model, 1)：
//     B += k' ⊗ v,  z += k'
//     out = B·q' / (q'·z + ε)
//   每步 O(d_k²)，与序列长度无关。
// ══════════════════════════════════════════════════════════════════════════
class ReLULinearAttention final : public DecoderAttention
{
private:
    std::size_t d_model_;
    std::size_t num_heads_;
    std::size_t d_k_;
    std::size_t seq_len_;    // 单样本序列长度（0 = 单样本，cols 即 seq）
    ContextPolicy context_;
    bool causal_;            // true=因果前缀和；false=全量双向
    // 位置编码策略（注意力层自持；非 RoPE 类型 = 恒等 → 热路径无标志位判断）
    std::unique_ptr<PositionEncoder> pos_;
    // 投影层走线性层工厂（与 AttentionBase/FeedForward/GPTModel 同一形态）。
    // RAPT 明确拒绝 T1_58（`--arch rapt --precision-param t1_58` 前置报错），
    // 故工厂恒返回 Linear；成员用 unique_ptr 是为了与其余复合层同构。
    std::unique_ptr<Layer> w_q_, w_k_, w_v_, w_o_;

    // forward 缓存（backward 用）
    Tensor Qp_cache_;        // (BH*d_k, seq) ReLU(RoPE(Q))
    Tensor Kp_cache_;        // (BH*d_k, seq) ReLU(RoPE(K))
    Tensor V_re_cache_;      // (BH*d_k, seq) V（不 ReLU、不 RoPE）
    std::size_t batch_cache_ = 0;
    std::size_t seq_cache_ = 0;

    // z-scan 缓存：V_ones / e_0 用于计算 z = Σk'（RLA-2 分母）
    Tensor V_ones_cache_;    // (BH*dk, seq) 全1矩阵
    Tensor e_0_cache_;       // (BH*dk, seq) 每头首行=1、其余=0（单位向量）
    std::size_t ones_BH_ = 0;
    std::size_t ones_seq_ = 0;

    // #P7：decode 分母 q'·z 的设备侧「每头标量展开」索引（(H*dk, 1) F32，
    // idx[h*dk+j] = h）。由 construct 期形状决定，init 期建一次；decode 热路径
    // 用它把 (H,1) 的分母 gather 成 (H*dk,1)，不产生任何 PCIe 往返。
    Tensor den_idx_;

    // RMSNorm 缓存（RLA-2：投影后 RMSNorm → RoPE → ReLU）
    Tensor Q_normed_cache_;   // (BH*dk, seq) — RMSNorm(Q) before RoPE
    Tensor K_normed_cache_;   // (BH*dk, seq) — RMSNorm(K) before RoPE
    Tensor Q_rms_inv_cache_;  // (BH, seq) — per-head 1/rms for Q
    Tensor K_rms_inv_cache_;  // (BH, seq) — per-head 1/rms for K

    // 文档感知：每位置文档 id（batch-major，size = batch*seq）；空=无文档感知
    std::vector<std::size_t> doc_ids_;
    bool has_doc_ids_ = false;

    // 由 doc_ids_ 构建文档边界向量（size = batch*seq）：boundary[b*seq+t]=1
    // 表示位置 t 是文档起点（t==0 或与前一位置文档不同）。
    [[nodiscard]] std::vector<uint8_t> build_boundary_(std::size_t batch, std::size_t seq) const
    {
        std::vector<uint8_t> boundary;
        if (!has_doc_ids_) return boundary;
        boundary.assign(batch * seq, 0);
        for (std::size_t b = 0; b < batch; ++b)
            for (std::size_t t = 0; t < seq; ++t)
                if (t == 0 || doc_ids_[b * seq + t] != doc_ids_[b * seq + t - 1])
                    boundary[b * seq + t] = 1;
        return boundary;
    }

    // (1,1) dummy 张量（清零）：空参数占位，规避 0 字节 GPU buffer（铁律 9）
    [[nodiscard]] exstl::Result<Tensor> make_dummy_(ComputeEngine& engine)
    {
        // RV-02：工厂已是 Result —— 分配失败原因直接上抛，不必再靠 valid() 兜底
        // （旧形态下 zero→import 只会报笼统的 "invalid tensor"，掩盖显存/设备原因）。
        EX_TRY(d_r, engine.try_create_tensor(1, 1));
        Tensor d = std::move(*d_r);
        EX_TRY(r, engine.zero(d));
        return d;
    }

    // 确保 V_ones / e_0 缓存与当前 BH·dk × seq 尺寸匹配。
    // 返回 Result：分配/upload 失败（常见为显存不足）时传播真实错误，
    // 避免后续 scan/outer_col 对空张量报 "import: invalid tensor" 掩盖根因。
    [[nodiscard]] exstl::Result<void> ensure_ones_(ComputeEngine& engine, std::size_t BH, std::size_t dk,
                                            std::size_t seq)
    {
        // 两个缓存都有效且尺寸匹配才命中（避免半初始化：V_ones 有效但 e_0 缺失）。
        if (ones_BH_ == BH && ones_seq_ == seq && V_ones_cache_.valid() && e_0_cache_.valid())
            return {};
        const std::size_t rows = BH * dk;
        // V_ones：全1（声明式常数初始化，M2 InitSpec）
        V_ones_cache_ =
            engine.create_tensor(rows, seq, Precision::F32, InitSpec::constant(Scalar{1}));
        if (!V_ones_cache_.valid()) EX_FAIL("ensure_ones_: V_ones 分配失败");
        // e_0：每头首行=1，其余=0（用于 suffix(scale·q) 的外积构造）
        std::vector<Scalar> e0(rows * seq, Scalar{0});   // 宿主桥（17 §3 D11）
        for (std::size_t bh = 0; bh < BH; ++bh)
            for (std::size_t t = 0; t < seq; ++t)
                e0[(bh * dk) * seq + t] = Scalar{1};
        auto e0t = nn::upload_span(engine, rows, seq, Precision::F32, std::span(e0));
        EX_TRY_CHECK(e0t);
        e_0_cache_ = std::move(*e0t);
        ones_BH_ = BH;
        ones_seq_ = seq;
        return {};
    }

    // ── 逐头 RMSNorm 前向（RLA-2：投影后 RMSNorm → RoPE → ReLU） ────
    // 对 (BH*dk, seq) 张量的每个 dk 块独立归一化：y = x / sqrt(mean(x²) + eps)
    // 无学习参数（固定增益=1），符合极简原则。
    [[nodiscard]] exstl::Result<Tensor> rms_norm_forward_(ComputeEngine& engine, const Tensor& input,
                                                   std::size_t BH, std::size_t dk, std::size_t seq,
                                                   Tensor* rms_inv_out)
    {
        const Scalar inv_dk = Scalar{1} / static_cast<Scalar>(dk);
        const Scalar eps = Scalar{1e-5};
        // RV-02：分配失败原因直接上抛。
        // P2-3：输出精度必须**与本函数内部的 DSL 求值精度一致**（`p_.compute`）
        // ——此前默认 F32，而内部逐头 op 在 `--f16` 下产 f16 → `insert_rows`
        // 的 dst/src 精度错配（dst 按自己精度选槽位，src 是另一种 → 断言）。
        EX_TRY(output_r, engine.try_create_tensor(BH * dk, seq, p_.compute));
        Tensor output = std::move(*output_r);
        // rms_inv_out == nullptr（checkpoint 模式）：不收集逐头 1/rms 缓存，
        // backward 由 forward_recompute 重建。
        //
        // P4-2（2026-10-15）：收集路径改为**设备侧拼装**。旧写法每头一次
        // `download_vector`（= to_matrix ⇒ wait_in_flight 抽干整条流水线）+ 末尾
        // 一次 upload ⇒ 每个 norm 调用 BH 次 GPU→CPU→GPU 往返。实测（RAPT 训练，
        // 850M / d128·h4·L4 / seq128 / b8）该往返占墙钟 **75%**（256 次 to_matrix
        // 与 258 次 begin/end_batch per step；GPT 同配置只有 2 次 begin_batch）。
        // 新写法：一次 (BH,seq) F32 张量 + 逐头 `cast_into → insert_rows`，全部在
        // 设备内完成（无 fence 等待、无 staging 传输）。
        // 精度与旧路**逐位一致**：旧路以 P=F32 精确升位下载、再以 F32 回传；这里
        // 对 f16 的 1/rms 先 `cast_into` 到 F32（f16→f32 精确）再插入 ⇒ 数值不变。
        Tensor rms_out;      // 目标 (BH, seq) F32（缓存张量恒 F32，与旧路同）
        Tensor ri_f32;       // f16 路径的 (1, seq) F32 落点（cast_into 不替换对象）
        if (rms_inv_out)
        {
            EX_TRY(ro, engine.try_create_tensor(BH, seq, Precision::F32));
            rms_out = std::move(*ro);
            if (p_.compute != Precision::F32)
            {
                EX_TRY(rs, engine.try_create_tensor(1, seq, Precision::F32));
                ri_f32 = std::move(*rs);
            }
        }
        for (std::size_t bh = 0; bh < BH; ++bh)
        {
            EX_TRY(x, engine.slice_rows(input, bh * dk, dk));
            // "乘 x² → 列归约 → 乘 1/dk → 加 eps → rsqrt"按两步 DSL 执行：
            //   ① 归约出 (1,seq) 向量；② 在 (1,seq) 小向量上做后处理。
            // 必须分两步：归约融合 shader 尚不支持"归约后仍有逐元素后处理"
            // 的形态（GPU 侧会静默错值，见 GpuEngine::eval_expr_reduce 的显式
            // 拒绝）；1/dk、eps 由 RParam 承载 → 值不进 expr_spec_key。
            auto s = dsl::compute_reduce(engine, dsl::col_reduce_sum(dsl::leaf(*x) * dsl::leaf(*x)),
                                         dk, seq, p_.compute);
            EX_TRY_CHECK(s);
            auto ri = dsl::compute(
                engine, dsl::rsqrt(dsl::leaf(*s) * dsl::rparam(inv_dk) + dsl::rparam(eps)),
                s->rows(), s->cols(), p_.compute);
            EX_TRY_CHECK(ri);
            if (rms_inv_out)
            {
                if (ri_f32.valid())
                {
                    EX_TRY(c32, engine.cast_into(*ri, ri_f32));
                    EX_TRY(ins_ri, engine.insert_rows(rms_out, bh, ri_f32));
                }
                else
                {
                    EX_TRY(ins_ri, engine.insert_rows(rms_out, bh, *ri));
                }
            }
            auto n =
                dsl::compute(engine, dsl::leaf(*x) * dsl::col_broadcast(*ri), dk, seq, p_.compute);
            EX_TRY_CHECK(n);
            EX_TRY(ins, engine.insert_rows(output, bh * dk, *n));
        }
        if (rms_inv_out) *rms_inv_out = std::move(rms_out);
        return output;
    }

    // ── 逐头 RMSNorm 反向 ───────────────────────────────────────────
    // dL/dx = (1/rms) · (g - y · (g·y)/dk)
    // 其中 y = normed（缓存），rms = 1/rms_inv（缓存）。
    [[nodiscard]] exstl::Result<Tensor> rms_norm_backward_(ComputeEngine& engine, const Tensor& grad,
                                                    const Tensor& normed, const Tensor& rms_inv,
                                                    std::size_t BH, std::size_t dk, std::size_t seq)
    {
        const Scalar inv_dk = Scalar{1} / static_cast<Scalar>(dk);
        // RV-02：分配失败原因直接上抛（同前向：精度与内部 DSL 一致，P2-3）
        EX_TRY(output_r, engine.try_create_tensor(BH * dk, seq, p_.compute));
        Tensor output = std::move(*output_r);
        for (std::size_t bh = 0; bh < BH; ++bh)
        {
            EX_TRY(gy, engine.slice_rows(grad, bh * dk, dk));
            EX_TRY(y, engine.slice_rows(normed, bh * dk, dk));
            EX_TRY(ri, engine.slice_rows(rms_inv, bh, 1));
            // m = (1/dk) · col_reduce_sum(gy * y)  → (1, seq)
            // 归约与后处理分两步（原因同上：归约融合 shader 不支持归约后后处理）
            auto m_raw = dsl::compute_reduce(
                engine, dsl::col_reduce_sum(dsl::leaf(*gy) * dsl::leaf(*y)), dk, seq, p_.compute);
            EX_TRY_CHECK(m_raw);
            auto m = dsl::compute(engine, dsl::leaf(*m_raw) * dsl::rparam(inv_dk), m_raw->rows(),
                                  m_raw->cols(), p_.compute);
            EX_TRY_CHECK(m);
            // grad_x = (gy − m·y) · rms_inv：三式合一，单次遍历、无中间张量
            auto gx = dsl::compute(engine,
                                   (dsl::leaf(*gy) - dsl::col_broadcast(*m) * dsl::leaf(*y)) *
                                       dsl::col_broadcast(*ri),
                                   dk, seq, p_.compute);
            EX_TRY_CHECK(gx);
            EX_TRY(ins, engine.insert_rows(output, bh * dk, *gx));
        }
        return output;
    }

    // ── 逐头 RMSNorm 反向后处理（Q/K 各一次，原地替换）───────────────────
    [[nodiscard]] exstl::Result<void> rms_norm_backward_inplace_(ComputeEngine& engine, Tensor& g,
                                                                 const Tensor& normed,
                                                                 const Tensor& rms_inv,
                                                                 std::size_t batch, std::size_t seq)
    {
        EX_TRY(r, rms_norm_backward_(engine, g, normed, rms_inv, batch * num_heads_, d_k_, seq));
        g = std::move(*r);
        return {};
    }

    // ── 扫描求 gQ/gK/gV（backward 的主段）────────────────────────────────
    // 输入 gcr = dO 在 (BH*dk, seq) 布局。输出 gQ/gK/gV（同布局，均**未过** ReLU
    // 反向）：z-scan 取分母的 z、主扫描读出 B^T·g 与 r = g·(B·q)、因果走一次
    // suffix(dB) 与一次 suffix(scale·q)（双向走全集常数 + 行和）。文档边界张量
    // 与中间量全部留在本函数内。
    [[nodiscard]] exstl::Result<void> attention_backward_scan_(ComputeEngine& engine,
                                                               const Tensor& gcr,
                                                               std::size_t batch, std::size_t seq,
                                                               Tensor& gQt, Tensor& gKt,
                                                               Tensor& gVt)
    {
        const std::size_t BH = batch * num_heads_;
        const std::size_t BHdk = BH * d_k_;
        Tensor boundary_t;
        bool has_bnd = false;
        if (has_doc_ids_)
        {
            const auto boundary = build_boundary_(batch, seq);
            std::vector<Scalar> bm(batch * seq, Scalar{0});   // 宿主桥（17 §3 D11）
            for (std::size_t i = 0; i < boundary.size(); ++i)
                bm[i] = static_cast<Scalar>(boundary[i]);
            auto bt = nn::upload_span(engine, 1, batch * seq, Precision::F32, std::span(bm));
            EX_TRY_CHECK(bt);
            boundary_t = std::move(*bt);
            has_bnd = true;
        }
        else
        {
            EX_TRY(bd, make_dummy_(engine));
            boundary_t = std::move(*bd);
        }
        EX_TRY(dummy_r, make_dummy_(engine));
        const Tensor& dummy = *dummy_r;

        // ── z-scan：获取 z 和 q·z（backward 需要 z 向量） ────────────
        EX_TRY(ones_r, ensure_ones_(engine, BH, d_k_, seq));
        auto Z_sc =
            engine.scan_prefix_outer(Kp_cache_, V_ones_cache_, Qp_cache_, V_ones_cache_, dummy,
                                     dummy, false, d_k_, num_heads_, causal_, boundary_t, has_bnd);
        EX_TRY_CHECK(Z_sc);
        auto u_r = engine.slice_rows(*Z_sc, 0, BHdk);         // q·z（标量重复 dk 次）
        EX_TRY_CHECK(u_r);
        auto z2_r = engine.slice_rows(*Z_sc, 2 * BHdk, BHdk); // dk·z（向量）
        EX_TRY_CHECK(z2_r);
        auto z_inv_r = dsl::compute(
            engine, dsl::leaf(*z2_r) * dsl::rparam(Scalar{1} / static_cast<Scalar>(d_k_)),
            z2_r->rows(), z2_r->cols(), p_.compute);
        EX_TRY_CHECK(z_inv_r); // z = [2)/dk

        // ── pass 1：主扫描，读出 B^T·g 和 r = g·(B·q) ────────────
        auto Sc = engine.scan_prefix_outer(Kp_cache_, V_re_cache_, Qp_cache_, gcr, dummy, dummy,
                                           false, d_k_, num_heads_, causal_, boundary_t, has_bnd);
        EX_TRY_CHECK(Sc);
        auto BTR_r = engine.slice_rows(*Sc, 2 * BHdk, BHdk);  // B^T·g
        EX_TRY_CHECK(BTR_r);
        auto r_r = engine.slice_rows(*Sc, 4 * BHdk, BHdk);    // r = g·(B·q)
        EX_TRY_CHECK(r_r);

        // ── 公共中间量（逐元素链全融合为 DSL，消除 inv/den² 中间缓冲）──
        //   gnum = g/(u+ε)           （分子梯度，用于 outer→dB）
        //   scale = -r/(u+ε)²        （分母修正系数，用于 gQ/gK）
        //   gQt  = B^T·g/(u+ε) + scale·z   （gQ 完整表达式）
        const std::size_t cRows = (*u_r).rows(), cCols = (*u_r).cols();
        auto gnum_r = dsl::compute(engine, dsl::leaf(gcr) / (dsl::leaf(*u_r) + Scalar{1e-4}), cRows,
                                   cCols, p_.compute);
        EX_TRY_CHECK(gnum_r);
        auto scale_r = dsl::compute(engine,
                                    dsl::neg(dsl::leaf(*r_r)) / ((dsl::leaf(*u_r) + Scalar{1e-4}) *
                                                                 (dsl::leaf(*u_r) + Scalar{1e-4})),
                                    cRows, cCols, p_.compute);
        EX_TRY_CHECK(scale_r); // -r/den²（标量重复 dk 次）

        // ── gQ = B^T·gnum + scale·z（全链融合为单 kernel） ─────────────
        auto gQt_r = dsl::compute(engine,
                                  dsl::leaf(*BTR_r) / (dsl::leaf(*u_r) + Scalar{1e-4}) +
                                      dsl::leaf(*scale_r) * dsl::leaf(*z_inv_r),
                                  cRows, cCols, p_.compute);
        EX_TRY_CHECK(gQt_r);
        gQt = std::move(*gQt_r);

        // ── gV 和 gK ─────────────────────────────────────────────────
        // dB = outer(gnum, q) — dL/dB 矩阵
        EX_TRY(dB_r, engine.outer_col(*gnum_r, Qp_cache_, dummy, d_k_, false));

        if (causal_)
        {
            // 因果：S_B = suffix(dB)，gV = S_B·k，gK_B = S_B^T·v
            auto SBc_r = engine.scan_suffix_outer(*dB_r, Kp_cache_, V_re_cache_, d_k_, num_heads_,
                                                  true, boundary_t, has_bnd);
            EX_TRY_CHECK(SBc_r);
            EX_TRY(gv_r, engine.slice_rows(*SBc_r, 0, BHdk));
            gVt = std::move(*gv_r);
            EX_TRY(gK_B_r, engine.slice_rows(*SBc_r, 2 * BHdk, BHdk));

            // suffix(scale·q)：D = outer(q, e_0, scale)，suffix(D)·e_0
            EX_TRY(D_zq_r, engine.outer_col(Qp_cache_, e_0_cache_, *scale_r, d_k_, true));
            auto SZ_r = engine.scan_suffix_outer(*D_zq_r, e_0_cache_, e_0_cache_, d_k_, num_heads_,
                                                 true, boundary_t, has_bnd);
            EX_TRY_CHECK(SZ_r);
            EX_TRY(suffix_sq_r, engine.slice_rows(*SZ_r, 0, BHdk));
            auto gk_r = dsl::compute(engine, dsl::leaf(*gK_B_r) + dsl::leaf(*suffix_sq_r),
                                     gK_B_r->rows(), gK_B_r->cols(), p_.compute);
            EX_TRY_CHECK(gk_r);
            gKt = std::move(*gk_r);
        }
        else
        {
            // 双向：A/B 为全集常数 → dB 在所有位置广播相同值
            // 归约步用 dsl::compute_reduce
            auto dB_sum_r = dsl::compute_reduce(engine, dsl::row_reduce_sum(dsl::leaf(*dB_r)),
                                                dB_r->rows(), dB_r->cols(), p_.compute);
            EX_TRY_CHECK(dB_sum_r);
            // Bb = row_broadcast(dB_sum)：单条表达式一次 dispatch 完成，
            // 不物化中间张量。
            // 注：IR 规定"输出 = 最后一条指令的 dst"，故**单视图表达式不合法**
            // （指令表为空会被 validate_expr_spec 拒绝）。这里与一个**运行时 0**
            // （RParam，编译期无法被常量折叠掉）相加，使表达式合法且语义不变。
            auto Bb_r = dsl::compute(engine, dsl::row_broadcast(*dB_sum_r) + dsl::rparam(Scalar{0}),
                                     BHdk * d_k_, seq, p_.compute);
            EX_TRY_CHECK(Bb_r);
            auto SBc_r = engine.scan_suffix_outer(*Bb_r, Kp_cache_, V_re_cache_, d_k_, num_heads_,
                                                  false, dummy, false);
            EX_TRY_CHECK(SBc_r);
            EX_TRY(gv_r, engine.slice_rows(*SBc_r, 0, BHdk));
            gVt = std::move(*gv_r);
            EX_TRY(gK_B_r, engine.slice_rows(*SBc_r, 2 * BHdk, BHdk));

            // 双向 gK 的常数项：Σ_t scale_t · q_t（逐元素链与行归约融合为单次
            // dispatch，不物化 scale_q 中间张量）
            auto tsq_r = dsl::compute_reduce(
                engine, dsl::row_reduce_sum(dsl::leaf(*scale_r) * dsl::leaf(Qp_cache_)), BHdk, seq,
                p_.compute);
            EX_TRY_CHECK(tsq_r);
            // gk = gK_B + row_broadcast(tsq)：单条表达式一次 dispatch 完成
            // （不物化中间张量）
            auto gk_r = dsl::compute(engine, dsl::leaf(*gK_B_r) + dsl::row_broadcast(*tsq_r),
                                     gK_B_r->rows(), gK_B_r->cols(), p_.compute);
            EX_TRY_CHECK(gk_r);
            gKt = std::move(*gk_r);
        }
        return {};
    }

public:
    ReLULinearAttention(std::size_t d_model, std::size_t num_heads, std::size_t seq_len = 0,
                        bool causal = true, PosEncodingType pos_enc = PosEncodingType::RoPE, ContextPolicy context = {})
        : d_model_(d_model), num_heads_(num_heads), d_k_(d_model / num_heads), seq_len_(seq_len),
          context_(context), causal_(causal), w_q_(make_linear_layer(d_model, d_model)),
          w_k_(make_linear_layer(d_model, d_model)), w_v_(make_linear_layer(d_model, d_model)),
          w_o_(make_linear_layer(d_model, d_model))
    {
        // RV-01：整除不成立 → d_k_ 错值（除零/越界索引）在后续热路径静默发生
        EX_ASSERT_ALWAYS(d_model % num_heads == 0,
                         "ReLULinearAttention: d_model must be divisible by num_heads");
        EX_ASSERT_ALWAYS(d_model % num_heads == 0 && (d_model / num_heads) % 2 == 0,
                         "ReLULinearAttention: RoPE requires even d_k");
        // 注意力侧位置编码由本层自持（Learned/Sinusoidal 在 Q/K 侧是恒等）
        pos_ = make_attention_position_encoder(pos_enc, d_k_, num_heads_);
    }

    [[nodiscard]] exstl::Result<void> init_impl(ComputeEngine& engine) override
    {
        EX_TRY(r1, w_q_->init(engine));
        EX_TRY(r2, w_k_->init(engine));
        EX_TRY(r3, w_v_->init(engine));
        EX_TRY(r4, w_o_->init(engine));
        // #P7：分母展开索引（一次上传，decode 热路径零宿主桥）
        {
            const std::size_t rows = num_heads_ * d_k_;
            std::vector<Scalar> idx(rows);
            for (std::size_t h = 0; h < num_heads_; ++h)
                for (std::size_t j = 0; j < d_k_; ++j)
                    idx[h * d_k_ + j] = static_cast<Scalar>(h);
            auto t = nn::upload_span(engine, rows, 1, Precision::F32, std::span(idx));
            EX_TRY_CHECK(t);
            den_idx_ = std::move(*t);
        }
        // pos_ 不在此 init（注入的是模型级对象，由模型自己 init；RoPE 无需 init）
        return {};
    }

    // ── D7：精度下传 ─────────────────────────────────────────────────────
    // 4 个投影是 `param_children()` 里的子层，profile 由基类默认广播覆盖；
    // 位置编码器不是 Layer（注入的策略对象），必须在此显式转发——漏传时
    // `--f16` 下 RoPE 的 DSL 求值退回 F32，静默丢掉存储收益。
    void set_precision_profile(const PrecisionProfile& profile) override
    {
        Layer::set_precision_profile(profile);
        if (pos_) pos_->set_precision_profile(profile);
    }

    std::vector<TensorRef> parameters() override
    {
        return collect_refs(w_q_->parameters(), w_k_->parameters(), w_v_->parameters(),
                            w_o_->parameters());
    }

    // 子层结构（部署格式的完整遍历；顺序 = 上面 `parameters()` 的拼接顺序）
    [[nodiscard]] std::vector<Layer*> param_children() noexcept override
    { return {w_q_.get(), w_k_.get(), w_v_.get(), w_o_.get()}; }

    std::vector<TensorRef> param_gradients() override
    {
        return collect_refs(w_q_->param_gradients(), w_k_->param_gradients(),
                            w_v_->param_gradients(), w_o_->param_gradients());
    }

    void set_checkpoint_mode(bool enabled) override
    {
        Layer::set_checkpoint_mode(enabled);
        w_q_->set_checkpoint_mode(enabled);
        w_k_->set_checkpoint_mode(enabled);
        w_v_->set_checkpoint_mode(enabled);
        w_o_->set_checkpoint_mode(enabled);
    }

    void clear_cache() override
    {
        Qp_cache_ = Tensor{};
        Kp_cache_ = Tensor{};
        V_re_cache_ = Tensor{};
        Q_normed_cache_ = Tensor{};
        K_normed_cache_ = Tensor{};
        Q_rms_inv_cache_ = Tensor{};
        K_rms_inv_cache_ = Tensor{};
        batch_cache_ = 0;
        seq_cache_ = 0;
        w_q_->clear_cache();
        w_k_->clear_cache();
        w_v_->clear_cache();
        w_o_->clear_cache();
    }

    // 文档感知：记录每位置文档 id（batch-major），forward/backward 据此
    // 在文档边界重置运行态（每个 token 只聚合本文档内前缀）。
    void set_doc_ids(std::span<const std::size_t> ids) override
    {
        if (ids.empty())
        {
            doc_ids_.clear();
            has_doc_ids_ = false;
            return;
        }
        doc_ids_.assign(ids.begin(), ids.end());
        has_doc_ids_ = true;
    }

    // 绝对位置偏移（滑动窗生成用）：转发给位置编码策略（RoPE 生效，其余 no-op），
    // 使重计算式生成的位置从真实起点算起而非每次从 0 重置。
    void set_position_offset(std::size_t off) { pos_->set_position_offset(off); }

    std::vector<TensorRef> activation_cache() override
    {
        std::vector<TensorRef> r;
        if (Qp_cache_.valid()) r.emplace_back(Qp_cache_);
        if (Kp_cache_.valid()) r.emplace_back(Kp_cache_);
        if (V_re_cache_.valid()) r.emplace_back(V_re_cache_);
        // RLA-2 的 RMSNorm 反向缓存（契约：activation_cache 必须覆盖 backward
        // 所需的全部激活，offload 才能完整换出并恢复）
        if (Q_normed_cache_.valid()) r.emplace_back(Q_normed_cache_);
        if (K_normed_cache_.valid()) r.emplace_back(K_normed_cache_);
        if (Q_rms_inv_cache_.valid()) r.emplace_back(Q_rms_inv_cache_);
        if (K_rms_inv_cache_.valid()) r.emplace_back(K_rms_inv_cache_);
        auto wq = w_q_->activation_cache();
        r.insert(r.end(), wq.begin(), wq.end());
        auto wk = w_k_->activation_cache();
        r.insert(r.end(), wk.begin(), wk.end());
        auto wv = w_v_->activation_cache();
        r.insert(r.end(), wv.begin(), wv.end());
        auto wo = w_o_->activation_cache();
        r.insert(r.end(), wo.begin(), wo.end());
        return r;
    }

    // ══════════════════════════════════════════════════════════════════════
    // RLA-2 前向（批量）：输入 X (d_model, batch·seq) → 输出 (d_model, batch·seq)
    //
    // 分母用 Sum 归一化（RLA-2 核心改动）：
    //   den_t = q'_t · z_t + ε,  z_t = Σ_{i≤t} k'_i
    //
    // 实现：两次 scan_prefix_outer（主扫描 + z-scan），z-scan 用 V=ones 获得 z。
    // ══════════════════════════════════════════════════════════════════════
    [[nodiscard]] exstl::Result<Tensor> forward(const Tensor& input) override
    {
        ComputeEngine& engine = engine_ref();
        if (input.rows() != d_model_) EX_FAIL("ReLULinearAttention forward: input shape mismatch");
        const std::size_t total = input.cols();
        const std::size_t seq = (seq_len_ > 0) ? seq_len_ : total;
        const std::size_t batch = (seq_len_ > 0) ? (total / seq_len_) : 1;
        if (total != batch * seq)
            EX_FAIL("ReLULinearAttention forward: cols not divisible by seq_len");
        const std::size_t H_dk = num_heads_ * d_k_;

        EX_TRY(q_res, w_q_->forward(input));
        EX_TRY(k_res, w_k_->forward(input));
        EX_TRY(v_res, w_v_->forward(input));

        Tensor Q, K, V;   // (BH*dk, seq) rearranged
        if (batch > 1)
        {
            EX_TRY(qr, engine.rearrange_3d(*q_res, H_dk, batch, seq, false));
            Q = std::move(*qr);
            EX_TRY(kr, engine.rearrange_3d(*k_res, H_dk, batch, seq, false));
            K = std::move(*kr);
            EX_TRY(vr, engine.rearrange_3d(*v_res, H_dk, batch, seq, false));
            V = std::move(*vr);
        }
        else
        {
            Q = std::move(*q_res);
            K = std::move(*k_res);
            V = std::move(*v_res);
        }

        // RLA-2：RMSNorm on Q and K（per-head, dk blocks）
        // 稳定数值分布，减少神经元死亡，保持 ReLU 硬截断纯粹性（08-rapt-algorithm.md §3）。
        // checkpoint 模式：不驻留任何 backward 缓存，交由 forward_recompute 重建。
        {
            const std::size_t BHrms = batch * num_heads_;
            auto rq = rms_norm_forward_(engine, Q, BHrms, d_k_, seq,
                                        checkpoint_mode_ ? nullptr : &Q_rms_inv_cache_);
            EX_TRY_CHECK(rq);
            Q = std::move(*rq);
            if (!checkpoint_mode_) Q_normed_cache_ = Q;
            auto rk = rms_norm_forward_(engine, K, BHrms, d_k_, seq,
                                        checkpoint_mode_ ? nullptr : &K_rms_inv_cache_);
            EX_TRY_CHECK(rk);
            K = std::move(*rk);
            if (!checkpoint_mode_) K_normed_cache_ = K;
        }

        // RoPE → ReLU（顺序必须：先旋转后截断，否则丢位置信息）
        // 非 RoPE 策略在此是恒等 → 无标志位判断
        {
            EX_TRY(qr, pos_->apply_qk(engine, Q, seq, false));
            EX_TRY(kr, pos_->apply_qk(engine, K, seq, false));
        }
        auto Qp =
            dsl::compute(engine, dsl::max(dsl::leaf(Q), Scalar{0}), Q.rows(), Q.cols(), p_.compute);
        EX_TRY_CHECK(Qp);
        auto Kp =
            dsl::compute(engine, dsl::max(dsl::leaf(K), Scalar{0}), K.rows(), K.cols(), p_.compute);
        EX_TRY_CHECK(Kp);

        Tensor out_t;
        if (context_.restricted(seq))
        {
            detail::ContextAttention local(engine, context_, num_heads_, seq, d_k_, nullptr,
                                           doc_ids_);
            EX_TRY(y, local.forward(*Qp, *Kp, V));
            out_t = std::move(*y);
        }
        else
        {
            // O(L·d_k²) 运行态前缀和扫描（消除 O(L²) 得分矩阵物化）。
            const std::size_t BH = batch * num_heads_;
            const std::size_t BHdk = BH * d_k_;
            Tensor boundary_t;
            bool has_bnd = false;
            if (has_doc_ids_)
            {
                const auto boundary = build_boundary_(batch, seq);
                std::vector<Scalar> bm(batch * seq, Scalar{0});   // 宿主桥（17 §3 D11）
                for (std::size_t i = 0; i < boundary.size(); ++i)
                    bm[i] = static_cast<Scalar>(boundary[i]);
                auto bt = nn::upload_span(engine, 1, batch * seq, Precision::F32, std::span(bm));
                EX_TRY_CHECK(bt);
                boundary_t = std::move(*bt);
                has_bnd = true;
            }
            else
            {
                EX_TRY(bd, make_dummy_(engine));
                boundary_t = std::move(*bd);
            }
            EX_TRY(dummy_r, make_dummy_(engine));
            const Tensor& dummy = *dummy_r;

            // 主扫描：读出 [0) B·P = num = B·q'（RLA-2 分子）
            auto Sc = engine.scan_prefix_outer(*Kp, V, *Qp, V, dummy, dummy, false, d_k_,
                                               num_heads_, causal_, boundary_t, has_bnd);
            EX_TRY_CHECK(Sc);
            EX_TRY(BP_r, engine.slice_rows(*Sc, 0, BHdk));

            // z-scan（RLA-2 核心）：V=ones → B_t = Σ 1·k'^T → B[*,c] = z[c]
            //   [0) B·P = q'·z（标量，头内逐行重复）
            //   [2) B^T·R = dk·z（向量，backward 用）
            EX_TRY(ones_r, ensure_ones_(engine, BH, d_k_, seq));
            auto Z_sc =
                engine.scan_prefix_outer(*Kp, V_ones_cache_, *Qp, V_ones_cache_, dummy, dummy,
                                         false, d_k_, num_heads_, causal_, boundary_t, has_bnd);
            EX_TRY_CHECK(Z_sc);
            EX_TRY(u_r, engine.slice_rows(*Z_sc, 0, BHdk));

            // den = q'·z + ε；out = num / den（逐元素链融合为单 kernel：num/(u+ε)）
            auto div_r = dsl::compute(engine, dsl::leaf(*BP_r) / (dsl::leaf(*u_r) + Scalar{1e-4}),
                                      (*BP_r).rows(), (*BP_r).cols(), p_.compute);
            EX_TRY_CHECK(div_r);
            out_t = std::move(*div_r);
        }
        Tensor concat;
        if (batch > 1)
        {
            EX_TRY(cb, engine.rearrange_3d(out_t, H_dk, batch, seq, true));
            concat = std::move(*cb);
        }
        else
        {
            concat = std::move(out_t);
        }

        // checkpoint 模式：backward 缓存全部不驻留（由 forward_recompute 重建）
        if (!checkpoint_mode_)
        {
            Qp_cache_ = std::move(*Qp);
            Kp_cache_ = std::move(*Kp);
            V_re_cache_ = std::move(V);
        }
        batch_cache_ = batch;
        seq_cache_ = seq;

        return w_o_->forward(concat);
    }

    // ══════════════════════════════════════════════════════════════════════
    // RLA-2 反向（批量）：grad_output (d_model, batch·seq) → 输入梯度
    //
    // 与原版 RLA 的差异：
    //   * 无 A 状态（Σ k'k'^T）：分母 den = q·z + ε，∂den/∂A = 0。
    //   * gQ = B^T·gnum + scale·z（替代原版 B^T·gnum + 2·ds·Aq）
    //   * gK = S_B^T·v + suffix(scale·q)（替代原版 2·S_A·k + S_B^T·v）
    //   * 无 dL/dA 项：A 不参与前向，无反向传播。
    //
    // 公式（causal，单头）：
    //   den = q·z + ε,  inv = 1/den,  gnum = g·inv
    //   r = g·(B·q),  scale = -r/den²
    //   gQ = B^T·gnum + scale·z
    //   dB = outer(gnum, q),  S_B = suffix(dB)
    //   gV = S_B·k,  gK = S_B^T·v + suffix(scale·q)
    // ══════════════════════════════════════════════════════════════════════
    [[nodiscard]] exstl::Result<Tensor> backward(const Tensor& grad_output) override
    {
        ComputeEngine& engine = engine_ref();
        // 缓存前置校验：checkpoint 模式（尚未 forward_recompute）或 offload
        // （尚未 import）下缓存为空，backward 必须立刻返回明确错误——否则空
        // 张量会流进 matmul 报出无关错误，甚至静默算出垃圾梯度。
        if (seq_cache_ == 0 || batch_cache_ == 0 || !Qp_cache_.valid() || !Kp_cache_.valid() ||
            !V_re_cache_.valid() || !Q_normed_cache_.valid() || !K_normed_cache_.valid() ||
            !Q_rms_inv_cache_.valid() || !K_rms_inv_cache_.valid())
        {
            EX_FAIL("ReLULinearAttention::backward: forward 缓存缺失"
                    "（checkpoint 模式需先 forward_recompute）");
        }
        const std::size_t seq = seq_cache_;
        const std::size_t batch = batch_cache_;
        const std::size_t H_dk = num_heads_ * d_k_;

        EX_TRY(gc, w_o_->backward(grad_output));
        Tensor gcr;
        if (batch > 1)
        {
            EX_TRY(g, engine.rearrange_3d(*gc, H_dk, batch, seq, false));
            gcr = std::move(*g);
        }
        else
        {
            gcr = std::move(*gc);
        }

        // ── 主扫描与两次 suffix 扫描：产出 gQ / gV / gK（未过 ReLU 反向）──
        Tensor gQt, gKt, gVt;
        if (context_.restricted(seq))
        {
            detail::ContextAttention local(engine, context_, num_heads_, seq, d_k_, nullptr, doc_ids_);
            EX_TRY_CHECK(local.backward(Qp_cache_, Kp_cache_, V_re_cache_, gcr, gQt, gKt, gVt));
        }
        else { EX_TRY_CHECK(attention_backward_scan_(engine, gcr, batch, seq, gQt, gKt, gVt)); }

        // ── ReLU 反向：(x>0) ? g : 0 ───────────────────────────────
        auto gq_relu = dsl::compute(
            engine, dsl::select(dsl::leaf(Qp_cache_) > Scalar{0}, dsl::leaf(gQt), Scalar{0}),
            gQt.rows(), gQt.cols(), p_.compute);
        EX_TRY_CHECK(gq_relu);
        auto gk_relu = dsl::compute(
            engine, dsl::select(dsl::leaf(Kp_cache_) > Scalar{0}, dsl::leaf(gKt), Scalar{0}),
            gKt.rows(), gKt.cols(), p_.compute);
        EX_TRY_CHECK(gk_relu);

        // ── RoPE 反向（旋转正交，逆 = 反角；非 RoPE 策略 = 恒等）──────
        {
            EX_TRY(gq, pos_->apply_qk(engine, *gq_relu, seq, true));
            EX_TRY(gk, pos_->apply_qk(engine, *gk_relu, seq, true));
        }

        // ── RLA-2 RMSNorm 反向（RoPE 反向之后、rearrange 之前） ──────
        EX_TRY_CHECK(rms_norm_backward_inplace_(engine, *gq_relu, Q_normed_cache_,
                                                Q_rms_inv_cache_, batch, seq));
        EX_TRY_CHECK(rms_norm_backward_inplace_(engine, *gk_relu, K_normed_cache_,
                                                K_rms_inv_cache_, batch, seq));

        Tensor gq_r, gk_r, gv_r;
        if (batch > 1)
        {
            EX_TRY(a, engine.rearrange_3d(*gq_relu, H_dk, batch, seq, true));
            gq_r = std::move(*a);
            EX_TRY(b, engine.rearrange_3d(*gk_relu, H_dk, batch, seq, true));
            gk_r = std::move(*b);
            EX_TRY(c, engine.rearrange_3d(gVt, H_dk, batch, seq, true));
            gv_r = std::move(*c);
        }
        else
        {
            gq_r = std::move(*gq_relu);
            gk_r = std::move(*gk_relu);
            gv_r = std::move(gVt);
        }

        EX_TRY(giq, w_q_->backward(gq_r));
        EX_TRY(gik, w_k_->backward(gk_r));
        EX_TRY(giv, w_v_->backward(gv_r));
        // grad_input = gq + gk + gv：三路累加**原地**融合为单趟（目标传递，
        // 不额外分配）；求和按 (gq + gk) + gv 的固定顺序结合，跨 run 确定
        auto acc =
            dsl::compute_into(engine, dsl::leaf(*giq) + dsl::leaf(*gik) + dsl::leaf(*giv), *giq);
        EX_TRY_CHECK(acc);
        return giq;
    }

    // ── 增量推理（RLA-2 KV cache） ──────────────────────────────────
    // RLA-2 状态：B_state (d_model, d_k) + z_state (d_model, 1)
    //   B += k' ⊗ v,  z += k'
    //   num = B·q',  den = q'·z + ε,  out = num / den
    // 每步 O(d_k²)，与序列长度无关。
    [[nodiscard]] exstl::Result<State> create_decode_state(ComputeEngine& engine) const override
    {
        if (context_.restricted(seq_len_))
        {
            const auto n = context_.capacity(seq_len_);
            EX_TRY(k, engine.try_create_tensor(n, d_model_, p_.compute));
            EX_TRY(v, engine.try_create_tensor(n, d_model_, p_.compute));
            return State{std::move(*k), std::move(*v)};
        }
        EX_TRY(b, engine.try_create_tensor(d_model_, d_k_, Precision::F32, InitSpec::zero()));
        EX_TRY(z, engine.try_create_tensor(d_model_, 1, Precision::F32, InitSpec::zero()));
        return State{std::move(*b), std::move(*z)};
    }

    [[nodiscard]] exstl::Result<Tensor> forward_step(ComputeEngine& engine, const Tensor& input,
                                                     Tensor& B_state, Tensor& z_state,
                                                     std::size_t pos) override
    {
        auto q_res = w_q_->forward(input);   // (d_model, 1) = (H*dk, 1)
        EX_TRY_CHECK(q_res);
        EX_TRY(k_res, w_k_->forward(input));
        EX_TRY(v_res, w_v_->forward(input));
        Tensor Q = std::move(*q_res), K = std::move(*k_res), V = std::move(*v_res);
        // RLA-2：RMSNorm on Q and K（per-head, dk blocks）
        {
            Tensor dummy_ri;
            EX_TRY(rq, rms_norm_forward_(engine, Q, num_heads_, d_k_, 1, &dummy_ri));
            Q = std::move(*rq);
            EX_TRY(rk, rms_norm_forward_(engine, K, num_heads_, d_k_, 1, &dummy_ri));
            K = std::move(*rk);
        }
        {
            EX_TRY(qr, pos_->apply_qk_step(engine, Q, pos, false));
            EX_TRY(kr, pos_->apply_qk_step(engine, K, pos, false));
        }
        auto Qp =
            dsl::compute(engine, dsl::max(dsl::leaf(Q), Scalar{0}), Q.rows(), Q.cols(), p_.compute);
        EX_TRY_CHECK(Qp);
        auto Kp =
            dsl::compute(engine, dsl::max(dsl::leaf(K), Scalar{0}), K.rows(), K.cols(), p_.compute);
        EX_TRY_CHECK(Kp);
        const std::size_t H = num_heads_;
        const std::size_t dk = d_k_;

        if (context_.restricted(seq_len_))
        {
            detail::ContextAttention local(engine, context_, num_heads_, seq_len_, d_k_, nullptr, {});
            EX_TRY(out, local.step(*Qp, B_state, z_state, pos, &*Kp, &V, 1));
            return w_o_->forward(*out);
        }
        // 更新运行态：B += k' ⊗ v，z += k'（原地累加，dsl::compute_into）
        // dsl::matmul(batch)：纯 {0,1} 结构（与 attention backward 同一结构 key，
        // 首次执行时现编一次后走 `.nnk` 缓存命中）
        auto B_add_r =
            dsl::compute(engine,        // v·k'^T → (H*dk, dk)
                         dsl::matmul(V, *Kp, false, true, H), V.rows(), Kp->rows() / H, p_.compute);
        EX_TRY_CHECK(B_add_r);
        {
            auto r = dsl::compute_into(engine, dsl::leaf(B_state) + dsl::leaf(*B_add_r), B_state);
            EX_TRY_CHECK(r);
        }
        {
            auto r = dsl::compute_into(engine,               // z += k'（(H*dk, 1)）
                                       dsl::leaf(z_state) + dsl::leaf(*Kp), z_state);
            EX_TRY_CHECK(r);
        }

        // num = B·q'：batched_matmul(B_state, Qp, H) → (H*dk, 1)
        // dsl::matmul(batch)：纯 {0,0} 结构（与 forward 的 num = B·q' 同一 key）
        auto num_r = dsl::compute(engine, dsl::matmul(B_state, *Qp, false, false, H),
                                  B_state.rows(), Qp->cols(), p_.compute);
        EX_TRY_CHECK(num_r);

        // den = q'·z：设备侧逐头点积（#P7）。
        // 旧写法经宿主桥（两次 download ⇒ wait_in_flight 抽干整条流水线 + 一次
        // upload，每 token 每层一次）。新写法三步全在设备内：
        //   prod   = q' ⊙ z                       (H*dk, 1) F32
        //   den_h  = grouped_reduce_sum(prod)     (H, 1)    F32（R=dk 逐头求和）
        //   den    = gather_rows(den_h, den_idx_) (H*dk, 1) 每头标量重复 dk 次
        // 精度：旧路以 Scalar(f32) 读取（f16 升位是精确的）后才相乘，故这里先把
        // 非 f32 的 q'/z **精确升**到 f32，乘积与求和都在 f32 完成。
        // ε 仍由下面的除法表达式统一添加，与 forward 的写法保持同构。
        Tensor q32, z32;
        const Tensor* qsrc = &*Qp;
        const Tensor* zsrc = &z_state;
        if (Qp->precision() != Precision::F32)
        {
            EX_TRY(qc, engine.cast(*Qp, Precision::F32));
            q32 = std::move(*qc);
            qsrc = &q32;
        }
        if (z_state.precision() != Precision::F32)
        {
            EX_TRY(zc, engine.cast(z_state, Precision::F32));
            z32 = std::move(*zc);
            zsrc = &z32;
        }
        EX_TRY(prod_r, dsl::compute(engine, dsl::leaf(*qsrc) * dsl::leaf(*zsrc), H * dk, 1,
                                    Precision::F32));
        EX_TRY(den_h, engine.grouped_reduce_sum(*prod_r, H, dk, Precision::F32));
        EX_TRY(den_t, engine.gather_rows(*den_h, den_idx_));

        // out = num / (den + ε)：与 forward 的除法（:491）**逐 token 同构**
        // （同结构 key；GPU 首次执行时按 key 现编同一份 GLSL）。
        auto out_r = dsl::compute(engine, dsl::leaf(*num_r) / (dsl::leaf(*den_t) + Scalar{1e-4}),
                                  (*num_r).rows(), (*num_r).cols(), p_.compute);
        EX_TRY_CHECK(out_r);
        return w_o_->forward(*out_r);
    }
};

} // namespace nn
