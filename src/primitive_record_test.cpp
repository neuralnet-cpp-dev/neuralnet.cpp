// ── primitive_record_test — 按族录制直接原语（C01）─────────────────────────
//
// 待证命题（42 号 §7 C01；批次 1 = 直接矩阵族）：
//   [1] 直接矩阵原语（matmul / batched_matmul / matmul_with_bias）经计划重放
//       与顺序执行**逐位一致**。两者走同一个引擎 NVI 入口、同一批数据、同一
//       设备，所以任何差异都是缺陷，不是容差问题。
//   [2] 两侧转置、奇数尺寸、尾维（K=1 / N=1）、输入别名（A 与 B 同一条存储）、
//       偏置行广播都按登记的读取关系录取。
//   [3] 无法证明的输入组合在**录制期**被拒绝且不产生计划：收缩轴不兼容、
//       偏置不是 (rows,1)、batch=0、非 FP32 形状见证。
//   [4] 直接原语与前端表达的关系只作**诊断打印**：`matmul_with_bias` 的 CPU
//       实现本身就是 DSL 表达（同一数学），而直接 `matmul` 与 `dsl::matmul` 段
//       是否同一位取决于后端 kernel——这是待测事实，不作通过判据。
//
// 判据：逐位（`matrices_bit_identical`），理由见 [1]。
// 退出码：0 = 通过，1 = 失败，77 = 无 Vulkan 设备（GPU 变体 SKIP）。
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#define NN_TEST_COUNTER g_fail
#include "test_common.hpp"

namespace
{
int g_fail = 0;
bool g_gpu = false;
std::shared_ptr<nn::ComputeEngine> g_host;   // 录制期形状见证（恒 CPU，见 declare）

[[nodiscard]] std::shared_ptr<nn::ComputeEngine> make_engine()
{
    if (!g_gpu) return nn::create_cpu_engine();
    auto gpu = nn::create_gpu_engine("");
    if (!gpu)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", nn::last_error());
        std::exit(77);
    }
    return gpu;
}

// 录制器只接受 CPU 上的 FP32 形状见证，绑定却必须落在真引擎上：同一份数据
// 因此有两个张量（数值同源，存储不同）。
struct Witness
{
    nn::Tensor host;
    nn::Tensor live;
};

[[nodiscard]] Witness make_witness(nn::ComputeEngine& engine, std::size_t rows, std::size_t cols,
                                   float base, float step)
{
    return Witness{make_tensor(*g_host, rows, cols, base, step),
                   make_tensor(engine, rows, cols, base, step)};
}

struct Recorded
{ std::shared_ptr<const nn::ModelProgram> plan; };

// body 在录制器上发射原语并返回其产物（作为计划的输出见证）。
template <class Body>
[[nodiscard]] exstl::Result<Recorded> record_kernel(std::span<const nn::Tensor> inputs,
                                                    std::span<const nn::Tensor> destinations,
                                                    std::size_t scalars, Body&& body)
{
    auto recorder = std::make_shared<nn::ModelRecorder>();
    EX_TRY_CHECK(recorder->begin_kernel(inputs, destinations, scalars));
    EX_TRY(produced, body(*recorder));
    std::vector<nn::Tensor> outputs{std::move(*produced)};
    EX_TRY(plan, recorder->seal_kernel(outputs));
    return Recorded{std::move(*plan)};
}

[[nodiscard]] std::vector<nn::Tensor> replay(nn::ComputeEngine& engine, const Recorded& recorded,
                                             std::span<const nn::Tensor> bindings,
                                             std::span<const nn::Scalar> scalars = {})
{
    auto frame = EX_UNWRAP(nn::ModelFrame::bind(recorded.plan, engine, bindings, scalars));
    return EX_UNWRAP(frame.execute());
}

void require_bits(nn::ComputeEngine& engine, const nn::Tensor& got, const nn::Tensor& want,
                  const std::string& what)
{
    if (matrices_bit_identical(download(engine, got), download(engine, want)))
    {
        std::printf("[ OK ] %s\n", what.c_str());
        return;
    }
    std::printf("[FAIL] %s：计划重放与顺序执行逐位不同\n", what.c_str());
    ++g_fail;
}

// body 返回 true 表示"录制成功"；负例要求它返回 false。
template <class Body> void require_rejected(Body&& body, const std::string& what)
{
    if (!body())
    {
        std::printf("[ OK ] %s：录制期拒绝\n", what.c_str());
        return;
    }
    std::printf("[FAIL] %s：录制期未拒绝\n", what.c_str());
    ++g_fail;
}

// ── [1] 单批矩阵乘：两侧转置 × 奇数尺寸 + 尾维 ────────────────────────────
void section_matmul(nn::ComputeEngine& engine)
{
    std::puts("── [1] matmul：两侧转置 / 奇数尺寸 / 尾维");
    // 5×3 · 3×7：三个维度都是奇数，尾维不落在向量宽度的整数倍上。
    const auto a = make_witness(engine, 5, 3, 0.5f, 0.011f);
    const auto b = make_witness(engine, 3, 7, -0.25f, 0.007f);
    const auto a_t = make_witness(engine, 3, 5, 0.5f, 0.011f);    // A 存 (K,M)
    const auto b_t = make_witness(engine, 7, 3, -0.25f, 0.007f);  // B 存 (N,K)

    struct Case
    {
        const Witness& lhs;
        const Witness& rhs;
        bool transA, transB;
        const char* tag;
    };
    const Case cases[] = {
        {a, b, false, false, "matmul 5×3 · 3×7"},
        {a, b_t, false, true, "matmul transB（B 存 7×3）"},
        {a_t, b, true, false, "matmul transA（A 存 3×5）"},
        {a_t, b_t, true, true, "matmul transA+transB"},
    };
    for (const auto& c : cases)
    {
        const nn::Tensor hosted[] = {c.lhs.host, c.rhs.host};
        const auto recorded = EX_UNWRAP(
            record_kernel(hosted, {}, 0, [&](nn::ComputeEngine& rec)
                          { return rec.matmul(c.lhs.host, c.rhs.host, c.transA, c.transB); }));
        const nn::Tensor live[] = {c.lhs.live, c.rhs.live};
        const auto outputs = replay(engine, recorded, live);
        require_bits(engine, outputs.front(),
                     EX_UNWRAP(engine.matmul(c.lhs.live, c.rhs.live, c.transA, c.transB)), c.tag);
    }

    // K=1 只剩外积；N=1 只剩行向量读出。两者的尾维处理不同。
    const auto k1a = make_witness(engine, 4, 1, 0.3f, 0.02f);
    const auto k1b = make_witness(engine, 1, 6, -0.4f, 0.013f);
    const nn::Tensor k1h[] = {k1a.host, k1b.host};
    const auto recorded_k1 = EX_UNWRAP(record_kernel(k1h, {}, 0, [&](nn::ComputeEngine& rec)
                                                     { return rec.matmul(k1a.host, k1b.host); }));
    const nn::Tensor k1[] = {k1a.live, k1b.live};
    require_bits(engine, replay(engine, recorded_k1, k1).front(),
                 EX_UNWRAP(engine.matmul(k1a.live, k1b.live)), "matmul K=1（外积）");

    const auto n1a = make_witness(engine, 4, 6, 0.2f, 0.009f);
    const auto n1b = make_witness(engine, 6, 1, 0.7f, -0.01f);
    const nn::Tensor n1h[] = {n1a.host, n1b.host};
    const auto recorded_n1 = EX_UNWRAP(record_kernel(n1h, {}, 0, [&](nn::ComputeEngine& rec)
                                                     { return rec.matmul(n1a.host, n1b.host); }));
    const nn::Tensor n1[] = {n1a.live, n1b.live};
    require_bits(engine, replay(engine, recorded_n1, n1).front(),
                 EX_UNWRAP(engine.matmul(n1a.live, n1b.live)), "matmul N=1（行读出）");

    // 输入别名：A 与 B 是同一条存储（Muon 的 X·Xᵀ）。计划里读槽重复，
    // 绑定只出现一次——这正是 bind 的 aliased 检查要放行的那种重复。
    const auto x = make_witness(engine, 4, 4, 0.1f, 0.017f);
    const nn::Tensor x_only[] = {x.host};
    const auto recorded_x =
        EX_UNWRAP(record_kernel(x_only, {}, 0, [&](nn::ComputeEngine& rec)
                                { return rec.matmul(x.host, x.host, false, true); }));
    const nn::Tensor x_live[] = {x.live};
    require_bits(engine, replay(engine, recorded_x, x_live).front(),
                 EX_UNWRAP(engine.matmul(x.live, x.live, false, true)), "matmul 输入别名（X·Xᵀ）");
}

// ── [2] 批量矩阵乘与偏置广播 ──────────────────────────────────────────────
void section_batched(nn::ComputeEngine& engine)
{
    std::puts("── [2] batched_matmul / matmul_with_bias");
    // batch=2：每个 A 是 3×4，每个 B 是 4×5，alpha 是计划的实数参数。
    const auto ba = make_witness(engine, 6, 4, 0.4f, 0.006f);
    const auto bb = make_witness(engine, 8, 5, -0.3f, 0.005f);
    const nn::Tensor bh[] = {ba.host, bb.host};
    const auto recorded = EX_UNWRAP(
        record_kernel(bh, {}, 0, [&](nn::ComputeEngine& rec)
                      { return rec.batched_matmul(ba.host, bb.host, 2, false, false, 0.5f); }));
    const nn::Tensor bl[] = {ba.live, bb.live};
    require_bits(engine, replay(engine, recorded, bl).front(),
                 EX_UNWRAP(engine.batched_matmul(ba.live, bb.live, 2, false, false, 0.5f)),
                 "batched_matmul batch=2 alpha=0.5");

    // transA：每批 A 存 (K,M)=(4,3)，M 由列数决定。
    const auto ta = make_witness(engine, 8, 3, 0.35f, -0.004f);
    const auto tb = make_witness(engine, 8, 5, -0.2f, 0.005f);
    const nn::Tensor th[] = {ta.host, tb.host};
    const auto recorded_t = EX_UNWRAP(
        record_kernel(th, {}, 0, [&](nn::ComputeEngine& rec)
                      { return rec.batched_matmul(ta.host, tb.host, 2, true, false, 1.0f); }));
    const nn::Tensor tl[] = {ta.live, tb.live};
    require_bits(engine, replay(engine, recorded_t, tl).front(),
                 EX_UNWRAP(engine.batched_matmul(ta.live, tb.live, 2, true, false, 1.0f)),
                 "batched_matmul transA（每批 4×3）");

    // 偏置是 (rows,1) 行向量：广播到每一列。
    const auto wa = make_witness(engine, 5, 3, 0.5f, 0.011f);
    const auto wb = make_witness(engine, 3, 7, -0.25f, 0.007f);
    const auto bias = make_witness(engine, 5, 1, 1.25f, -0.03f);
    const nn::Tensor wh[] = {wa.host, wb.host, bias.host};
    const auto recorded_b =
        EX_UNWRAP(record_kernel(wh, {}, 0, [&](nn::ComputeEngine& rec)
                                { return rec.matmul_with_bias(wa.host, wb.host, bias.host); }));
    const nn::Tensor wl[] = {wa.live, wb.live, bias.live};
    require_bits(engine, replay(engine, recorded_b, wl).front(),
                 EX_UNWRAP(engine.matmul_with_bias(wa.live, wb.live, bias.live)),
                 "matmul_with_bias 行广播（5×7）");
}

// ── [3] 录制期拒绝：不产生计划，错误指出操作与形状 ────────────────────────
void section_rejections()
{
    std::puts("── [3] 录制期拒绝");
    const auto a43 = make_tensor(*g_host, 4, 3);
    const auto b43 = make_tensor(*g_host, 4, 3);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a43, b43};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            return bool(rec->matmul(a43, b43));
        },
        "matmul 收缩轴不兼容（K=3 vs 4）");

    const auto a53 = make_tensor(*g_host, 5, 3);
    const auto b37 = make_tensor(*g_host, 3, 7);
    const auto bias_row = make_tensor(*g_host, 1, 7);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a53, b37, bias_row};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            return bool(rec->matmul_with_bias(a53, b37, bias_row));
        },
        "matmul_with_bias 偏置不是 (rows,1)");

    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a53, b37};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            return bool(rec->batched_matmul(a53, b37, 0));
        },
        "batched_matmul batch=0");

    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            return bool(rec->try_create_tensor(4, 3, nn::Precision::F16));
        },
        "f16 形状见证（存储精度组合的现状边界）");
}

// ── [4] 行窗口、原地族、零拷贝视图 ────────────────────────────────────────
void section_movement(nn::ComputeEngine& engine)
{
    std::puts("── [4] slice_rows / insert_rows / 原地族 / reshape");
    const auto src = make_witness(engine, 6, 3, 0.2f, 0.013f);
    const nn::Tensor sh[] = {src.host};
    const auto recorded = EX_UNWRAP(record_kernel(sh, {}, 0, [&](nn::ComputeEngine& rec)
                                                  { return rec.slice_rows(src.host, 1, 3); }));
    const nn::Tensor sl[] = {src.live};
    require_bits(engine, replay(engine, recorded, sl).front(),
                 EX_UNWRAP(engine.slice_rows(src.live, 1, 3)), "slice_rows [1,4)");

    // insert_rows 是真就地：区间之外的行必须保持缓冲里原有的值。
    const auto part = make_witness(engine, 2, 3, -0.5f, 0.02f);
    auto dst_host = make_tensor(*g_host, 6, 3);
    auto dst_plan = make_tensor(engine, 6, 3, 1.0f, -0.004f);
    auto dst_ref = make_tensor(engine, 6, 3, 1.0f, -0.004f);
    const nn::Tensor ih[] = {part.host};
    const nn::Tensor id[] = {dst_host};
    const auto rec_ins =
        EX_UNWRAP(record_kernel(ih, id, 0,
                                [&](nn::ComputeEngine& rec) -> exstl::Result<nn::Tensor>
                                {
                                    EX_TRY_CHECK(rec.insert_rows(dst_host, 2, part.host));
                                    return dst_host;
                                }));
    const nn::Tensor il[] = {part.live, dst_plan};
    const auto inserted = replay(engine, rec_ins, il);
    EX_UNWRAP(engine.insert_rows(dst_ref, 2, part.live));
    require_bits(engine, inserted.front(), dst_ref, "insert_rows 写到 [2,4)");

    // 原地加与原地缩放：目标初值非零，重放必须读改写而不是覆盖。
    const auto addend = make_witness(engine, 4, 5, 0.35f, -0.017f);
    auto acc_host = make_tensor(*g_host, 4, 5);
    auto acc_plan = make_tensor(engine, 4, 5, 0.8f, 0.006f);
    auto acc_ref = make_tensor(engine, 4, 5, 0.8f, 0.006f);
    const nn::Tensor ah[] = {addend.host};
    const nn::Tensor ad[] = {acc_host};
    const auto rec_acc =
        EX_UNWRAP(record_kernel(ah, ad, 0,
                                [&](nn::ComputeEngine& rec) -> exstl::Result<nn::Tensor>
                                {
                                    EX_TRY_CHECK(rec.accumulate(acc_host, addend.host));
                                    return acc_host;
                                }));
    const nn::Tensor al[] = {addend.live, acc_plan};
    const auto accumulated = replay(engine, rec_acc, al);
    EX_UNWRAP(engine.accumulate(acc_ref, addend.live));
    require_bits(engine, accumulated.front(), acc_ref, "accumulate 读改写（非零初值）");

    auto scale_host = make_tensor(*g_host, 3, 3);
    auto scale_plan = make_tensor(engine, 3, 3, -0.9f, 0.021f);
    auto scale_ref = make_tensor(engine, 3, 3, -0.9f, 0.021f);
    const nn::Tensor sd[] = {scale_host};
    const auto rec_scale =
        EX_UNWRAP(record_kernel({}, sd, 0,
                                [&](nn::ComputeEngine& rec) -> exstl::Result<nn::Tensor>
                                {
                                    EX_TRY_CHECK(rec.scale_inplace(scale_host, 0.25f));
                                    return scale_host;
                                }));
    const nn::Tensor scl[] = {scale_plan};
    const auto scaled = replay(engine, rec_scale, scl);
    EX_UNWRAP(engine.scale_inplace(scale_ref, 0.25f));
    require_bits(engine, scaled.front(), scale_ref, "scale_inplace 0.25");

    // reshape 是零拷贝视图：录取后只读使用（源槽与视图共享存储）。
    const auto rx = make_witness(engine, 6, 4, 0.3f, 0.011f);
    const nn::Tensor rh[] = {rx.host};
    const auto rec_view = EX_UNWRAP(record_kernel(rh, {}, 0, [&](nn::ComputeEngine& rec)
                                                  { return rec.reshape(rx.host, 3, 8); }));
    const nn::Tensor rl[] = {rx.live};
    require_bits(engine, replay(engine, rec_view, rl).front(),
                 EX_UNWRAP(engine.reshape(rx.live, 3, 8)), "reshape 6×4 → 3×8（零拷贝视图）");
}

// ── [5] 归约族与 gather/scatter ───────────────────────────────────────────
void section_reduction(nn::ComputeEngine& engine)
{
    std::puts("── [5] 归约族 / gather / scatter");
    const auto x = make_witness(engine, 5, 7, -0.6f, 0.031f);
    const nn::Tensor xh[] = {x.host};
    const nn::Tensor xl[] = {x.live};

    const auto rec_row = EX_UNWRAP(record_kernel(xh, {}, 0, [&](nn::ComputeEngine& rec)
                                                 { return rec.row_reduce_sum(x.host); }));
    require_bits(engine, replay(engine, rec_row, xl).front(),
                 EX_UNWRAP(engine.row_reduce_sum(x.live)), "row_reduce_sum 5×7 → 5×1");

    const auto rec_col = EX_UNWRAP(record_kernel(xh, {}, 0, [&](nn::ComputeEngine& rec)
                                                 { return rec.col_reduce_sum(x.host); }));
    require_bits(engine, replay(engine, rec_col, xl).front(),
                 EX_UNWRAP(engine.col_reduce_sum(x.live)), "col_reduce_sum 5×7 → 1×7");

    const auto rec_max = EX_UNWRAP(record_kernel(xh, {}, 0, [&](nn::ComputeEngine& rec)
                                                 { return rec.col_reduce_max(x.host); }));
    require_bits(engine, replay(engine, rec_max, xl).front(),
                 EX_UNWRAP(engine.col_reduce_max(x.live)), "col_reduce_max 5×7 → 1×7");

    // 分组归约：G*R 必须恰好覆盖行数（6 = 3×2）。
    const auto g = make_witness(engine, 6, 4, 0.15f, 0.022f);
    const nn::Tensor gh[] = {g.host};
    const nn::Tensor gl[] = {g.live};
    const auto rec_gs = EX_UNWRAP(record_kernel(gh, {}, 0, [&](nn::ComputeEngine& rec)
                                                { return rec.grouped_reduce_sum(g.host, 3, 2); }));
    require_bits(engine, replay(engine, rec_gs, gl).front(),
                 EX_UNWRAP(engine.grouped_reduce_sum(g.live, 3, 2)),
                 "grouped_reduce_sum 6×4 → 3×4");

    const auto rec_gm = EX_UNWRAP(record_kernel(gh, {}, 0, [&](nn::ComputeEngine& rec)
                                                { return rec.grouped_reduce_max(g.host, 3, 2); }));
    require_bits(engine, replay(engine, rec_gm, gl).front(),
                 EX_UNWRAP(engine.grouped_reduce_max(g.live, 3, 2)),
                 "grouped_reduce_max 6×4 → 3×4");

    // gather/scatter：重复项与越界索引（越界 gather 给零行，重复 scatter 累加）。
    const std::initializer_list<float> picks = {2, 2, 0, 2, 7};
    const auto table = make_witness(engine, 4, 3, 0.1f, 0.05f);
    const auto idx_host = matrix_tensor(*g_host, 5, 1, picks);
    const auto idx_live = matrix_tensor(engine, 5, 1, picks);
    const nn::Tensor gh2[] = {table.host, idx_host};
    const auto rec_gather = EX_UNWRAP(record_kernel(
        gh2, {}, 0, [&](nn::ComputeEngine& rec) { return rec.gather_rows(table.host, idx_host); }));
    const nn::Tensor gl2[] = {table.live, idx_live};
    require_bits(engine, replay(engine, rec_gather, gl2).front(),
                 EX_UNWRAP(engine.gather_rows(table.live, idx_live)),
                 "gather_rows 重复项 + 越界（零行）");

    const auto grad = make_witness(engine, 5, 3, 0.4f, -0.012f);
    auto sum_host = make_tensor(*g_host, 4, 3);
    auto sum_plan = make_tensor(engine, 4, 3, 0.7f, 0.003f);
    auto sum_ref = make_tensor(engine, 4, 3, 0.7f, 0.003f);
    const nn::Tensor sc_in[] = {idx_host, grad.host};
    const nn::Tensor sc_dst[] = {sum_host};
    const auto rec_scatter = EX_UNWRAP(
        record_kernel(sc_in, sc_dst, 0,
                      [&](nn::ComputeEngine& rec) -> exstl::Result<nn::Tensor>
                      {
                          EX_TRY_CHECK(rec.scatter_add_rows(sum_host, idx_host, grad.host));
                          return sum_host;
                      }));
    const nn::Tensor sc_live[] = {idx_live, grad.live, sum_plan};
    const auto scattered = replay(engine, rec_scatter, sc_live);
    EX_UNWRAP(engine.scatter_add_rows(sum_ref, idx_live, grad.live));
    require_bits(engine, scattered.front(), sum_ref, "scatter_add_rows 重复项累加");
}

// ── [6] 批次 2 的录制期拒绝 ──────────────────────────────────────────────
void section_rejections2()
{
    std::puts("── [6] 批次 2 录制期拒绝");
    const auto a = make_tensor(*g_host, 6, 3);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            return bool(rec->slice_rows(a, 5, 3));
        },
        "slice_rows 越界（start 5 + count 3 > 6）");
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            return bool(rec->slice_rows(a, 0, 0));
        },
        "slice_rows 空区间");

    const auto wide = make_tensor(*g_host, 2, 7);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a};
            nn::Tensor dst[] = {make_tensor(*g_host, 4, 3)};
            if (!rec->begin_kernel(in, dst, 0)) return false;
            return bool(rec->insert_rows(dst[0], 0, wide));
        },
        "insert_rows 列数不符（3 vs 7）");

    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            return bool(rec->grouped_reduce_sum(a, 2, 2));   // 2*2 != 6
        },
        "grouped_reduce G*R 未覆盖行数");

    const auto b = make_tensor(*g_host, 3, 4);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {a, b};
            nn::Tensor dst[] = {make_tensor(*g_host, 6, 3)};
            if (!rec->begin_kernel(in, dst, 0)) return false;
            return bool(rec->add_inplace(dst[0], b));   // 6×3 vs 3×4
        },
        "add_inplace 形状不符");

    // 语义图模式（无 kernel）里的 reshape 是零拷贝别名，无法证明没有写穿 ⇒ 显式错误。
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            if (!rec->begin(a, {}, {})) return false;
            return bool(rec->reshape(a, 3, 6));
        },
        "语义图模式的 reshape（不可证明的别名）");
}

// ── [7] 窗口展开与其伴随：宿主标量参考对拍 ────────────────────────────────
// 参考实现完全不调用引擎。累加序必须与引擎一致：col2im 按 kh 升序、kw 升序
// 串行累加，不合格的 tap 直接跳过（写成 += 0 会把 -0.0 变成 +0.0，并吞掉
// NaN 传播）。im2col 是纯拷贝，逐位无损。
void im2col_ref(std::span<const float> x, std::span<float> out, std::size_t C, std::size_t H,
                std::size_t W, std::size_t k, std::size_t stride, std::size_t pad, std::size_t OH,
                std::size_t OW, std::size_t B)
{
    for (std::size_t r = 0; r < C * k * k; ++r)
    {
        const std::size_t ci = r / (k * k), kh = (r / k) % k, kw = r % k;
        for (std::size_t oh = 0; oh < OH; ++oh)
        {
            const long ih = static_cast<long>(oh * stride + kh) - static_cast<long>(pad);
            for (std::size_t ow = 0; ow < OW; ++ow)
            {
                const long iw = static_cast<long>(ow * stride + kw) - static_cast<long>(pad);
                float* dst = out.data() + r * (B * OH * OW) + (oh * OW + ow) * B;
                if (ih < 0 || ih >= static_cast<long>(H) || iw < 0 || iw >= static_cast<long>(W))
                {
                    for (std::size_t b = 0; b < B; ++b)
                        dst[b] = 0.f;
                    continue;
                }
                const float* src = x.data() + (ci * H * W + static_cast<std::size_t>(ih) * W +
                                               static_cast<std::size_t>(iw)) *
                                                  B;
                for (std::size_t b = 0; b < B; ++b)
                    dst[b] = src[b];
            }
        }
    }
}

void col2im_ref(std::span<const float> col, std::span<float> out, std::size_t C, std::size_t H,
                std::size_t W, std::size_t k, std::size_t stride, std::size_t pad, std::size_t OH,
                std::size_t OW, std::size_t B)
{
    for (auto& v : out)
        v = 0.f;
    const std::size_t P = OH * OW;
    for (std::size_t row = 0; row < C * H * W; ++row)
    {
        const std::size_t ci = row / (H * W), rem = row % (H * W);
        const long ih = static_cast<long>(rem / W), iw = static_cast<long>(rem % W);
        float* dst = out.data() + row * B;
        for (std::size_t kh = 0; kh < k; ++kh)
        {
            const long t = ih + static_cast<long>(pad) - static_cast<long>(kh);
            if (t < 0 || t % static_cast<long>(stride) != 0) continue;
            const long oh = t / static_cast<long>(stride);
            if (oh >= static_cast<long>(OH)) continue;
            for (std::size_t kw = 0; kw < k; ++kw)
            {
                const long s = iw + static_cast<long>(pad) - static_cast<long>(kw);
                if (s < 0 || s % static_cast<long>(stride) != 0) continue;
                const long ow = s / static_cast<long>(stride);
                if (ow >= static_cast<long>(OW)) continue;
                const float* src =
                    col.data() + ((ci * k + kh) * k + kw) * (B * P) +
                    (static_cast<std::size_t>(oh) * OW + static_cast<std::size_t>(ow)) * B;
                for (std::size_t b = 0; b < B; ++b)
                    dst[b] += src[b];
            }
        }
    }
}

// 与宿主参考逐位比较（参考不做任何引擎调用）。
void require_bits_values(nn::ComputeEngine& engine, const nn::Tensor& got,
                         std::span<const float> want, const std::string& what)
{
    const auto m = download(engine, got);
    const auto s = m.span();
    const bool same =
        s.size() == want.size() &&
        std::equal(s.begin(), s.end(), want.begin(), [](float a, float b)
                   { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); });
    if (same)
    {
        std::printf("[ OK ] %s\n", what.c_str());
        return;
    }
    std::printf("[FAIL] %s：与宿主标量参考逐位不同（%zu vs %zu 元素）\n", what.c_str(), s.size(),
                want.size());
    ++g_fail;
}

void section_window(nn::ComputeEngine& engine)
{
    std::puts("── [7] im2col / col2im：宿主标量参考 + 卷积对拍");
    struct Geometry
    {
        std::size_t C, H, W, k, stride, pad;
        const char* tag;
    };
    // pad>0 的角点、stride 不可整除、重叠窗口（stride<k）三种几何。
    const Geometry geometries[] = {
        {2, 4, 4, 2, 1, 1, "C2 H4 W4 k2 s1 p1（padding 角点）"},
        {1, 5, 6, 2, 2, 0, "C1 H5 W6 k2 s2 p0（H 不可整除）"},
        {2, 4, 5, 3, 1, 0, "C2 H4 W5 k3 s1 p0（重叠窗口）"},
    };
    constexpr std::size_t B = 2;   // 批 > 1：batch-major 列序（i = b*seq + t）才可测
    for (const auto& g : geometries)
    {
        const std::size_t OH = (g.H + 2 * g.pad - g.k) / g.stride + 1;
        const std::size_t OW = (g.W + 2 * g.pad - g.k) / g.stride + 1;
        const std::size_t rows = g.C * g.H * g.W;
        const auto x = make_witness(engine, rows, B, 0.15f, 0.017f);

        const nn::Tensor xh[] = {x.host};
        const auto rec_col = EX_UNWRAP(record_kernel(
            xh, {}, 0, [&](nn::ComputeEngine& rec)
            { return rec.im2col(x.host, g.C, g.H, g.W, g.k, g.stride, g.pad, OH, OW); }));
        const nn::Tensor xl[] = {x.live};
        const auto cols = replay(engine, rec_col, xl);
        const auto direct =
            EX_UNWRAP(engine.im2col(x.live, g.C, g.H, g.W, g.k, g.stride, g.pad, OH, OW));
        require_bits(engine, cols.front(), direct, std::string("im2col 重放 ") + g.tag);

        const auto host_x = read_back(engine, x.live);
        std::vector<float> want_col(g.C * g.k * g.k * B * OH * OW);
        im2col_ref(host_x, want_col, g.C, g.H, g.W, g.k, g.stride, g.pad, OH, OW, B);
        require_bits_values(engine, direct, want_col, std::string("im2col 参考 ") + g.tag);

        // 伴随：<im2col(x), c> == <x, col2im(c)>，纯数学不变量（不需参考实现）。
        const auto c = make_witness(engine, g.C * g.k * g.k, B * OH * OW, -0.3f, 0.004f);
        const nn::Tensor ch[] = {c.host};
        const auto rec_back = EX_UNWRAP(record_kernel(
            ch, {}, 0, [&](nn::ComputeEngine& rec)
            { return rec.col2im(c.host, g.C, g.H, g.W, g.k, g.stride, g.pad, OH, OW); }));
        const nn::Tensor cl[] = {c.live};
        const auto back = replay(engine, rec_back, cl);
        const auto direct_back =
            EX_UNWRAP(engine.col2im(c.live, g.C, g.H, g.W, g.k, g.stride, g.pad, OH, OW));
        require_bits(engine, back.front(), direct_back, std::string("col2im 重放 ") + g.tag);

        const auto host_c = read_back(engine, c.live);
        std::vector<float> want_back(rows * B);
        col2im_ref(host_c, want_back, g.C, g.H, g.W, g.k, g.stride, g.pad, OH, OW, B);
        require_bits_values(engine, direct_back, want_back, std::string("col2im 参考 ") + g.tag);

        double lhs = 0.0, rhs = 0.0;
        for (std::size_t i = 0; i < want_col.size(); ++i)
            lhs += static_cast<double>(want_col[i]) * static_cast<double>(host_c[i]);
        for (std::size_t i = 0; i < want_back.size(); ++i)
            rhs += static_cast<double>(host_x[i]) * static_cast<double>(want_back[i]);
        const double scale = std::max(1.0, std::fabs(lhs));
        if (std::fabs(lhs - rhs) <= 1e-5 * scale) std::printf("[ OK ] 伴随恒等式 %s\n", g.tag);
        else
        {
            std::printf("[FAIL] 伴随恒等式 %s：%.9g vs %.9g\n", g.tag, lhs, rhs);
            ++g_fail;
        }

        // 卷积 = W · im2col(x)：以直接卷积的标量参考对拍（容差，见下）。
        const std::size_t couts = 3;
        const auto w = make_witness(engine, couts, g.C * g.k * g.k, 0.25f, -0.003f);
        const auto y = EX_UNWRAP(engine.matmul(w.live, direct));
        const auto host_w = read_back(engine, w.live);
        std::vector<float> want_y(couts * B * OH * OW, 0.f);
        for (std::size_t co = 0; co < couts; ++co)
            for (std::size_t pos = 0; pos < B * OH * OW; ++pos)
            {
                double acc = 0.0;
                for (std::size_t r = 0; r < g.C * g.k * g.k; ++r)
                    acc += static_cast<double>(host_w[co * g.C * g.k * g.k + r]) *
                           static_cast<double>(want_col[r * (B * OH * OW) + pos]);
                want_y[co * (B * OH * OW) + pos] = static_cast<float>(acc);
            }
        // 容差 1e-5 相对：卷积与参考的**归约序不同**（分块 GEMM vs 标量升序），
        // 逐位不可比；这是把 im2col 的索引语义接到真实消费者上的证明。
        const auto y_host = read_back(engine, y);
        double max_rel = 0.0;
        for (std::size_t i = 0; i < y_host.size(); ++i)
        {
            const double d = std::fabs(static_cast<double>(y_host[i]) - want_y[i]);
            max_rel = std::max(max_rel, d / (1.0 + std::fabs(want_y[i])));
        }
        if (max_rel <= 1e-5)
            std::printf("[ OK ] 卷积 = W·im2col 参考 %s（max_rel %.3g）\n", g.tag, max_rel);
        else
        {
            std::printf("[FAIL] 卷积 = W·im2col 参考 %s：max_rel %.3g\n", g.tag, max_rel);
            ++g_fail;
        }
    }
}

// ── [8] 批次 3 的录制期拒绝：窗口几何与引擎公式不符 ──────────────────────
void section_rejections3()
{
    std::puts("── [8] 批次 3 录制期拒绝");
    const auto x = make_tensor(*g_host, 2 * 4 * 4, 2);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {x};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            // H=4,k=2,pad=1,stride=1 的真实 OH 是 5，这里谎报 4。
            return bool(rec->im2col(x, 2, 4, 4, 2, 1, 1, 4, 5));
        },
        "im2col 输出尺寸与 (H,W,k,stride,pad) 不符");
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {x};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            // k=6 大于 H+2*pad=6 时为等号（合法），这里用 k=7 越过。
            return bool(rec->im2col(x, 2, 4, 4, 7, 1, 1, 1, 1));
        },
        "im2col 窗口大于填充后的输入");

    const auto col = make_tensor(*g_host, 2 * 2 * 2, 8);
    require_rejected(
        [&]
        {
            auto rec = std::make_shared<nn::ModelRecorder>();
            const nn::Tensor in[] = {col};
            if (!rec->begin_kernel(in, {}, 0)) return false;
            // (C*k*k, B*OH*OW) 要求 cols 能被 OH*OW 整除；这里 8 配 OH*OW=5。
            return bool(rec->col2im(col, 2, 4, 4, 2, 1, 1, 5, 1));
        },
        "col2im 输入不是 (C*k*k, B*OH*OW)");
}

// ── [7] 诊断：直接原语 vs 前端表达式（不作通过判据）──────────────────────
void report_expression_relation(nn::ComputeEngine& engine)
{
    const auto a = make_tensor(engine, 5, 3, 0.5f, 0.011f);
    const auto b = make_tensor(engine, 3, 7, -0.25f, 0.007f);
    const auto direct = EX_UNWRAP(engine.matmul(a, b));
    const auto via_dsl = EX_UNWRAP(nn::dsl::compute(engine, nn::dsl::matmul(a, b), 5, 7));
    const bool same = matrices_bit_identical(download(engine, direct), download(engine, via_dsl));
    std::printf("[INFO] %s：直接 matmul 与 dsl::matmul 段%s逐位相同\n", g_gpu ? "GPU" : "CPU",
                same ? "" : "**不**");
}
} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--gpu") g_gpu = true;
    g_host = nn::create_cpu_engine();
    auto engine = make_engine();
    section_matmul(*engine);
    section_batched(*engine);
    section_rejections();
    section_movement(*engine);
    section_reduction(*engine);
    section_rejections2();
    section_window(*engine);
    section_rejections3();
    report_expression_relation(*engine);
    if (g_fail != 0)
    {
        std::printf("[FAIL] primitive_record_test：%d 项失败\n", g_fail);
        return 1;
    }
    std::puts("[ OK ] primitive_record_test 全部通过");
    return 0;
}
