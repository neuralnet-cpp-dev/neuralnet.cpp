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

// ── [4] 诊断：直接原语 vs 前端表达式（不作通过判据）──────────────────────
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
    report_expression_relation(*engine);
    if (g_fail != 0)
    {
        std::printf("[FAIL] primitive_record_test：%d 项失败\n", g_fail);
        return 1;
    }
    std::puts("[ OK ] primitive_record_test 全部通过");
    return 0;
}
