// ── scatter_add_determinism_test — 散加的可复现性与长表（C02）──────────────
//
// 待证命题（42 号 §7 C02）：
//   [1] 同一输入重复执行 → 结果**逐位相同**（确定性）。并行化不得改变位序
//       （铁律 #8「并行化后结果必须与单线程逐字节一致」）。
//   [2] 结果 == **有序宿主参考**：旧梯度值先入、之后按 indices 的原始位置升序
//       逐一累加、f32 空间累加、最后一次舍入到存储精度。参考在测试里独立实现
//       （只有宿主 f32 加法），不经过任何引擎——否则"引擎对引擎"是自证。
//   [3] 长度边界 1/31/63/64/65/127/257/1024/4097/8193（含旧实现从 65 起改走
//       原子路的口径）与跨工作组大表；列宽含 1、奇数（3/5/7/9）与偶数。
//   [4] 索引模式：全相同（最坏争用）、交替碰撞、互不相同、首尾重复、混合
//       （含负值 / NaN / 越界 / 超出 float 整数精度的大值 / 分数）。
//   [5] 旧值次序与舍入点：两端都用**抵消敏感**的数据——只有"旧值在第一次
//       累加之前、其余按原始位置升序"才能得到参考值，任何重结合都会改变位型。
//   [6] f16：与宿主有序参考逐位一致（全程 f32 累加、末次一次舍入）；奇数宽度
//       下行尾与相邻行共用同一个打包字，散加不得改写相邻半字（哨兵值验证）。
//
// 判据：逐位（`matrices_bit_identical`）。理由：同一设备、同一语义、同一输入，
// 差异只可能来自写者顺序或舍入次数，任何差异都是缺陷而不是容差问题。
// 退出码：0 通过 / 1 失败 / 77 无 Vulkan 设备（GPU 变体 SKIP）。
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#define NN_TEST_COUNTER g_fail
#include "test_common.hpp"

import nn.core;
import nn.expr;
import nn.engine;

namespace
{

int g_fail = 0;
bool g_gpu = false;

// 重复次数：密集重复索引下，调度差异在 8 次里几乎必然出现一次。
constexpr int kRepeats = 8;

[[nodiscard]] std::shared_ptr<nn::ComputeEngine> make_live(bool gpu,
                                                           const char* device_name)
{
    if (!gpu) return nn::create_cpu_engine();
    auto eng = nn::create_gpu_engine(device_name);
    if (!eng)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", nn::last_error());
        std::exit(77);
    }
    return eng;
}

[[nodiscard]] nn::Tensor upload_vec(nn::ComputeEngine& e, std::size_t rows, std::size_t cols,
                                    const std::vector<float>& v,
                                    nn::Precision p = nn::Precision::F32)
{
    nn::Matrix m(rows, cols);
    EX_ASSERT_ALWAYS(v.size() == m.size(), "upload_vec: 元素个数与形状不符");
    auto sp = m.span();
    std::copy(v.begin(), v.end(), sp.begin());
    return upload(e, m, p);
}

// 存储精度的单向舍入（f16 走 nn::f16 的 RNE；f32 恒等）
[[nodiscard]] float round_to(nn::Precision p, float v)
{
    if (p == nn::Precision::F16) return static_cast<float>(nn::f16(v));
    return v;
}

// ── 有序宿主参考：旧值先入 + 按原始位置升序 + f32 累加 + 末次舍入 ───────────
// 索引语义与实现契约一致：只要 float 值满足 0 ≤ f < vocab 就参与（截断取行），
// NaN / 负值 / 越界一律跳过；这条规则两端必须相同，见 [5]。
[[nodiscard]] std::vector<float> ordered_ref(std::size_t vocab, std::size_t cols,
                                             const std::vector<float>& dst0,
                                             const std::vector<float>& idx,
                                             const std::vector<float>& grad, nn::Precision p)
{
    std::vector<float> acc = dst0;   // 旧值先入
    const float vocab_f = static_cast<float>(vocab);
    for (std::size_t i = 0; i < idx.size(); ++i)
    {
        const float f = idx[i];
        if (!(f >= 0.0f && f < vocab_f)) continue;   // NaN / 负 / 越界
        const auto t = static_cast<std::size_t>(f);
        if (t >= vocab) continue;
        for (std::size_t c = 0; c < cols; ++c)
            acc[t * cols + c] = acc[t * cols + c] + grad[i * cols + c];
    }
    if (p != nn::Precision::F16) return acc;
    for (auto& v : acc) v = round_to(p, v);
    return acc;
}

// ── 数据生成 ──────────────────────────────────────────────────────────────
enum class Pattern
{
    AllSame,         // 全部指向第 0 行：最坏争用（单目标 + 最长累加链）
    Alternate,       // 偶数条 → 0 行，奇数条 → 1 行：交替碰撞
    Distinct,        // i % vocab：分散无碰撞（num ≤ vocab 时）
    FirstLastSame,   // 首尾同目标，中间互不相同
    Mixed            // 碰撞 + 负值 + NaN + 越界 + 大值 + 分数
};

[[nodiscard]] std::vector<float> make_indices(Pattern p, std::size_t num, std::size_t vocab)
{
    std::vector<float> v(num, 0.0f);
    switch (p)
    {
    case Pattern::AllSame:
        break;
    case Pattern::Alternate:
        for (std::size_t i = 0; i < num; ++i) v[i] = (i % 2 == 0 || vocab < 2) ? 0.0f : 1.0f;
        break;
    case Pattern::Distinct:
        for (std::size_t i = 0; i < num; ++i) v[i] = static_cast<float>(i % vocab);
        break;
    case Pattern::FirstLastSame:
        for (std::size_t i = 0; i < num; ++i)
            v[i] = static_cast<float>(1 + (i % (vocab > 1 ? vocab - 1 : 1)));
        if (num > 0) v[0] = 0.0f;
        if (num > 1) v[num - 1] = 0.0f;
        break;
    case Pattern::Mixed:
        for (std::size_t i = 0; i < num; ++i)
        {
            if (i % 17 == 3) v[i] = -1.0f;                                        // 负索引
            else if (i % 23 == 5) v[i] = static_cast<float>(vocab);               // 恰好越界
            else if (i % 29 == 7) v[i] = std::numeric_limits<float>::quiet_NaN();  // NaN
            else if (i % 31 == 11) v[i] = 1.0e30f;                                 // 远超整数精度
            else if (i % 13 == 2) v[i] = static_cast<float>(i % vocab) + 0.5f;     // 分数（截断）
            else v[i] = static_cast<float>((i * 7) % vocab);
        }
        break;
    }
    return v;
}

// 非零初值梯度：量级散布，使重结合/多次舍入都会改变位型。
[[nodiscard]] std::vector<float> make_grads(std::size_t num, std::size_t cols)
{
    std::vector<float> g(num * cols, 0.0f);
    for (std::size_t i = 0; i < g.size(); ++i)
    {
        const float sign = (i % 3 == 0) ? -1.0f : 1.0f;
        g[i] = sign * (0.5f + static_cast<float>(i % 97) * 0.03125f);
    }
    return g;
}

// 旧梯度（dst 初值）：非零、且已落在存储精度上（f16 情形必须如此，否则
// "末次一次舍入"的参考会被初值的额外舍入污染）。
[[nodiscard]] std::vector<float> make_dst0(std::size_t vocab, std::size_t cols, nn::Precision p)
{
    std::vector<float> d(vocab * cols, 0.0f);
    for (std::size_t i = 0; i < d.size(); ++i)
        d[i] = round_to(p, 1.0f + static_cast<float>(i % 61) * 0.25f);
    return d;
}

// ── 逐位比较 + 首个分歧定位 ───────────────────────────────────────────────
// 失败时打印元素下标与两侧位型/数值——"首个分歧"是 C02 要求的复现证据。
void require_bits(const nn::Matrix& got, const nn::Matrix& want, const std::string& what)
{
    if (matrices_bit_identical(got, want))
    {
        std::printf("[ OK ] %s\n", what.c_str());
        return;
    }
    const auto sg = got.span();
    const auto sw = want.span();
    const std::size_t n = std::min(sg.size(), sw.size());
    for (std::size_t i = 0; i < n; ++i)
    {
        if (std::bit_cast<std::uint32_t>(sg[i]) == std::bit_cast<std::uint32_t>(sw[i])) continue;
        std::printf("[FAIL] %s：首个分歧 [%zu] got %.9g (0x%08x) want %.9g (0x%08x)\n",
                    what.c_str(), i, static_cast<double>(sg[i]),
                    std::bit_cast<std::uint32_t>(sg[i]), static_cast<double>(sw[i]),
                    std::bit_cast<std::uint32_t>(sw[i]));
        ++g_fail;
        return;
    }
    std::printf("[FAIL] %s：形状不同 got %zux%zu want %zux%zu\n", what.c_str(), got.rows(),
                got.cols(), want.rows(), want.cols());
    ++g_fail;
}

// ── 单个用例：重复 kRepeats 次（每次从同一初值重建），逐位比对 ─────────────
struct Case
{
    const char* name;
    std::size_t num;
    std::size_t cols;
    std::size_t vocab;
    Pattern pattern;
};

void run_case(nn::ComputeEngine& eng, const Case& c, nn::Precision prec, const char* tag)
{
    const auto idx = make_indices(c.pattern, c.num, c.vocab);
    const auto grad = make_grads(c.num, c.cols);
    const auto dst0 = make_dst0(c.vocab, c.cols, prec);
    const auto want = ordered_ref(c.vocab, c.cols, dst0, idx, grad, prec);

    auto idx_t = upload_vec(eng, c.num, 1, idx);
    auto grad_t = upload_vec(eng, c.num, c.cols, grad, prec);

    std::vector<nn::Matrix> got;
    got.reserve(kRepeats);
    for (int r = 0; r < kRepeats; ++r)
    {
        auto dst = upload_vec(eng, c.vocab, c.cols, dst0, prec);
        auto res = eng.scatter_add_rows(dst, idx_t, grad_t);
        EX_ASSERT_ALWAYS(res, "scatter_add_rows failed");
        got.push_back(download(eng, dst));
    }

    // [2] 与有序宿主参考逐位一致
    const nn::Matrix want_m = [&]
    {
        nn::Matrix m(c.vocab, c.cols);
        std::copy(want.begin(), want.end(), m.span().begin());
        return m;
    }();
    require_bits(got.front(), want_m,
                 std::string(tag) + " " + c.name + "：有序参考");

    // [1] 重复执行的完整字节相同
    nn::Matrix rerun_want = got.front();
    for (int r = 1; r < kRepeats; ++r)
    {
        require_bits(got[static_cast<std::size_t>(r)], rerun_want,
                     std::string(tag) + " " + c.name + "：第 " + std::to_string(r + 1) +
                         " 次重放");
    }
}

// ── [1]② [4] 长度边界 × 索引模式 × 列宽 ───────────────────────────────────
void section_bounds(nn::ComputeEngine& eng, nn::Precision prec, const char* tag)
{
    std::printf("── [%s] 长度边界 / 索引模式 / 列宽（%s）\n", tag,
                prec == nn::Precision::F16 ? "f16" : "f32");
    const Case cases[] = {
        {"num=1", 1, 3, 4, Pattern::AllSame},
        {"num=5 分散", 5, 4, 8, Pattern::Distinct},
        {"num=31", 31, 7, 8, Pattern::Alternate},
        {"num=63", 63, 5, 6, Pattern::AllSame},
        {"num=64 旧阈值", 64, 4, 5, Pattern::Alternate},
        {"num=65 旧阈值+1", 65, 4, 5, Pattern::AllSame},
        {"num=127 首尾重复", 127, 3, 4, Pattern::FirstLastSame},
        {"num=257 混合非法值", 257, 9, 10, Pattern::Mixed},
        {"num=1024 互不相同", 1024, 5, 1024, Pattern::Distinct},
        {"num=4097 跨工作组", 4097, 8, 64, Pattern::Alternate},
        {"num=8193 跨工作组大表", 8193, 3, 4096, Pattern::Mixed},
        {"num=8192 单目标最坏链", 8192, 6, 4, Pattern::AllSame},
        {"num=8192 单列", 8192, 1, 2, Pattern::Alternate},
    };
    for (const auto& c : cases) run_case(eng, c, prec, tag);
}

// ── [5] 旧值次序与舍入点：抵消敏感数据 ────────────────────────────────────
// 两条不变量各用一个手算用例钉住：
//   (a) 旧值必须**先入**：dst=1e7, grads={1,1,-1e7} → 顺序累加 = 0；若旧值后加
//       则得 2（两个 1 在 1e7 下被吞掉的位置不同）。
//   (b) 逐条按原始位置累加：dst=0, grads={1e7,1,1,-1e7,1} → 顺序 = 1；任何
//       重结合（成对求和、逆序、分段）都会得到 2 或 3。
void section_rounding_order(nn::ComputeEngine& eng, nn::Precision prec, const char* tag)
{
    std::printf("── [%s] 旧值次序与舍入点\n", tag);
    {
        // 判别力来自"次序真的改变位型"：1e8 的 ulp = 8，4 是它的半个 ulp。
        // 旧值先入：(1e8+4) 回到 1e8（半 ulp 舍到偶数），三次都是 → 1e8。
        // 旧值后置：先攒 12 再一次性加 → 1e8+16。两者差一个 ulp，可逐位区分。
        const float base = round_to(prec, 1.0e8f);
        const std::vector<float> grad{4.0f, 4.0f, 4.0f};
        const auto want = ordered_ref(1, 1, {base}, {0.0f, 0.0f, 0.0f}, grad, prec);
        CHECK(want[0] == base, "参考自检：旧值先入 → 1e8+4+4+4 = 1e8（半 ulp 舍到偶数）");
        auto idx_t = upload_vec(eng, 3, 1, {0.0f, 0.0f, 0.0f});
        auto grad_t = upload_vec(eng, 3, 1, grad, prec);
        auto dst = upload_vec(eng, 1, 1, {base}, prec);
        auto r = eng.scatter_add_rows(dst, idx_t, grad_t);
        EX_ASSERT_ALWAYS(r, "scatter_add_rows failed");
        require_bits(download(eng, dst), [&] { nn::Matrix m(1, 1); m.span()[0] = want[0]; return m; }(),
                     std::string(tag) + " 旧值先入（1e8+4+4+4）");
    }
    {
        const float base = round_to(prec, 1.0e8f);
        const std::vector<float> grad{base, 4.0f, 4.0f, -base, 4.0f};
        const auto want = ordered_ref(1, 1, {0.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, grad, prec);
        CHECK(want[0] == 4.0f, "参考自检：升序逐条累加 → 4（成对求和/逆序会给出别的值）");
        auto idx_t = upload_vec(eng, 5, 1, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        auto grad_t = upload_vec(eng, 5, 1, grad, prec);
        auto dst = upload_vec(eng, 1, 1, {0.0f}, prec);
        auto r = eng.scatter_add_rows(dst, idx_t, grad_t);
        EX_ASSERT_ALWAYS(r, "scatter_add_rows failed");
        require_bits(download(eng, dst), [&] { nn::Matrix m(1, 1); m.span()[0] = want[0]; return m; }(),
                     std::string(tag) + " 升序累加（1e8+4+4-1e8+4）");
    }
}

// ── [5]② 非法索引一律跳过（两端同一规则）──────────────────────────────────
void section_illegal(nn::ComputeEngine& eng, const char* tag)
{
    std::printf("── [%s] 非法索引\n", tag);
    const std::vector<float> idx{-1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f,
                                 std::numeric_limits<float>::infinity(), 0.5f, 2.9999f};
    const auto grad = make_grads(idx.size(), 2);
    const auto dst0 = make_dst0(3, 2, nn::Precision::F32);
    const auto want = ordered_ref(3, 2, dst0, idx, grad, nn::Precision::F32);
    auto idx_t = upload_vec(eng, idx.size(), 1, idx);
    auto grad_t = upload_vec(eng, idx.size(), 2, grad);
    auto dst = upload_vec(eng, 3, 2, dst0);
    auto r = eng.scatter_add_rows(dst, idx_t, grad_t);
    EX_ASSERT_ALWAYS(r, "scatter_add_rows failed");
    require_bits(download(eng, dst), [&] {
        nn::Matrix m(3, 2);
        std::copy(want.begin(), want.end(), m.span().begin());
        return m;
    }(), std::string(tag) + " 负值/NaN/inf 跳过、分数截断");
}

// ── [6] f16 半字所有权：奇数宽度下行尾与相邻行共用同一个打包字 ───────────────
// vocab=2, cols=3 → 线性 half 序 {r0c0,r0c1, r0c2,r1c0, r1c1,r1c2}；字 1 = 
// {r0c2, r1c0} 跨两行。只散加 r0c2 时，r1c0 的哨兵位型必须原样保留——整字
// 回写的实现会把它覆盖成本行的新值。
void section_packed_half_ownership(nn::ComputeEngine& cpu, nn::ComputeEngine& live,
                                   const char* tag)
{
    std::printf("── [%s] f16 半字所有权（跨行共享打包字）\n", tag);
    // 哨兵：r1c0 = 1000（f16 精确可表示），r0c2 累加后必须变化
    const std::vector<float> dst0{1.0f, 2.0f, 3.0f, 1000.0f, 5.0f, 6.0f};
    const std::vector<float> idx{0.0f};
    const std::vector<float> grad{0.5f, 0.25f, 0.125f};   // num=1 × cols=3
    const auto want = ordered_ref(2, 3, dst0, idx, grad, nn::Precision::F16);
    CHECK(want[3] == 1000.0f, "参考自检：r1c0 哨兵未被动过");
    CHECK(want[2] != 3.0f, "参考自检：r0c2 确实被散加改写");
    const auto run = [&](nn::ComputeEngine& eng) {
        auto idx_t = upload_vec(eng, 1, 1, idx);
        auto grad_t = upload_vec(eng, 1, 3, grad, nn::Precision::F16);
        auto dst = upload_vec(eng, 2, 3, dst0, nn::Precision::F16);
        auto r = eng.scatter_add_rows(dst, idx_t, grad_t);
        EX_ASSERT_ALWAYS(r, "scatter_add_rows failed");
        return download(eng, dst);
    };
    const nn::Matrix cpu_out = run(cpu);
    nn::Matrix want_m(2, 3);
    std::copy(want.begin(), want.end(), want_m.span().begin());
    require_bits(cpu_out, want_m, std::string(tag) + " CPU f16 跨行字");
    const nn::Matrix live_out = run(live);
    require_bits(live_out, want_m, std::string(tag) + " 活动引擎 f16 跨行字");
}

// ── [7] 其它可并行重写的算子：同输入重复 → 完整字节相同 ─────────────────────
// 卡第 4 条的复查面，**只记录测过的组合**。这些路径的"与单线程逐位相同"另见：
// col2im/im2col 由 C01 的宿主标量参考覆盖（每个输出元素唯一写者、tap 按
// (kh,kw) 升序）；matmul 的 K 切分二次归约口径是**固定于设备**（切片数绑定设备
// 并行面，见 compute_vk_backend_ops.inc 的选择段），这里只锁 run-to-run 稳定。
void section_repeatability(nn::ComputeEngine& eng, const char* tag)
{
    constexpr int kRep = 4;
    const auto repeat = [&](const char* what, auto&& run)
    {
        std::vector<nn::Matrix> outs;
        outs.reserve(kRep);
        for (int r = 0; r < kRep; ++r) outs.push_back(download(eng, run()));
        for (int r = 1; r < kRep; ++r)
            require_bits(outs[static_cast<std::size_t>(r)], outs.front(),
                         std::string(tag) + " " + what + "：第 " + std::to_string(r + 1) + " 次");
    };

    // 重叠窗口：stride=1 < k=3 ⇒ 同一输入像素被 9 个窗口累加（col2im）
    {
        const std::size_t C = 1, H = 4, W = 4, k = 3, stride = 1, pad = 1;
        const std::size_t OH = (H + 2 * pad - k) / stride + 1;
        const std::size_t OW = (W + 2 * pad - k) / stride + 1;
        const auto col = make_tensor(eng, C * k * k, OH * OW, 0.5f, 0.0125f);
        repeat("col2im 重叠窗口",
               [&] { return EX_UNWRAP(eng.col2im(col, C, H, W, k, stride, pad, OH, OW)); });
    }
    // K 切分二次归约：内积维足够大，触发多切片 + 二次合并
    {
        const auto a = make_tensor(eng, 64, 4096, 0.25f, 0.0001f);
        const auto b = make_tensor(eng, 4096, 64, -0.5f, 0.0002f);
        repeat("matmul 大 K（二次归约）", [&] { return EX_UNWRAP(eng.matmul(a, b)); });
    }
    // 列归约（沿行并行累加）
    {
        const auto a = make_tensor(eng, 1024, 64, 0.125f, 0.0075f);
        repeat("col_reduce_sum", [&] { return EX_UNWRAP(eng.col_reduce_sum(a)); });
    }
    // 分组归约（按固定长度 R 分组）
    {
        const auto a = make_tensor(eng, 1024, 32, -0.75f, 0.011f);
        repeat("grouped_reduce_sum", [&] { return EX_UNWRAP(eng.grouped_reduce_sum(a, 4, 256)); });
    }
}

// ── 耗时披露（只打印，不作判据）：把"每次调用的固定开销"和"随规模增长的部分"
// 分开——num=1 的一档近似为固定开销（屏障 + 描述符 + 提交等待）。
void report_timing(nn::ComputeEngine& eng, const char* tag)
{
    struct Shape
    {
        std::size_t num;
        std::size_t cols;
        std::size_t vocab;
    };
    const Shape shapes[] = {{1, 128, 8192},   {1024, 128, 8192},  {8192, 128, 8192},
                            {8192, 768, 8192}, {16384, 768, 32000}};
    std::printf("── [%s] 耗时披露（每次调用中位数，10 次）\n", tag);
    for (const auto& sh : shapes)
    {
        const auto idx = make_indices(Pattern::Mixed, sh.num, sh.vocab);
        const auto grad = make_grads(sh.num, sh.cols);
        auto idx_t = upload_vec(eng, sh.num, 1, idx);
        auto grad_t = upload_vec(eng, sh.num, sh.cols, grad);
        auto dst = upload_vec(eng, sh.vocab, sh.cols, make_dst0(sh.vocab, sh.cols, nn::Precision::F32));
        std::vector<double> us;
        us.reserve(10);
        for (int r = 0; r < 11; ++r)
        {
            const auto t0 = std::chrono::steady_clock::now();
            auto res = eng.scatter_add_rows(dst, idx_t, grad_t);
            EX_ASSERT_ALWAYS(res, "scatter_add_rows failed");
            const auto t1 = std::chrono::steady_clock::now();
            if (r > 0) us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        std::printf("    num=%-5zu cols=%-4zu vocab=%-5zu → %8.1f µs\n", sh.num, sh.cols,
                    sh.vocab, us[us.size() / 2]);
    }
}

}   // namespace

int main(int argc, char** argv)
{
    bool timing_only = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view a = argv[i];
        if (a == "--gpu") g_gpu = true;
        if (a == "--timing-only") timing_only = true;   // 基线测量用：跳过用例矩阵
    }

    auto cpu = nn::create_cpu_engine();
    auto live = make_live(g_gpu, "");
    const char* tag = g_gpu ? "GPU" : "CPU";
    if (timing_only)
    {
        report_timing(*live, tag);
        return 0;
    }

    section_bounds(*cpu, nn::Precision::F32, "CPU/f32");
    section_bounds(*cpu, nn::Precision::F16, "CPU/f16");
    section_rounding_order(*cpu, nn::Precision::F32, "CPU/f32");
    section_illegal(*cpu, "CPU");
    section_repeatability(*cpu, "CPU");
    if (g_gpu)
    {
        section_bounds(*live, nn::Precision::F32, tag);
        section_bounds(*live, nn::Precision::F16, tag);
        section_rounding_order(*live, nn::Precision::F32, tag);
        section_illegal(*live, tag);
        section_repeatability(*live, tag);
    }
    section_packed_half_ownership(*cpu, *live, tag);
    report_timing(*live, tag);

    std::printf("%s：%d 处失败\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
