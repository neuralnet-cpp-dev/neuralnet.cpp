// ── test_common.hpp — 测试公共工具（唯一副本）─────────────────────────────
//
// 背景：本仓测试用「#define main test_xxx + #include 子测试.cpp」的聚合编译
// 模式（见 expr_cpu_test.cpp / precision_test.cpp / layer_gradcheck_test.cpp）。
// CHECK / CHECK_EX / make_tensor / check_close / approx / dot / close_to /
// matrix_tensor / values_of / near_values / read_back /
// matrices_exactly_equal / matrices_bit_identical / matrices_close 收敛于本头
// （唯一副本），子测试通过 `#define` 重命名计数器接入聚合器；聚合器只需
// 重命名 main、失败计数器与各测试独有的函数名（避免 ODR 冲突）。
//
// 约定：
//   1. 失败计数器由各子测试自带（`int g_fail = 0;` 或 `int g_failures = 0;`），
//      聚合器用 `#define g_fail g_fail_xxx` 重命名——计数器是"文件私有"的，
//      这样每个子测试的 main 返回值只统计自己的失败（聚合器 += 各自返回值）。
//   2. CHECK 经 NN_TEST_COUNTER 间接引用计数器（默认 g_fail）；计数器叫
//      g_failures 的文件在 include 前加一行 `#define NN_TEST_COUNTER g_failures`。
//      （宏体在**使用点**展开，聚合器对 g_fail/g_failures 的重命名照样生效。）
//   3. 本头的函数均为 inline 单份定义；子测试**不得**再定义同名函数。
//
// 刻意不收编：
//   · max_abs_diff —— 各文件副本语义有分叉（conv2d 版多形状守卫返回 1e9，
//     其余无守卫），统一前需逐点确认语义，另案处理；
//   · check_grad_tensor / eval_loss —— 按被测层类型特化，本就不可共享。
// ─────────────────────────────────────────────────────────────────────────

#pragma once

#include <exstl/error_macros.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>   // std::system（子进程夹具）
#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>   // WIFEXITED/WEXITSTATUS（normalize_system_rc）
#endif
// ── 模块导入：**只取本头真正用到的域**（隔离性，2026-12 构建性能整改）──────
// 本头被 86 个测试 TU 包含，它的 import 会成为每条测试编译边的 PCM 依赖。原先这里
// 通用地 import 全部 13 个域 → nn.model / nn.cli / nn.train 的头闭包（含全部
// compute_layer*.hpp）挂在每条边上，改任何一个层头都要重编**全部**测试、重链**全部**
// exe。现在只留本头实际使用的类型来源：
//   nn::Scalar / nn::Precision → nn.core
//   nn::Matrix / nn::MatrixT / nn::ComputeEngine / nn::Tensor → nn.expr
// ⚠ 两条纪律：
//   1. 在此新增对 nn::Layer / nn::Model / nn::TextTrainer 等的使用时，必须把对应域
//      加进来（否则编译期即报未声明标识符）；
//   2. **不要**在本头之后再文本 include 别的库头——import 之后的文本 include 会让
//      MSVC STL 实体重复定义（见 attn_test.cpp 的 prelude 注释）；需要 model 侧
//      fixture 就用模板（见下方 snapshot_params）而不是新增头。
// ⚠ 各测试 TU **必须自带 import 块**：不要再依赖本头兜底（曾有一批 TU 把 import
//   关在 `#ifndef _WIN32` 里、Windows 上完全靠本头，2026-12 已一并修正）。
import nn.core;
import nn.expr;


// ── 失败断言宏 ─────────────────────────────────────────────────────────────
#ifndef NN_TEST_COUNTER
#define NN_TEST_COUNTER g_fail
#endif

#define CHECK(cond, msg)                                                  \
    do                                                                    \
    {                                                                     \
        if (!(cond))                                                      \
        {                                                                 \
            std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            ++NN_TEST_COUNTER;                                            \
        }                                                                 \
    } while (0)

// CHECK 的"回显条件原文"变体：断言失败时连同失败条件的源码文本一起打印，
// 便于在多分支场景里定位（纯诊断差异，失败计数口径与 CHECK 一致）。
#define CHECK_EX(cond, msg)                                                \
    do                                                                     \
    {                                                                      \
        if (!(cond))                                                       \
        {                                                                  \
            std::printf("[FAIL] %s:%d: %s  (%s)\n", __FILE__, __LINE__, (msg), #cond); \
            ++NN_TEST_COUNTER;                                             \
        }                                                                  \
    } while (0)

// ── M1 访问收口（docs/internal/17 §4.1）：库外一律经引擎上传/下载 ───────
// Tensor 存储与静态直构工厂收归引擎私有后，测试的填数/对拍路径为：
//   填数：宿主 Matrix 上写好 → upload(eng, m) 生成引擎张量
//   对拍：download(eng, t) 取回宿主 Matrix（P=F32：f16 精确升位，不丢值）
// EX_ASSERT_ALWAYS 兜底（与 close_to 同款）：引擎 I/O 失败属测试环境错误，非数值
// 失败；**Release 测试构建（NDEBUG）下也必须终止**，否则随后的解引用 = UB（RV-01）。
inline nn::Tensor upload(nn::ComputeEngine& e, const nn::Matrix& m,
                         nn::Precision p = nn::Precision::F32)
{
    auto r = e.from_matrix(m, p);
    EX_ASSERT_ALWAYS(r, "upload: engine.from_matrix failed");
    return std::move(*r);
}

// f16 宿主矩阵上传（f16→f32 逐元素升位后按 F16 落盘：往返精确无损）
inline nn::Tensor upload(nn::ComputeEngine& e, const nn::MatrixT<nn::Precision::F16>& m)
{
    nn::Matrix m32(m.rows(), m.cols());
    const auto s = m.span();
    auto d = m32.span();
    for (std::size_t i = 0; i < s.size(); ++i)
        d[i] = static_cast<float>(s[i]);
    return upload(e, m32, nn::Precision::F16);
}

inline nn::Matrix download(nn::ComputeEngine& e, const nn::Tensor& t)
{
    auto r = e.to_matrix(t);   // P=F32 默认：f16 存储精确升位
    EX_ASSERT_ALWAYS(r, "download: engine.to_matrix failed");
    return std::move(*r);
}

// ── 构造确定性测试张量（base + i*step 填充；经引擎上传，出生即绑定）────────
inline nn::Tensor make_tensor(nn::ComputeEngine& e, std::size_t rows, std::size_t cols,
                              float base = 0.0f, float step = 0.01f)
{
    nn::Matrix m(rows, cols);
    auto sp = m.span();
    for (std::size_t i = 0; i < sp.size(); ++i)
        sp[i] = base + static_cast<float>(i) * step;
    return upload(e, m);
}

// ── 逐元素比对 Tensor（容差 1e-4 相对；失败计数进 fails = 调用方的 g_fail）──
inline void check_close(nn::ComputeEngine& e, const nn::Tensor& got, const nn::Tensor& ref,
                        const char* msg, int& fails)
{
    if (got.rows() != ref.rows() || got.cols() != ref.cols())
    {
        std::printf("[FAIL] %s: shape mismatch got %zux%zu ref %zux%zu\n", msg, got.rows(),
                    got.cols(), ref.rows(), ref.cols());
        ++fails;
        return;
    }
    const auto gm = download(e, got);
    const auto rm = download(e, ref);
    const auto g = gm.span();
    const auto r = rm.span();
    bool ok = true;
    for (std::size_t i = 0; i < g.size(); ++i)
    {
        const float d = std::fabs(g[i] - r[i]);
        const float scale = std::max(1.0f, std::fabs(r[i]));
        if (d > 1e-4f * scale)
        {
            std::printf("[FAIL] %s: [%zu] got %.6f ref %.6f\n", msg, i, g[i], r[i]);
            ok = false;
            break;
        }
    }
    if (ok) std::printf("[ OK ] %s\n", msg);
    else ++fails;
}

// ── 数值 vs 解析梯度的相对容差判据（gradcheck 通用）───────────────────────
inline bool approx(nn::Scalar num, nn::Scalar ana, nn::Scalar tol)
{ return std::fabs(num - ana) <= tol * (nn::Scalar{1} + std::fabs(num) + std::fabs(ana)); }

// ── 矩阵点积（gradcheck 计算参考损失用）───────────────────────────────────
inline nn::Scalar dot(const nn::Matrix& a, const nn::Matrix& b)
{
    nn::Scalar s{0};
    const auto sa = a.span();
    const auto sb = b.span();
    for (std::size_t i = 0; i < a.size(); ++i)
        s += sa[i] * sb[i];
    return s;
}

// ── 比对两矩阵（abs-or-rel 容差；打印 max_abs/max_rel 与判定）──────────────
inline bool close_to(const nn::Matrix& a, const nn::Matrix& b, nn::Scalar tol,
                     const std::string& name, std::size_t idx)
{
    EX_ASSERT_ALWAYS(a.rows() == b.rows() && a.cols() == b.cols(), "close_to: shape mismatch");
    nn::Scalar max_abs = 0;
    nn::Scalar max_rel = 0;
    const auto& sa = a.span();
    const auto& sb = b.span();
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const nn::Scalar diff = std::fabs(sa[i] - sb[i]);
        if (diff > max_abs) max_abs = diff;
        const nn::Scalar denom = std::fabs(sb[i]) > 1e-30f ? std::fabs(sb[i]) : 1.0f;
        const nn::Scalar rel = diff / denom;
        if (rel > max_rel) max_rel = rel;
    }
    const bool pass = (max_abs <= tol) || (max_rel <= tol);
    std::cout << "    [" << idx << "] " << name << "  max_abs=" << max_abs
              << "  max_rel=" << max_rel << (pass ? "  OK" : "  FAIL") << "\n";
    return pass;
}

// ── 由字面量建张量（行主序展平；数值个数与形状不符 = 夹具错误，非数值失败）──
inline nn::Tensor matrix_tensor(nn::ComputeEngine& e, std::size_t rows, std::size_t cols,
                                std::initializer_list<float> values)
{
    nn::Matrix m(rows, cols);
    EX_ASSERT_ALWAYS(values.size() == m.size(), "matrix_tensor: 数值个数与形状不符");
    auto sp = m.span();
    std::size_t i = 0;
    for (float v : values)
        sp[i++] = v;
    return upload(e, m);
}

// ── 取张量为 host 侧展平数组（零拷贝读序 = 行主序）─────────────────────────
inline std::vector<float> values_of(nn::ComputeEngine& e, const nn::Tensor& t)
{
    const auto m = download(e, t);
    std::vector<float> out;
    out.reserve(m.size());
    for (float v : m.span())
        out.push_back(v);
    return out;
}

// ── 逐元素近等（相对容差 tol*(1+|want|)）───────────────────────────────────
// tol 无默认值：各测试的数值来源不同（闭式手算 / float 有限差分 / 混合精度），
// 容差必须写在调用点，否则默认值会悄悄收紧或放宽别处的判别力。
inline bool near_values(const std::vector<float>& got, const std::vector<float>& want, float tol)
{
    if (got.size() != want.size()) return false;
    for (std::size_t i = 0; i < got.size(); ++i)
        if (std::fabs(got[i] - want[i]) > tol * (1.0f + std::fabs(want[i]))) return false;
    return true;
}

// ── 取张量为 host 侧展平数组（Scalar 版，供参数快照/自比用）────────────────
inline std::vector<nn::Scalar> read_back(nn::ComputeEngine& e, const nn::Tensor& t)
{
    const auto m = download(e, t);
    return std::vector<nn::Scalar>(m.span().begin(), m.span().end());
}

// ── 矩阵比较三件（语义必须靠名字区分：值相等 / 位型相等 / 容差近等）─────────
// ① 逐元素**值**相等（用 float ==；NaN 与自身比判不等）
inline bool matrices_exactly_equal(const nn::Matrix& a, const nn::Matrix& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    const auto sa = a.span();
    const auto sb = b.span();
    for (std::size_t i = 0; i < sa.size(); ++i)
        if (sa[i] != sb[i]) return false;
    return true;
}

// ② 逐元素**位型**相等：打包容器（f32 张量承载原始字）里可能是 NaN 位型，
//    用 == 会误报不等，必须按 uint32 位型比。
inline bool matrices_bit_identical(const nn::Matrix& a, const nn::Matrix& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    const auto sa = a.span();
    const auto sb = b.span();
    for (std::size_t i = 0; i < sa.size(); ++i)
        if (std::bit_cast<std::uint32_t>(sa[i]) != std::bit_cast<std::uint32_t>(sb[i])) return false;
    return true;
}

// ① 的逐矩阵序列版本（参数/梯度列表整体值相等；形状不齐 = 不等）
inline bool matrices_exactly_equal(const std::vector<nn::Matrix>& a,
                                   const std::vector<nn::Matrix>& b)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!matrices_exactly_equal(a[i], b[i])) return false;
    return true;
}

// ③ 容差近等（对称相对容差 tol*(1+|a|+|b|)；NaN 一律判不等）
inline bool matrices_close(const nn::Matrix& a, const nn::Matrix& b, nn::Scalar tol)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    const auto sa = a.span();
    const auto sb = b.span();
    for (std::size_t i = 0; i < sa.size(); ++i)
    {
        const nn::Scalar d = std::fabs(sa[i] - sb[i]);
        if (!(d <= tol * (1.0f + std::fabs(sa[i]) + std::fabs(sb[i])))) return false;
    }
    return true;
}

// ③ 的逐矩阵序列版本（参数/梯度列表整体近等）
inline bool matrices_close(const std::vector<nn::Matrix>& a, const std::vector<nn::Matrix>& b,
                           nn::Scalar tol)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!matrices_close(a[i], b[i], tol)) return false;
    return true;
}

// ── 参数快照 / L1 位移（训练冒烟"参数确实移动"类断言共用）──────────────────
// snapshot_params **写成模板**、不具名 nn::Model：本头只 import core/expr，nn.model
// 的层头闭包不能挂到每条测试编译边上（隔离性）。实参类型由调用方 TU 提供——用到它的
// 测试本来就自己 import nn.model。
// 快照 = parameters() 顺序展平为宿主 f32 数组；I/O 失败属测试环境错误 → 终止
//（EX_ASSERT_ALWAYS：Release 下同样终止，避免随后解引用 UB）。
template <class ModelT>
inline std::vector<nn::Scalar> snapshot_params(nn::ComputeEngine& eng, ModelT& model)
{
    std::vector<nn::Scalar> out;
    for (auto& t : model.parameters())
    {
        auto m = eng.to_matrix(t.get(), nn::Precision::F32);
        EX_ASSERT_ALWAYS(m, "snapshot_params: to_matrix failed");
        for (auto v : m->span())
            out.push_back(v);
    }
    return out;
}

// L1 位移 Σ|Δ|；尺寸不齐返回 -1（调用方按"不移动/不一致"处理时先查 size）。
inline double l1_move(const std::vector<nn::Scalar>& a, const std::vector<nn::Scalar>& b)
{
    if (a.size() != b.size()) return -1.0;
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        s += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    return s;
}

// ── 子进程夹具（assert_test / assert_always_test 共用）────────────────────
// std::system 无法启动时的哨兵退出码（区别于任何真实子进程退出码）。
inline constexpr int kTestSkipSystem = -1;

// MSVC 的 std::system → cmd /c：命令串以引号开头会触发 cmd 的"首尾成对剥除"
// 规则（剥掉首引号 → 内层引号失衡 → 整串被当命令名，子进程不执行）。加
// cmd /c 前缀让字符串不以引号开头 → 引号按字面解析（发布门禁 MSVC 矩阵实测）。
// stderr_path 非空时追加重定向（POSIX 与 cmd /c 均接受 `2> path`）。
[[nodiscard]] inline std::string child_cmd(const std::string& self, const std::string& args,
                                           const char* stderr_path = nullptr)
{
#ifdef _WIN32
    std::string cmd = "cmd /c \"" + self + "\" " + args;
#else
    std::string cmd = "\"" + self + "\" " + args;
#endif
    if (stderr_path != nullptr) cmd += std::string(" 2> ") + stderr_path;
    return cmd;
}

// 启动子进程并返回（已归一化的）退出码；无法启动 → kTestSkipSystem + 打印 SKIP。
[[nodiscard]] inline int run_child(const std::string& self, const std::string& args,
                                   const char* stderr_path = nullptr)
{
    const std::string cmd = child_cmd(self, args, stderr_path);
    const int rc = std::system(cmd.c_str());
    if (rc == -1)
    {
        std::printf("[SKIP] 无法启动子进程（system 返回 -1）\n");
        return kTestSkipSystem;
    }
    return rc;
}

// std::system 退出码归一化（Windows 直接返回；POSIX 解 WIFEXITED/WIFSIGNALED）。
[[nodiscard]] inline int normalize_system_rc(int rc)
{
#ifdef _WIN32
    return rc;
#else
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    if (WIFSIGNALED(rc)) return 128 + WTERMSIG(rc);
    return rc;
#endif
}

// 读整个文件为字符串（打不开 → 空串）。MSVC CRT 把 fopen 标记 deprecated
// （-Werror 下编译失败）→ 走 fopen_s；clang++ 在 Windows 下也定义 _MSC_VER，
// 故不能按"编译器"判分支。
[[nodiscard]] inline std::string read_file_contents(const char* path)
{
    std::string s;
    std::FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path, "rb") != 0) f = nullptr;
#else
    f = std::fopen(path, "rb");
#endif
    if (f == nullptr) return s;
    char buf[512];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
        s.append(buf, n);
    std::fclose(f);
    return s;
}
