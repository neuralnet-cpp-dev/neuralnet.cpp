// ── assert_always_test — RV-01：前置条件校验在 Release（NDEBUG）下也必须终止 ──
//
// 背景：`EX_ASSERT` 是**可选诊断**（NDEBUG 下展开为空），把它用在"断言后仍继续
// 解引用/索引被校验对象"的位置 = Release 静默 UB（越界读写 / 空指针解引用）。
// 修法是把这类点位换成 `EX_ASSERT_ALWAYS` / `EX_FATAL`（两者**无条件**终止并打印
// `file:line`），本测试即该修法的负例回归：
//
// 覆盖（每个负例经子进程断言，本进程不终止；子进程 stderr 重定向到文件后校验）：
//   ① `MatrixT::at` 越界            → EX_FATAL（algebra_matrix.hpp）
//   ② 未绑定引擎的 `Model::engine()` → EX_FATAL（model_container.hpp）
//   ③ `sample_next_token_` 空 logits → EX_ASSERT_ALWAYS（compute_layer_base.hpp）
//   ④ 未 init 的层调 forward（→ engine_ref）→ EX_FATAL（compute_layer_base.hpp）
//
// 断言口径（三条同时满足才算通过）：退出码非零 + 打印 `<tag> failed at` +
// 紧跟 `file:line`（冒号后是数字）+ 携带该点位自己的消息。tag 必须是新的
// `EX_ASSERT_ALWAYS` / `EX_FATAL`（而不是旧的 EX_ASSERT 路径）——后者在 NDEBUG
// 下根本不打印，本断言因此**在 Release 与 Debug 两种构建下都有效**。
//
// 子进程模式：--crash-matrix-at / --crash-model-unbound / --crash-empty-logits
//             / --crash-layer-uninit
// （父进程 std::system 自举）。退出码：0 = 通过，1 = 失败。
// ───────────────────────────────────────────────────────────────────────────

#include <cstdio>
#include <cstdlib>
#include <cstring>   // std::strlen（tag 之后的扫描起点）
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/resource.h>
#include <sys/wait.h>
#endif

#include <exstl/error_macros.hpp>

#include "test_common.hpp"
import nn.cli;
import nn.core;
import nn.dataset;
import nn.domain;
import nn.engine;
import nn.expr;
import nn.kvrecord;
import nn.layer;
import nn.loss;
import nn.model;
import nn.opt;
import nn.tokenizer;
import nn.train;

int g_fail = 0;

namespace
{

constexpr int kSkip = kTestSkipSystem;   // std::system 无法启动子进程（区别于任何真实退出码）

std::string g_self;                              // argv[0]：子进程自举用
const char* kLogPath = "nn_assert_always_child.log";   // 子进程 stderr 落地

const char* kTagAssert = "EX_ASSERT_ALWAYS failed at";
const char* kTagFatal = "EX_FATAL failed at";

// run_self / normalize_rc / read_log（cmd /c、fopen_s）收敛于 test_common.hpp：
// run_child(g_self, arg, kLogPath) + normalize_system_rc + read_file_contents(kLogPath)。

// "<tag> failed at <file>:<line>: <msg>" —— 三个要素都要在：tag 命中 → 其后
// **第一处"冒号 + 数字"**即 <file>:<line> 的分隔冒号 → 消息子串跟在它之后。
// ⚠ 不能取 tag 后的第一个冒号：Windows 路径自带驱动器冒号（`D:\nn-ab\...`），
// 取第一个会把 `D:` 当成行号分隔符（本测试在 102 的 clang-cl 配置下实测踩到）。
bool has_fatal_line(const std::string& log, const char* tag, const char* msg)
{
    const std::size_t p = log.find(tag);
    if (p == std::string::npos) return false;
    std::size_t colon = std::string::npos;
    for (std::size_t i = p + std::strlen(tag); i + 1 < log.size(); ++i)
    {
        if (log[i] == ':' && log[i + 1] >= '0' && log[i + 1] <= '9')
        {
            colon = i;
            break;
        }
    }
    if (colon == std::string::npos) return false;
    return log.find(msg, colon) != std::string::npos;
}

// 一个负例：非零退出 + 打印 tag/file:line/消息
void check_crash_case(const char* arg, const char* tag, const char* msg, const char* what)
{
    const int rc = normalize_system_rc(run_child(g_self, arg, kLogPath));
    if (rc == kSkip) return;
    CHECK(rc != 0, what);

    const std::string log = read_file_contents(kLogPath);
    const bool ok = has_fatal_line(log, tag, msg);
    CHECK(ok, (std::string(what) + "：stderr 含 tag/file:line/消息").c_str());
    if (!ok) std::printf("  子进程 stderr 捕获：<<<%s>>>\n", log.c_str());
}

} // namespace

int main(int argc, char* argv[])
{
    g_self = (argc > 0 && argv[0] != nullptr) ? argv[0] : "";

    // ── 子进程模式：只在父进程经 std::system 自举时进入（走到终止即成功）────
    if (argc >= 2)
    {
        // 这些子进程是**故意** abort 的负例：关闭 core dump，避免
        // systemd-coredump 每次 ctest 记录多条 SIGABRT（父进程只看退出码/stderr）。
#ifndef _WIN32
        const struct rlimit no_core{0, 0};
        (void)setrlimit(RLIMIT_CORE, &no_core);
#endif
        const std::string mode = argv[1];
        if (mode == "--crash-matrix-at")
        {
            nn::Matrix m(2, 2);
            const nn::Scalar v = m.at(5, 5);   // 越界：断言后仍会 ptr()[index(5,5)]
            std::printf("不应到达 v=%g\n", static_cast<double>(v));
            return 0;
        }
        if (mode == "--crash-model-unbound")
        {
            nn::Model model;                   // 未绑定引擎
            (void)model.engine();              // 访问咽喉 fail-fast
            std::printf("不应到达\n");
            return 0;
        }
        if (mode == "--crash-empty-logits")
        {
            std::vector<nn::Scalar> empty;
            std::mt19937_64 rng(1);
            std::uniform_real_distribution<nn::Scalar> dist(0.0, 1.0);
            const std::size_t v = nn::sample_next_token_(empty, 1.0, rng, dist);
            std::printf("不应到达 v=%zu\n", v);
            return 0;
        }
        if (mode == "--cli-reject-cla-offload" || mode == "--cli-reject-layout-offload" ||
            mode == "--cli-allow-own-offload")
        {
            std::vector<std::string> args = {"text_train", "missing.nndataset", "--gpu",
                                             "--activation-offload", "--num-layers", "2"};
            if (mode == "--cli-reject-cla-offload")
                args.insert(args.end(), {"--cla-group", "2"});
            else
                args.insert(args.end(), {"--arch-layout",
                    mode == "--cli-reject-layout-offload" ? "own:0,share" : "own:0,own:0"});
            std::vector<char*> argp;
            for (auto& arg : args) argp.push_back(arg.data());
            (void)nn::cli::parse_text_train_args(static_cast<int>(argp.size()), argp.data());
            return 0;
        }
        if (mode == "--crash-shared-kv-offload" || mode == "--crash-layout-offload")
        {
            const bool layout = mode == "--crash-layout-offload";
            std::vector<nn::GptLayerEntry> entries;
            if (layout) entries = {{false, 0}, {true, 0}};
            nn::GPTModel model(32, 16, 8, 2, 32, 2, nn::PosEncodingType::RoPE,
                               nn::ActivationType::GeLU, nn::NormType::LayerNorm,
                               nn::PrecisionProfile{}, false, 0, false,
                               nn::WeightQuant::None, false, layout ? 1 : 2, entries);
            model.set_activation_offload(true);
            return 0;
        }
        if (mode == "--crash-layer-uninit")
        {
            // 未 init(engine) 的层 → engine_ref() → EX_FATAL（Release 下旧行为是
            // EX_ASSERT 为空、随后 `return *engine_` 空解引用）
            nn::Linear lin(3, 2);
            auto eng_owner = nn::create_cpu_engine();
            nn::ComputeEngine& eng = *eng_owner;
            nn::Tensor x = eng.create_tensor(3, 1);
            const auto y = lin.forward(x);   // Result<Tensor>（失败即已终止）
            std::printf("不应到达 %zux%zu\n", y->rows(), y->cols());
            return 0;
        }
    }

    std::puts("=== assert_always (RV-01：前置条件校验在 NDEBUG 下也终止) ===");
    std::printf("[info] NDEBUG=%d（EX_ASSERT_ALWAYS/EX_FATAL 与构建类型无关）\n",
#ifdef NDEBUG
                1
#else
                0
#endif
    );

    // 正例：条件成立时宏不得有任何副作用
    EX_ASSERT_ALWAYS(2 + 2 == 4, "算术条件成立");
    CHECK(true, "EX_ASSERT_ALWAYS 条件成立时不终止");

    // 负例三件（详见文件头）
    check_crash_case("--crash-matrix-at", kTagFatal, "MatrixT::at index out of range",
                     "MatrixT::at 越界 → 非零退出");
    check_crash_case("--crash-model-unbound", kTagFatal,
                     "未绑定引擎（构造时引擎必须由 shared_ptr 管理）",
                     "未绑定 Model::engine() → 非零退出");
    check_crash_case("--crash-empty-logits", kTagAssert, "sample_next_token_: empty logits",
                     "sample_next_token_ 空 logits → 非零退出");
    check_crash_case("--crash-layer-uninit", kTagFatal, "未绑定引擎（先调 init(engine)）",
                     "未 init 的层 forward → 非零退出");

    check_crash_case("--crash-shared-kv-offload", kTagAssert,
                     "is incompatible with activation offload", "CLA with offload rejected");
    check_crash_case("--crash-layout-offload", kTagAssert,
                     "is incompatible with activation offload", "Explicit share with offload rejected");

    for (const auto* mode : {"--cli-reject-cla-offload", "--cli-reject-layout-offload"})
    {
        const int rc = normalize_system_rc(run_child(g_self, mode, kLogPath));
        if (rc != kSkip)
            CHECK(rc == 1 && read_file_contents(kLogPath).find("incompatible with --activation-offload")
                                 != std::string::npos,
                  mode);
    }
    const int offload_rc = normalize_system_rc(run_child(g_self, "--cli-allow-own-offload", kLogPath));
    if (offload_rc != kSkip) CHECK(offload_rc == 0, "Independent KV with offload allowed");

    std::remove(kLogPath);
    std::printf("\nassert_always_test: %d failure(s)\n", g_fail);
    return g_fail != 0 ? 1 : 0;
}
