// ── rapt_test — RAPT (ReLU 线性注意力) 合并测试 ─────────────────────────────
// 合并：rapt_gradcheck + rapt_smoke_test + rapt_checkpoint_test
// 覆盖：数值梯度检查 / 端到端冒烟 / 梯度检查点一致性
// （GPU 侧的 activation offload 见独立目标 rapt_offload_test）
// ───────────────────────────────────────────────────────────────────────────

#include <cstdio>
#include <iostream>
#include <string>

#include <exstl/error_macros.hpp>

#define main test_rapt_gradcheck
// ── prelude（聚合体头提升）───────────────────────────────────────
// 下方首个嵌套 .cpp 起即出现 import；MSVC 模块消费方对「import 之后再
// 文本 include 同一头」不合并实体（C2953/C2572 族，上游 microsoft/STL
// #6436 同类）。故把 flatten（本文件+全部嵌套 .cpp）的头在此先行包含；
// include guard 幂等，clang/GCC 路径无害。改动此块须同步嵌套文件的头集合。
#include <cmath>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
#include "test_common.hpp"
// 聚合体必须在此（任何嵌套子用例的文本 include 之前）自带全域 import：
// 本 wrapper 把多个子用例展平成一个 TU，子用例历史上的依赖面由公共头兜底，
// 单看各自 import 列表推不出真实面（见 CMakeLists 的 nn_source_modules）。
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
#include <algorithm>
#include <limits>

#include "rapt_gradcheck.cpp"
#undef main

#define main test_rapt_smoke
#include "rapt_smoke_test.cpp"
#undef main

#define main test_rapt_checkpoint
#include "rapt_checkpoint_test.cpp"
import nn.cli;
using nn::cli::EngineConfig;
using nn::cli::create_engine;
#undef main

int main(int argc, char* argv[])
{
    // --gpu 用例的可用性预检（与 cnn_test 同款约定）：GPU 不可用（未编译
    // Vulkan / 初始化失败）→ 77，依 ctest SKIP 约定记 Skipped 而非假红。
    // 子测试本身在引擎创建失败时返回 1，没有 77 语义，故在这里统一预检。
    // （本次因新增 rapt_test_f16_gpu 用例才暴露此前缺这层预检。）
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) != "--gpu") continue;
        nn::cli::EngineConfig ec;
        ec.use_gpu = true;
        auto probe = nn::cli::create_engine(ec);
        EX_EXIT(probe, 77, "GPU 不可用，跳过: ");
        break;
    }

    int failures = 0;

    std::puts("=== rapt_gradcheck (RLA core + block) ===");
    failures += test_rapt_gradcheck(argc, argv);

    std::puts("=== rapt_smoke (build + spec roundtrip + loss) ===");
    failures += test_rapt_smoke(argc, argv);

    std::puts("=== rapt_checkpoint (activation checkpointing) ===");
    failures += test_rapt_checkpoint();

    std::printf("\nrapt_test: %d failure(s)\n", failures);
    return failures != 0 ? 1 : 0;
}
