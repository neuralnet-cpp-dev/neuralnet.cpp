// ── gpt_test — GPT 模型合并测试 ─────────────────────────────────────────────
// 合并：gpt_gradcheck + gpt_checkpoint_test
// 覆盖：GPTModel 整链数值梯度检查 / 梯度检查点一致性
// ───────────────────────────────────────────────────────────────────────────

#include <cstdio>
#include <iostream>
#include <thread>

#define main test_gpt_gradcheck
// ── prelude（聚合体头提升）───────────────────────────────────────
// 下方首个嵌套 .cpp 起即出现 import；MSVC 模块消费方对「import 之后再
// 文本 include 同一头」不合并实体（C2953/C2572 族，上游 microsoft/STL
// #6436 同类）。故把 flatten（本文件+全部嵌套 .cpp）的头在此先行包含；
// include guard 幂等，clang/GCC 路径无害。改动此块须同步嵌套文件的头集合。
#include <exstl/error_macros.hpp>
#include <array>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <string_view>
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
#include <vector>

#include "gpt_gradcheck.cpp"
#undef main

#define main test_gpt_checkpoint
#include "gpt_checkpoint_test.cpp"
#undef main

// 环境指纹（C6/P1-4）：偶发失败曾因"日志被覆盖"无法归因；本行把"编译器 /
// 标准库 / 构建类型 / 线程数 / FMA"一次性写进日志，使任何一次失败都自带
// 环境坐标（本测试的两半输入全部固定种子 ⇒ 同环境输出逐字节一致，
// 200 次直跑实测单一 md5）。
static void print_env_fingerprint()
{
#if defined(__clang__)
    const char* compiler = "clang " __clang_version__;
#elif defined(_MSC_VER)
    const char* compiler = "msvc";
#elif defined(__GNUC__)
    const char* compiler = "gcc " __VERSION__;
#else
    const char* compiler = "unknown";
#endif
#if defined(_LIBCPP_VERSION) && defined(__GLIBCXX__)
    const char* stdlib = "libc++(with libstdc++ headers)";
#elif defined(_LIBCPP_VERSION)
    const char* stdlib = "libc++";
#elif defined(__GLIBCXX__)
    const char* stdlib = "libstdc++";
#else
    const char* stdlib = "unknown";
#endif
#if defined(NDEBUG)
    const char* build = "Release(NDEBUG)";
#else
    const char* build = "Debug/RelWithDebInfo";
#endif
#if defined(__FMA__)
    const char* fma = "on";
#else
    const char* fma = "off";
#endif
    std::printf("[env] %s / %s / %s / hw_threads=%u / FMA=%s\n", compiler, stdlib, build,
                static_cast<unsigned>(std::thread::hardware_concurrency()), fma);
}

int main(int argc, char* argv[])
{
    int failures = 0;

    print_env_fingerprint();

    std::puts("=== gpt_gradcheck (full-chain numerical) ===");
    failures += test_gpt_gradcheck(argc, argv);

    { // CLA 变体：跟随块无 w_k/w_v、K/V 共享 → 整链数值梯度单独验一遍
        //   （组长参数收到的梯度 = 自身 + 组内跟随块两路贡献，只有对拍能抓住）
        std::puts("--- gpt_gradcheck: CLA(cla_group=2) variant ---");
        char n0[] = "gpt_gradcheck", n1[] = "--cla-group", n2[] = "2";
        char* av_cla[] = {n0, n1, n2};
        failures += test_gpt_gradcheck(3, av_cla);
    }

    std::puts("=== gpt_checkpoint (activation checkpointing) ===");
    failures += test_gpt_checkpoint();

    std::printf("\ngpt_test: %d failure(s)\n", failures);
    return failures != 0 ? 1 : 0;
}
