# CMake 3.30+ required for C++26 standard support (stable in 3.30+)
cmake_minimum_required(VERSION 3.30)

# ── 编译器与标准库：一律使用默认，不由本文件指定 ──────────────────────────
# 编译器：用 CMake 默认探测结果，或调用方显式 -DCMAKE_CXX_COMPILER / CXX 环境变量。
# 标准库：用编译器默认（Linux clang/gcc 默认 libstdc++）。如需 libc++，由调用方
# 通过 -DCMAKE_CXX_FLAGS / -DCMAKE_EXE_LINKER_FLAGS 统一指定（编译与链接必须一致，
# 否则链接期会出现 std 符号 ABI 不匹配）。
# 本文件不再隐式挑选编译器或 stdlib，避免与调用方/CI 的设置冲突。

# VERSION 以 git tag 为准（本仓无 CONFIGURE_FILE 消费该字段，
# 它只是元数据——发版时同步到最新 tag，实际版本以 git tag / gh release 为准）
project(neuralnet.cpp VERSION 1.19.0 LANGUAGES CXX)

# ── Windows：MSVC CRT 的 insecure 弃用（getenv 等）在 clang -Werror 下报错 ──
# _CRT_SECURE_NO_WARNINGS 是 MSVC CRT 官方逃生阀（cl / clang-cl / clang++ 通用）。
# 40HX（Windows + clang 23 + MSVC STL + GPU）实测必需：nn_warmup / GPU 引擎头
# 的 std::getenv 在 -Wdeprecated-declarations -Werror 下直接编译失败。
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# GNUInstallDirs：定义 CMAKE_INSTALL_LIBDIR/BINDIR/INCLUDEDIR（install 布局用，
# docs/internal/34 §5 与 33 §4.3 的 bin/ + lib/ + include/ 干净产物）。
include(GNUInstallDirs)

# ── IDE / clangd：导出 compile_commands.json（仅顶层工程时）───────────────
# include 路径（include/ + exstl/include + kvrec/include +
# engine/abstraction/include）全部来自 target_include_directories，clangd
# 没有编译数据库就解析不到 <neuralnet.cpp/xxx.hpp>。Ninja/Makefile 生成器有效，
# MSVC/Xcode 忽略；嵌入消费方是否导出由其顶层工程决定，这里不越权。
if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# ══════════════════════════════════════════════════════════════════════════
#  作为库被消费（add_subdirectory / FetchContent 嵌入 3rd_party）的门控
# ══════════════════════════════════════════════════════════════════════════
# PROJECT_IS_TOP_LEVEL：本文件是顶层工程（正常开发/CI）时 ON；被消费方
# add_subdirectory 嵌入时 OFF。据此默认值翻转，让嵌入方**只拿到库目标**，
# 不被迫编译本仓 12 个 app/探针/基准（可显式 -DNN_BUILD_APPS=ON 打开）。
option(NN_BUILD_APPS "Build neuralnet.cpp application/bench executables"
       ${PROJECT_IS_TOP_LEVEL})

# ── GPU（Vulkan）开关：消费方在自己工程里一行控制 NN_HAS_VULKAN ───────────
#   AUTO（默认）= 探测到 Vulkan+glslc 就启用，否则纯 CPU（本仓历史行为）
#   ON          = 强制要求，缺 Vulkan 或 glslc 直接配置失败（fail-fast）
#   OFF         = 完全跳过：不探测 Vulkan，也不构建引擎的 GPU 侧（最短路径）
# 嵌入方写法：在 add_subdirectory **之前** set(NN_ENABLE_GPU OFF)（或 -D）。
set(NN_ENABLE_GPU "AUTO" CACHE STRING "GPU support: AUTO (detect) / ON (require) / OFF (disable)")
set_property(CACHE NN_ENABLE_GPU PROPERTY STRINGS AUTO ON OFF)
if(NOT NN_ENABLE_GPU MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "NN_ENABLE_GPU must be AUTO/ON/OFF, got '${NN_ENABLE_GPU}'")
endif()

# ── 本仓源/构建根（CACHE，全局可见）─────────────────────────────────────
# CMake 函数体在**调用方作用域**求值，被嵌入时 CMAKE_SOURCE_DIR 会解析到
# 消费方的工程根（不是本仓），故本仓的根路径烘焙进 CACHE：nn_add_module 等
# 一律引用下面两个变量，与调用方是谁无关。
set(NN_LIB_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE INTERNAL
    "neuralnet.cpp source root (stable under add_subdirectory)")
set(NN_LIB_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}" CACHE INTERNAL
    "neuralnet.cpp binary root (stable under add_subdirectory)")

# ── C++ 模块：粒度导入路径，显式接线，不开 CMake 模块扫描 ────────────────
# 本仓自 2026-11-01 起提供粒度 C++20 模块（nn.core / nn.kvrecord /
# nn.dataset / nn.tokenizer，见下方 nn_add_module 块与 research/modules-import-nn）。
# 但**不**为此打开 CMake 默认的模块依赖扫描：C++20 起 CMake 默认给每个源文件
# 追加一次 `clang-scan-deps` 依赖扫描（build.ninja 里的 *.obj.ddi / CXX.dd /
# *.obj.modmap 三条边），实测每个 TU 约 2.1s（占单文件编译时间 ~12%），而本仓
# 的模块路径走**显式 BMI 自定义命令 + -fmodule-file 传播**（nn_add_module /
# nn_use_modules），只有模块单元与它们的消费方参与，其余 ~270 个 TU 零扫描。
# 若将来改用 CMake 原生 FILE_SET CXX_MODULES，删掉这一行即可恢复默认行为。
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# BMI 产物扩展名按编译器分派：cl 走 /interface 产 .ifc，GNU 驱动 Clang 走
# --precompile 产 .pcm。nn_add_module 的自定义命令/DEPS、nn_mod_* 的
# -fmodule-file 与 /reference、nn_use_modules 的 OBJECT_DEPENDS 都从这里取，
# 避免多处字面量漂移。
if(MSVC)
    set(NN_BMI_EXT "ifc")
else()
    set(NN_BMI_EXT "pcm")
endif()

# ── C++26 标准 ──────────────────────────────────────────────────────────
# CMake 4.3 尚未内置 MSVC 的 CXX26 方言标志映射（VS2026 cl 19.51 也不认
# /std:c++26，C++26 特性走 /std:c++latest），故对 MSVC 用 CMAKE_CXX_STANDARD=23
# 让方言探测通过，再显式传 /std:c++latest。Clang/GCC 走标准 CMAKE_CXX_STANDARD=26。
if(MSVC)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED OFF)
    set(CMAKE_CXX_EXTENSIONS OFF)
    add_compile_options(/std:c++latest)
else()
    set(CMAKE_CXX_STANDARD 26)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
endif()

# ── 默认 Release 模式，可通过 -DCMAKE_BUILD_TYPE=Debug 切换 ────────────────
# 仅顶层工程时设置：嵌入（add_subdirectory）时不得强改消费方的构建类型。
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── 构建类型判定（configure 期单一真源）────────────────────────────────────
# NN_IS_DEBUG 供所有"按构建类型分派"的旗标组装复用（BMI 优化档选择、
# CRT 镜像的 /MDd、msvcrtd 等），避免各处散写 CMAKE_BUILD_TYPE 字符串比较。
# ⚠ 多配置生成器（CMAKE_CONFIGURATION_TYPES）无 CMAKE_BUILD_TYPE → 恒为
#   FALSE（按非 Debug 处理）——与既有 BMI 口径一致：BMI 自定义命令是
#   configure 期产物，本来就只服务单配置生成器（Ninja/Make）。
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(NN_IS_DEBUG TRUE)
else()
    set(NN_IS_DEBUG FALSE)
endif()

# ── 公共编译标志 ─────────────────────────────────────────────────────────
# 项目规范：禁止异常、开启严格警告。按编译器选择对应标志：
# - Clang/GCC：-fno-exceptions -Wall -Wextra -Wpedantic -Werror
# - MSVC：     /W4 /permissive- /Zc:preprocessor（严格一致性）；保留 /EHsc
#              （ppltasks.h 需要），不强制 /WX（MSVC 与 clang 警告集不同，
#              代码未按 MSVC 零警告编写）
#
# /Zc:preprocessor 是**必需**项，不是加固项（2026-10-10 四编译器矩阵实测）：
#   cl.exe 默认走传统预处理器，它在把 `__VA_ARGS__` 代入**嵌套宏调用**时
#   会把整个实参表当成**一个**实参（core_errors.hpp 的 EX_DETAIL_PICK2/3 实参
#   计数分发因此全部错位）。后果对两种语义都致命：
#     · `EX_UNWRAP(cond, "ctx")` → 错选 EX_UNWRAP_1 → 展开成逗号表达式
#       `check_value((cond, "ctx"), …)` → 条件恒为字符串指针（恒真）
#       → **检查静默失效且编译通过**（实测：`EX_UNWRAP(false, "x")` 不 abort）；
#     · `EX_EXIT(cond, code, "ctx")` → 错选 EX_PICK_END → C3861 编译失败。
#   打开 /Zc:preprocessor 后两种形态均按 C++ 标准展开（实测 `EX_UNWRAP(false,…)`
#   正常 abort），本仓 500+ 处宏调用点的语义在 MSVC 下才与 clang/GCC 一致。
#   该开关同时也是**接口**选项（见下方 nn_core），否则库外消费者在 cl.exe 下
#   会拿到失效的 EX_UNWRAP。
if(MSVC)
    # ⚠ 字符集只用 **/utf-8 一种写法**（= /source-charset:utf-8 +
    #   /execution-charset:utf-8）。此前这里写的是那对分开的开关，而
    #   `neuralnet_cpp` 的 **INTERFACE** 选项又给链接它的目标追加了 /utf-8 →
    #   同一条命令行同时出现两者 ⇒ cl 直接报
    #   `D8016: "/source-charset:utf-8"和"/utf-8"命令行选项不兼容`（实测
    #   MSVC 19.51 / VS18：凡是链接本库的目标全数编译失败，MSVC 配置整体不可用）。
    #   实测（D:\probe.bat）：`/utf-8 /utf-8` 与「同一对开关重复两遍」都合法，
    #   只有"混用两种写法"才报冲突——故统一成 /utf-8，目录级与接口级重复无害。
    # /bigobj：Debug 下 text_train.cpp（header-only 全量展开）实测触发
    # C1128「节数超过对象文件格式限制」（P1-5，MSVC 19.51 / VS18，2026-10-18）；
    # Release 未触发，但该限制与优化级别相关，统一打开以避免配置相关失败。
    # 单一真源：NN_COMMON 同时喂目录级 add_compile_options 与 nn_add_module
    # 的 BMI 自定义命令（自定义命令不继承目录级选项，漏镜像 = IFC 导入时
    # configuration 不一致，与 clang 侧 PCM mismatch 同因）。
    set(NN_COMMON_COMPILE_OPTIONS /W4 /permissive- /Zc:preprocessor /utf-8 /bigobj)
    add_compile_options(${NN_COMMON_COMPILE_OPTIONS})
    # /STACK：MSVC 默认 1 MB 栈。Debug 下多个模型/序列化测试实测
    # STATUS_STACK_OVERFLOW (0xC00000FD)（P1-5，2026-10-18：t1_58 / bitnet_struct /
    # model_roles / batchnorm / model_spec_validation / text_train_modules /
    # train_state）；Linux 默认 8 MB。统一抬到 8 MB，与 Linux 口径对齐。
    add_link_options(/STACK:8388608)
else()
    # ── NN_COMMON_COMPILE_OPTIONS：公共编译选项**单一真源**（P0/D1）────────
    # 目录级 add_compile_options 与 nn_add_module 的 BMI 自定义命令共用本
    # 变量——两处曾各写一份，任何一侧漂移都会让 PCM 加载报
    # "configuration mismatch"（-pthread / 工具链 flags / -D 缺失均属此类）。
    set(NN_COMMON_COMPILE_OPTIONS
        -fno-exceptions -Wall -Wextra -Wpedantic -Werror)
    # GCC 15.2 在 -O3 下对 std::optional / std::unique_ptr 的**内联析构**
    # 报 -Wmaybe-uninitialized 假阳性（诊断里的内存位置全是 <unknown>；实测
    # src/layer_lifetime_test.cpp 的 `unique_ptr<nn::Model>` 析构路径，成员已由
    # make_unique/默认初始化，无真实未初始化读取）。Clang 不产生该告警，因此
    # 只对 GNU 关闭此子告警；-Wuninitialized 保持开启。
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        list(APPEND NN_COMMON_COMPILE_OPTIONS -Wno-maybe-uninitialized)
    endif()
    add_compile_options(${NN_COMMON_COMPILE_OPTIONS})
endif()

# ── LTO（链接期优化，2026-11：Clang thin LTO）──────────────────────────
# 用 Clang thin LTO（并行分片 + 惰性合并，性能优于 GCC fat LTO）+ LLD 链接器。
# 仅 Clang（非 MSVC 分支）生效；GCC 构建不自动开（避免 GCC LTO 与 -Werror
# 的组合噪音）。NN_ENABLE_LTO=OFF 可关闭（A/B 或排障）。需 clang + lld。
option(NN_ENABLE_LTO "Clang thin LTO（需 LLD）" ON)
if(NN_ENABLE_LTO AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT MSVC)
    # -flto=thin 进 NN_COMMON（P0/D1）：消费方目标与 BMI 同源。--precompile
    # 只做前端、不 codegen，实测该 flag 可接受（拒绝时再排除并注释）。
    list(APPEND NN_COMMON_COMPILE_OPTIONS -flto=thin)
    add_compile_options(-flto=thin)
    add_link_options(-flto=thin -fuse-ld=lld)
    message(STATUS "LTO: Clang thin LTO + LLD 已启用（NN_ENABLE_LTO=OFF 可关闭）")
endif()

# Windows 上的 clang++（GNU-like 驱动）不是 CMake 的 MSVC 分支，但链接仍走
# link.exe，默认栈同样是 1 MB。实测（102 / clang 23.1 + MSVC STL / Release）
# t1_58_test、bitnet_struct_test、model_roles_test 在 ctest 中 SegFault；
# 与 cl.exe 的 0xC00000FD 同源。用 -Wl, 把 /STACK 透传给 link.exe。
if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
    add_link_options(-Wl,/STACK:8388608)
endif()

# ── 编译器特有选项 ───────────────────────────────────────────────────────
# -fexperimental-library 仅 Clang 识别；GCC 不识别会产生警告
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    # f16 矩阵乘法（MatrixT<F16>）无原生 x86 SIMD → 优化器无法向量化是预期行为
    # （§7.2 兼容路径：f32 参考计算 + f16 舍入），抑制 -Wpass-failed 避免 -Werror 下编译失败
    list(APPEND NN_COMMON_COMPILE_OPTIONS -fexperimental-library -Wno-pass-failed)
    add_compile_options(-fexperimental-library)
    add_compile_options(-Wno-pass-failed)
endif()
# C++ 标准库由编译器默认决定（见文件开头的说明），此处不再显式指定 -stdlib。
#
# ── 编译器缓存（可选，强烈建议装了就用）──────────────────────────────────
# 自动探测 ccache / sccache（Windows 上 ccache 常缺席、sccache 更常见），也可用
# `-DNN_COMPILER_LAUNCHER=<path>` 显式指定（显式指定为空串 = 禁用）。
# 对本 header-only 工程收益很大：改动只影响单个 TU 时，未变 TU 直接命中缓存。
# ⚠ 调用方若已给 CMake 原生的 `-DCMAKE_CXX_COMPILER_LAUNCHER=...`（CI 就是这么
#   配的），这里**不再重复包一层** RULE_LAUNCH_COMPILE——两套机制叠加会变成
#   `ccache ccache clang++`。
# ⚠ RULE_LAUNCH_* 是 **GLOBAL 属性**，会作用于整个构建树——嵌入（add_subdirectory）
#   消费方的构建时**自动探测一律不生效**（避免污染消费方）；消费方想要就自己设
#   CMAKE_CXX_COMPILER_LAUNCHER，或显式传 -DNN_COMPILER_LAUNCHER=<path>（显式 =
#   调用方主动要求，允许生效于整个构建树）。
set(NN_COMPILER_LAUNCHER "" CACHE STRING
    "Compiler launcher prefix (e.g. ccache / sccache); empty = auto-detect (top-level only)")
set(NN_COMPILER_LAUNCHER_EXPLICIT "OFF" CACHE INTERNAL "NN_COMPILER_LAUNCHER passed by caller")
if(NN_COMPILER_LAUNCHER)
    set(NN_COMPILER_LAUNCHER_EXPLICIT "ON")
endif()
if(NOT NN_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER AND PROJECT_IS_TOP_LEVEL)
    find_program(NN_CCACHE_PROGRAM ccache)
    find_program(NN_SCCACHE_PROGRAM sccache)
    if(NN_CCACHE_PROGRAM)
        set(NN_COMPILER_LAUNCHER "${NN_CCACHE_PROGRAM}")
    elseif(NN_SCCACHE_PROGRAM)
        set(NN_COMPILER_LAUNCHER "${NN_SCCACHE_PROGRAM}")
    endif()
endif()
if(NN_COMPILER_LAUNCHER AND (NN_COMPILER_LAUNCHER_EXPLICIT OR PROJECT_IS_TOP_LEVEL))
    # ── ccache：把 sloppiness 钉进编译命令 ────────────────────────────────
    # `time_macros`：本仓无 `__DATE__`/`__TIME__`/`__TIMESTAMP__`，钉上是防御性
    # 配置（防未来头引入时间宏后 ccache 静默退化为预处理模式不命中）。
    # `pch_defines`：本仓不产 PCH，此项仅作无害冗余保留（个别环境的工具链
    # 自带前置包含时仍用得上）。
    # 用 `cmake -E env` 钉在命令前缀里，**不依赖用户全局 ccache 配置**
    #（避免"换个机器/换个人就悄悄失效，还看不出慢在哪"）。
    if(NN_COMPILER_LAUNCHER MATCHES "ccache")
        # ⚠ 必须写成**单个**字符串：写成两个相邻的带引号参数会变成 CMake 列表
        #   （分号连接）→ 命令行里被 `sh` 当成第二个命令，实测报
        #   `-E env ;CCACHE_SLOPPINESS=...`。
        set(NN_COMPILER_LAUNCHER "${CMAKE_COMMAND} -E env CCACHE_SLOPPINESS=pch_defines,time_macros ${NN_COMPILER_LAUNCHER}")
    endif()
    message(STATUS "Compiler launcher: ${NN_COMPILER_LAUNCHER}")
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${NN_COMPILER_LAUNCHER}")
    # 不挂 RULE_LAUNCH_LINK：链接由 LTO/LLD 主导（见上方 NN_ENABLE_LTO），ccache
    # 对链接步骤只是进程开销与 "called for linking" 统计噪声；真正想缓存链接
    # 结果需要 sccache 的链接模式，而不是这里的通用 RULE_LAUNCH_LINK。
elseif(CMAKE_CXX_COMPILER_LAUNCHER)
    message(STATUS "Compiler launcher: ${CMAKE_CXX_COMPILER_LAUNCHER} "
                   "(来自 CMAKE_CXX_COMPILER_LAUNCHER，用 CMake 原生机制)")
else()
    message(STATUS "Compiler launcher: (none found; install ccache or sccache for faster rebuilds)")
endif()

# ── 按构建类型设置优化标志 ───────────────────────────────────────────────
# Release: -O3 -funroll-loops -march=native（最大性能）
# Debug:   -O0 -g（调试优先）
# 注意：不使用 -ffast-math，因为它会禁用 NaN/Infinity 支持，影响训练稳定性
# MSVC 对应 /fp:fast 同样禁用 NaN 语义（实测：base 子仓 precision_type_test 的
# "NaN != NaN" / "NaN 比较均为 false" 断言在 /fp:fast 下被编译器折叠为
# false → 假失败；/fp:precise 下全绿）→ 按同一铁律用 /fp:precise。
# Clang/GCC 用 -O3 + 向量化（自带 -fno-math-errno/-fno-trapping-math）。
#
# -march=native 会让二进制只能在编译机同代 CPU 上运行，分发/换机可能 SIGILL。
# 默认开启（本地追求最大性能）；发布/CI 构建请用 -DNN_ENABLE_NATIVE=OFF 生成
# 通用可移植基线（见 .github/workflows 的 Configure 步骤）。
option(NN_ENABLE_NATIVE "Enable -march=native (max perf, non-portable binary)" ON)
if(MSVC)
    set(RELEASE_FLAGS /O2 /fp:precise)
    set(DEBUG_FLAGS /Od /Zi)
else()
    if(NN_ENABLE_NATIVE)
        set(RELEASE_FLAGS -O3 -fno-math-errno -fno-trapping-math -funroll-loops -march=native)
    else()
        set(RELEASE_FLAGS -O3 -fno-math-errno -fno-trapping-math -funroll-loops)
    endif()
    set(DEBUG_FLAGS -O0 -g)
endif()

add_compile_options(
    "$<$<CONFIG:Release>:${RELEASE_FLAGS}>"
    "$<$<CONFIG:Debug>:${DEBUG_FLAGS}>"
)

# ── 线程库（Linux 需要 pthread） ─────────────────────────────────────────
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# ── std::stacktrace 运行时库探测 (GCC & Clang) ──────────────────────────
# GCC 14+ 和 Clang (使用 libstdc++) 都需要链接实验性库才能使用 std::stacktrace。
# GCC 使用 stdc++exp，Clang 可能需要 stdc++exp 或 stdc++_libbacktrace。
# 探测一次，成功后通过 nn_core INTERFACE 传播给所有目标。
# ⚠ 库头文件零 std::stacktrace 使用（全仓 grep 证实）——**本探测目前无消费者**，
#   保留仅为不改动既有链接口径（nn_core 仍 LINK stdc++exp）；后续清理时可整体
#   移除以放宽 GNU 顶层配置的 FATAL 条件。嵌入方失败仍降级为警告 + 留空。

set(NN_STACKTRACE_FATAL ${PROJECT_IS_TOP_LEVEL})
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # ── GCC 探测逻辑 ──────────────────────────────────────────────
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES stdc++exp)
    check_cxx_source_compiles("
        #include <stacktrace>
        int main() { return std::stacktrace::current().empty() ? 1 : 0; }
    " NN_HAS_STDCXXEXP)
    unset(CMAKE_REQUIRED_LIBRARIES)

    if(NN_HAS_STDCXXEXP)
        set(NN_STACKTRACE_LIB stdc++exp)
    else()
        set(CMAKE_REQUIRED_LIBRARIES stdc++_libbacktrace)
        check_cxx_source_compiles("
            #include <stacktrace>
            int main() { return std::stacktrace::current().empty() ? 1 : 0; }
        " NN_HAS_STDCXX_LIBBACKTRACE)
        unset(CMAKE_REQUIRED_LIBRARIES)
        if(NN_HAS_STDCXX_LIBBACKTRACE)
            set(NN_STACKTRACE_LIB stdc++_libbacktrace)
        elseif(NN_STACKTRACE_FATAL)
            message(FATAL_ERROR "std::stacktrace 需要 stdc++exp 或 stdc++_libbacktrace")
        else()
            message(WARNING "std::stacktrace 库未找到（嵌入模式降级；当前无消费者，见上方注释）")
            set(NN_STACKTRACE_LIB "")
        endif()
    endif()

elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # ── Clang 探测逻辑 ─────────────────────────────────────────────
    # Clang 可能链接 libstdc++ 或 libc++。我们通过尝试链接来探测。
    # 如果 Clang 使用 libc++ 且其版本尚不支持 stacktrace，则此处会失败。
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES stdc++exp)
    check_cxx_source_compiles("
        #include <stacktrace>
        int main() { return std::stacktrace::current().empty() ? 1 : 0; }
    " NN_CLANG_HAS_STDCXXEXP)

    if(NN_CLANG_HAS_STDCXXEXP)
        set(NN_STACKTRACE_LIB stdc++exp)
    else()
        # 回退尝试旧版 libbacktrace 库
        set(CMAKE_REQUIRED_LIBRARIES stdc++_libbacktrace)
        check_cxx_source_compiles("
            #include <stacktrace>
            int main() { return std::stacktrace::current().empty() ? 1 : 0; }
        " NN_CLANG_HAS_STDCXX_LIBBACKTRACE)
        unset(CMAKE_REQUIRED_LIBRARIES)
        if(NN_CLANG_HAS_STDCXX_LIBBACKTRACE)
            set(NN_STACKTRACE_LIB stdc++_libbacktrace)
        else()
            # Clang 可能在使用 libc++，其 stacktrace 支持可能不完整。
            message(WARNING "Clang 无法链接 std::stacktrace。如果使用 libc++，请确保版本 >= 18。CI 构建可能会失败。")
            set(NN_STACKTRACE_LIB "")
        endif()
    endif()
endif()

if(NN_STACKTRACE_LIB)
    message(STATUS "std::stacktrace link library: ${NN_STACKTRACE_LIB}")
else()
    message(STATUS "std::stacktrace link library: (none found,可能链接失败)")
endif()

# ── exSTL（扁平 submodule：错误处理 / 线程池 / 并行 / observer_ptr / env）────
# foundation 单一真源在 exstl/；engine 与主仓都只消费 exstl::exstl，
# 不再各自嵌套、不再在 abstraction 里存副本。
add_subdirectory(exstl)

# ── KVRecord（扁平 submodule：自描述键值记录 v1/v2）─────────────────────────
# 单一真源在 kvrec/；engine kernel_cache 与主仓数据集/模型头都只消费
# kvrec::kvrec。依赖 exstl（须先 add_subdirectory(exstl)）。
add_subdirectory(kvrec)

# ── 公共 INTERFACE 库：所有目标共享 include 目录和链接库 ──────────────
# 通过 INTERFACE 库消除 7 个目标的重复设置
add_library(nn_core INTERFACE)
# 引擎抽象层（submodule engine/abstraction，MIT）排在**主仓库 include 之前**：
# 主仓库已删除与抽象层重复的接口/值类型头（algebra_* / compute_engine /
# compute_tensor / expr_spec 等），同名头一律解析到抽象层 —— 与
# libnn-cpu.so / libnn-gpu.so（LGPL）按同一份头编译，跨界 ABI 一致。
# foundation（原 core_errors/assert/threadpool/parallel/observer_ptr/宏岛）
# 已迁 exstl submodule，经 exstl::exstl 传递 include。
# 纯接口头（expr_dsl / expr_fold / expr_registry / ternary_pack / int8_pack /
# kernel_cache）单一真源同样在抽象层 —— 消费方**只 include 抽象层头 + 主仓
# include/**，不再依赖 engine/engine/include（LGPL 实现目录，只留引擎实现头
# compute_cpu/gpu_engine / expr_emitter / expr_glsl_gen / backend/*，不进本列表）。
# 消费侧头（层/模型/训练/数据集/分词器/优化器）单一真源在主仓库 include/，
# 引擎测试也已改为引用该目录。
# KVRecord 已迁扁平 submodule kvrec/——闭包路径指向 kvrec/include/kvrec/。
target_include_directories(nn_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/abstraction/include/neuralnet.cpp>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/abstraction/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(nn_core INTERFACE exstl::exstl kvrec::kvrec Threads::Threads)
if(NN_STACKTRACE_LIB)
    target_link_libraries(nn_core INTERFACE ${NN_STACKTRACE_LIB})
endif()

# ── 诊断探针编译门（NN_ENABLE_PROBES，见下方 option；默认关）─────────────
# 定义放在 nn_core 的 **INTERFACE**：库头里的探针门（`nn_dbg_scan`、
# `NN_PREC_TRACE`、`env_flag` 等，core_config.hpp 的 NN_PROBES_ENABLED）在
# **所有 TU 上必须取值一致**，否则同一头文件两种语义（ODR 隐患）；随 nn_core
# 传播可同时覆盖库内目标、模块 BMI 与嵌入消费方。
if(NN_ENABLE_PROBES)
    target_compile_definitions(nn_core INTERFACE NN_ENABLE_PROBES=1)
endif()

# ── C++ 标准（消费方使用需求，实测于 CMake 4.3）─────────────────────────────
# Clang/GNU（GNU 前端）认识 cxx_std_26 → 传 -std=c++26；
# **MSVC cl 不认识 cxx_std_26**（实测报 "not known to CXX compiler"，其
# CMAKE_CXX23_STANDARD_COMPILE_OPTION 就映射为 /std:c++latest = C++26 预览
# 全开，与本文件顶部 MSVC 分支同策略）→ 降级请求 cxx_std_23；
# clang-cl 认识 cxx_std_26（映射 /std:c++latest）→ 走 26。
# 判据用「特征列表实测」而非 if(MSVC)，因为 MSVC 变量对 clang-cl 也为真。
if("cxx_std_26" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    target_compile_features(nn_core INTERFACE cxx_std_26)
elseif("cxx_std_23" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    target_compile_features(nn_core INTERFACE cxx_std_23)
endif()

# ── 消费门面目标：下游只写 target_link_libraries(app PRIVATE neuralnet::nn) ──
# 嵌入（add_subdirectory / FetchContent）用法：
#     add_subdirectory(3rd_party/neuralnet.cpp)
#     target_link_libraries(app PRIVATE neuralnet::nn)
#     #include <neuralnet.cpp/nn.hpp>
# 门面 = nn_core（include/标准/线程）+ **编译本库头文件所需**的选项（见下）
#      + **GPU 开启时**的附加项（在下方 `if(Vulkan_FOUND)` 块内补：
#      NN_HAS_VULKAN 宏 + engine 的 GPU 头目录 + Vulkan::Vulkan 链接）。
# ⚠ 刻意与 nn_core 分离的原因：下方这些「编译选项」只该给**真正的库使用者**
#   （库内目标已从本文件的目录级 add_compile_options 拿到，重复传递会让命令行
#   出现两份相同 flag）。
add_library(neuralnet_cpp INTERFACE)
target_link_libraries(neuralnet_cpp INTERFACE nn_core)

# ── 编译本库头文件所需的消费方选项（目录级 add_compile_options 传不过去）──
# 实测缺口：下游 Release 构建库头文件时出现 6 个 `-Wpass-failed` 警告
# （`#pragma clang loop` 向量化未达成），库内靠 -Wno-pass-failed 压住；
# 消费方一旦开 -Werror 就直接编译失败——必须随目标传播。
target_compile_options(neuralnet_cpp INTERFACE
    # Clang：库内同款（-fexperimental-library 与 -Wno-pass-failed 都在本文件
    # 顶部的 Clang 分支加给库内目标；作用域限定 CXX 避免影响消费方 C 代码）
    $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-fexperimental-library>
    $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-Wno-pass-failed>
    # MSVC：库头文件是 UTF-8 + 大量中文注释/字符串，不指定字符集时 cl 按
    # 系统 codepage 读 → C4819/C4828 甚至误解析；/utf-8 = source+execution
    # 都按 UTF-8（库内目录级选项**同款写法**，见上方公共标志处的 D8016 实测：
    # 目录级与接口级必须同用 /utf-8，混用分开的两个开关会让 cl 直接拒绝命令行）。
    # ⚠ 这同时要求消费方源码也是 UTF-8（现代工程默认如此）。
    # /Zc:preprocessor 必须随接口传出去（见上方公共标志处的实测说明：
    # 传统预处理器会让 EX_UNWRAP/EX_EXIT 的变参分发错位）。
    $<$<CXX_COMPILER_ID:MSVC>:/utf-8>
    $<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>
    # /bigobj 也随接口传：消费方在大 TU 里展开 nn.hpp 同样可能触发 C1128
    # （P1-5 实测 text_train.cpp；对 ABI 无影响）。
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)

add_library(neuralnet::nn ALIAS neuralnet_cpp)

# ── 头文件解析成本：由 C++ 模块（BMI）承担，本文件不接线 PCH ──────────────
# 库是 header-only，单个 TU 把 `nn.hpp` 拉起时要把全部 Layer/Loss/Optimizer/
# Engine 头（合计 ~7MB 文本）parse 一遍。本仓把 src/ 全量转为 C++ 模块
# （35 号 D8）：消费方经 `-fmodule-file` 从 BMI 取声明，不必重复 parse；
# 因此这里没有 PCH 目标属性，也没有 REUSE_FROM 或共享头目标。

# ── 按目标派生域模块集合（隔离性，2026-12 构建性能整改）───────────────────
# **唯一真源 = 源文件里的 `import nn.<域>;`**。旧口径是每个可执行目标一律
# `nn_use_modules(<target> ${NN_ALL_MODULES})` —— 结果 build.ninja 里**每一条**
# 编译边都把 13 个 PCM 全部列为真实依赖（不是 order-only），隔离性归零：
# 改任何一个域头 → 相关 PCM 重建 → 全部消费方 TU 失效 → 全部 exe 重链。
# 现在按目标实际 import 的域挂依赖，改 tokenizer 不再惊动 layer/模型侧。
# 递归沿**同目录的引号 include**（.cpp / .hpp / .h）走，深度上限 8、带 visited
# 去重：聚合型测试 wrapper 用 `#include "x.cpp"` 展平子用例（实测深度恰为 1），
# 测试 fixture 头（test_common*.hpp）自带 import，两者都必须计入。
# 找不到 import（异常形态）时保守回退到全域：宁可慢，也不能漏 PCM 依赖导致
# 消费方拿到旧实例化。
function(nn_source_modules out)
    set(_mods "")
    set(_queue "")
    foreach(_src IN LISTS ARGN)
        get_filename_component(_abs "${_src}" ABSOLUTE
            BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND _queue "${_abs}")
    endforeach()
    set(_visited "")
    set(_is_wrapper FALSE)
    list(LENGTH _queue _ql)
    set(_depth 0)
    while(_ql GREATER 0 AND _depth LESS 8)
        set(_next "")
        foreach(_f IN LISTS _queue)
            if(_f IN_LIST _visited)
                continue()
            endif()
            if(NOT EXISTS "${_f}")
                continue()
            endif()
            list(APPEND _visited "${_f}")
            file(READ "${_f}" _t)
            string(REGEX MATCHALL "import[ \t]+nn\\.[A-Za-z0-9_]+" _found "${_t}")
            foreach(_m IN LISTS _found)
                string(REGEX REPLACE "import[ \t]+nn\\." "" _name "${_m}")
                list(APPEND _mods "${_name}")
            endforeach()
            get_filename_component(_dir "${_f}" DIRECTORY)
            string(REGEX MATCHALL "#include[ \t]+\"[A-Za-z0-9_./+-]+\\.(cpp|hpp|h)\"" _incs "${_t}")
            foreach(_inc IN LISTS _incs)
                string(REGEX REPLACE "^#include[ \t]+\"" "" _n "${_inc}")
                string(REGEX REPLACE "\"$" "" _n "${_n}")
                if(_n MATCHES "\\.cpp$")
                    set(_is_wrapper TRUE)
                endif()
                if(EXISTS "${_dir}/${_n}")
                    list(APPEND _next "${_dir}/${_n}")
                endif()
            endforeach()
        endforeach()
        set(_queue "${_next}")
        list(LENGTH _queue _ql)
        math(EXPR _depth "${_depth} + 1")
    endwhile()
    # 聚合型 wrapper（`#include "子用例.cpp"` 展平）：显式回退全域。这类目标的子
    # 用例在历史上隐式依赖「公共头 import 全部 13 域」兜底，单看它们各自的 import
    # 列表推不出真实依赖面（实测 expr_cpu_test 因此缺 nn.cli/nn.train 的 dsl 导出）。
    # 与下面"找不到 import"同一口径：宁可慢，不能少依赖。
    if(_is_wrapper OR NOT _mods)
        set(_mods ${NN_ALL_MODULES})
    endif()
    if(_mods)
        list(REMOVE_DUPLICATES _mods)
    endif()
    set(${out} "${_mods}" PARENT_SCOPE)
endfunction()

# ── 便捷函数：统一添加可执行目标 ────────────────────────────────────────
function(nn_add_executable name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE nn_core)
    # GPU 块按这份名单统一挂 NN_HAS_VULKAN / Vulkan::Vulkan。名单与创建点
    # 同源，避免"测试目标只在 NN_ENABLE_TESTS=ON 时才进 GPU 名单"这类漏配：
    # 编译门是 NN_BUILD_APPS OR NN_ENABLE_TESTS（默认 Release 也会编出全部
    # 测试程序）。
    list(APPEND NN_EXECUTABLE_TARGETS ${name})
    set(NN_EXECUTABLE_TARGETS ${NN_EXECUTABLE_TARGETS} PARENT_SCOPE)
    # 单点接线：只挂该目标源文件真正 import 的域模块（见 nn_source_modules）。
    nn_source_modules(_nn_mods ${ARGN})
    if(_nn_mods)
        nn_use_modules(${name} ${_nn_mods})
    endif()
endfunction()

# ── 测试目标便捷函数：nn_add_test_target(<名字>) ─────────────────────────────
# 约定：源文件 = src/<名字>.cpp（与目标同名；#define main 聚合体 wrapper 同样
# 遵循）。一步完成两件事：nn_add_executable（链 nn_core + 全域模块 + 登记
# NN_EXECUTABLE_TARGETS）+ NN_TEST_TARGETS 收集（供输出目录统一设置与
# NN_ENABLE_TESTS 门的 ctest 注册使用）。**新增测试 = 一行**。
# ⚠ NN_EXECUTABLE_TARGETS / NN_TEST_TARGETS 是目录级名单：函数体内的
#   append 只写本地作用域，必须逐级 PARENT_SCOPE 上抛（与 nn_add_executable
#   自身的写回同一机制），漏一层 = 目标没进名单（链接/注册静默缺失）。
function(nn_add_test_target name)
    nn_add_executable(${name} src/${name}.cpp)
    set(NN_EXECUTABLE_TARGETS ${NN_EXECUTABLE_TARGETS} PARENT_SCOPE)
    list(APPEND NN_TEST_TARGETS ${name})
    set(NN_TEST_TARGETS ${NN_TEST_TARGETS} PARENT_SCOPE)
endfunction()

# ══════════════════════════════════════════════════════════════════════════
#  C++ 模块：粒度导入路径（P4 后 13 域：core/kvrecord/dataset/tokenizer +
#  expr/engine/layer/loss/opt/model/train/domain/cli）
# ══════════════════════════════════════════════════════════════════════════
# 形态 = 「薄接口」模块（research/modules-import-nn 实证，2026-11-01）：
#   全局模块片段文本包含域头文件（STL 与库声明留在全局模块，实体仍挂全局
#   模块 → 与 `#include` 消费方是**同一实体**，import 与 include 可混合链接，
#   无双轨 ODR 问题），`export module nn.<域>` 后经
#   `export namespace nn { using nn::X; ... }` 逐符号 re-export；
#   `export import nn.<依赖域>` 让消费方只 import 最顶域即可连带拿到依赖域
#   名字（C++ 模块的 import **不可传递**，必须显式 re-export）。
# 约束（实证，README §4）：
#   · 宏（EX_TRY / EX_UNWRAP / EX_ASSERT_* 等）**不可导出** → 消费者
#     `import nn.<域>` + 按需 `#include <exstl/error_macros.hpp>` 宏岛头；
#   · STL 留在全局片段 → 消费者自带用到的 STL 头。
# 构建 = 显式 BMI 自定义命令（clang --precompile）+ -fmodule-file 经
#   INTERFACE 目标传播，不开 CMake 模块扫描（见文件头注释的成本说明）。
# **无条件构建（P1/D2）**：不设开关——模块接线始终生效，不再按编译器裁剪。
#   两条实现路径按编译器分派（nn_add_module 内 if(MSVC)）：
#     · GNU 驱动 Clang：`--precompile` 产 .pcm + `-fmodule-file=` 引用，
#       这是本仓开发/CI 的承诺口径（Linux/Windows clang++）；
#     · cl.exe（MSVC）：`/interface` 产 .ifc + `/reference` 响应文件 + 模块
#       obj 参与链接。属于未列入 CI 的实验性形态，语义改动需自行实测。
#   其余编译器（GCC / clang-cl）没有 `--precompile`、也没有本条接线的验证，
#   配置期不拦截，构建会在首次预编译模块单元处失败。

# ── 各域头文件闭包（nn_add_module 的 DEPENDS；跨域头改动触发对应 BMI 重编）──
# 闭包 = 模块单元文本包含的全部 nn 头（含传递）。宁多勿少：多列只会偶发
# 重编，少列会在头改动后**静默用旧 BMI**（比编译慢更糟）。
# ⚠ foundation（原 core_errors/assert/threadpool/parallel/observer_ptr/宏岛）
#   已迁扁平 submodule exstl/——闭包路径指向 exstl/include/exstl/。
#   KVRecord 已迁扁平 submodule kvrec/——闭包路径指向 kvrec/include/kvrec/。
#   其余 abstraction 头仍在 engine/abstraction/include。
#   nn_add_module 会把 HEADERS 拼到 ${NN_LIB_SOURCE_DIR}/ 前 → 这里用相对路径。
set(NN_ABST_INC engine/abstraction/include/neuralnet.cpp)
set(NN_EXSTL_INC exstl/include/exstl)
set(NN_KVREC_INC kvrec/include/kvrec)
set(NN_MOD_CORE_HEADERS
    ${NN_EXSTL_INC}/assert.hpp
    ${NN_EXSTL_INC}/observer_ptr.hpp
    ${NN_ABST_INC}/core_config.hpp
    ${NN_ABST_INC}/core_env.hpp
    ${NN_EXSTL_INC}/errors.hpp
    include/neuralnet.cpp/core_file.hpp
    ${NN_EXSTL_INC}/parallel.hpp
    include/neuralnet.cpp/core_sha256.hpp
    ${NN_EXSTL_INC}/threadpool.hpp
    ${NN_ABST_INC}/precision.hpp
    ${NN_EXSTL_INC}/error_macros.hpp
    ${NN_EXSTL_INC}/env.hpp)
# kvrecord 闭包 = 自身 + core（kvrecord.hpp → exstl errors）
set(NN_MOD_KVRECORD_HEADERS
    ${NN_KVREC_INC}/kvrecord.hpp
    ${NN_MOD_CORE_HEADERS})
# dataset 闭包 = dataset/dataset_format + kvrecord + core_file/core_sha256/errors
#   （dataset 不依赖 threadpool/parallel/config/precision/assert，无需全 core）
set(NN_MOD_DATASET_HEADERS
    include/neuralnet.cpp/dataset.hpp
    include/neuralnet.cpp/dataset_format.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    ${NN_EXSTL_INC}/errors.hpp
    ${NN_EXSTL_INC}/error_macros.hpp
    include/neuralnet.cpp/core_file.hpp
    include/neuralnet.cpp/core_sha256.hpp)
# tokenizer 闭包 = 4 分词器头 + base 的传递（errors/parallel/
#   threadpool/dataset_format → core_config/precision/assert/kvrecord）
set(NN_MOD_TOKENIZER_HEADERS
    include/neuralnet.cpp/domain_tokenizer.hpp
    include/neuralnet.cpp/domain_tokenizer_base.hpp
    include/neuralnet.cpp/domain_tokenizer_bpe.hpp
    include/neuralnet.cpp/domain_tokenizer_charbpe.hpp
    ${NN_EXSTL_INC}/errors.hpp
    ${NN_EXSTL_INC}/error_macros.hpp
    ${NN_EXSTL_INC}/parallel.hpp
    ${NN_EXSTL_INC}/threadpool.hpp
    ${NN_ABST_INC}/core_config.hpp
    ${NN_EXSTL_INC}/assert.hpp
    ${NN_ABST_INC}/precision.hpp
    include/neuralnet.cpp/dataset_format.hpp
    ${NN_KVREC_INC}/kvrecord.hpp)

# ── P4 新域闭包（35 号）：跨域头改动触发对应 BMI 重编；宁多勿少 ──────────
# 各域间接引用相同的引擎接口，不能只刷新 nn.engine 的内联定义。
# Clang 另用实际依赖文件补齐传递包含，显式依赖同时覆盖 IFC 构建。
set(NN_MOD_COMPUTE_HEADERS
    ${NN_ABST_INC}/compute_engine.hpp
    ${NN_ABST_INC}/compute_tensor.hpp
    ${NN_ABST_INC}/core_profile.hpp
    ${NN_ABST_INC}/step_trace.hpp)
set(NN_MOD_EXPR_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    engine/abstraction/include/neuralnet.cpp/algebra_matrix.hpp
    engine/abstraction/include/neuralnet.cpp/algebra_ops.hpp
    engine/abstraction/include/neuralnet.cpp/algebra_span.hpp
    engine/abstraction/include/neuralnet.cpp/backend/compute_gpu_storage.hpp
    exstl/include/exstl/assert.hpp
    engine/abstraction/include/neuralnet.cpp/core_config.hpp
    engine/abstraction/include/neuralnet.cpp/core_domain.hpp
    exstl/include/exstl/errors.hpp
    exstl/include/exstl/parallel.hpp
    exstl/include/exstl/threadpool.hpp
    engine/abstraction/include/neuralnet.cpp/expr_dsl.hpp
    engine/abstraction/include/neuralnet.cpp/expr_fold.hpp
    engine/abstraction/include/neuralnet.cpp/expr_graph.hpp
    engine/abstraction/include/neuralnet.cpp/expr_op_table.hpp
    engine/abstraction/include/neuralnet.cpp/expr_opt.hpp
    engine/abstraction/include/neuralnet.cpp/expr_registry.hpp
    engine/abstraction/include/neuralnet.cpp/expr_spec.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/tensor_schema.hpp
)
set(NN_MOD_ENGINE_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    engine/abstraction/include/neuralnet.cpp/algebra_matrix.hpp
    engine/abstraction/include/neuralnet.cpp/algebra_ops.hpp
    engine/abstraction/include/neuralnet.cpp/algebra_span.hpp
    engine/abstraction/include/neuralnet.cpp/backend/compute_gpu_storage.hpp
    exstl/include/exstl/assert.hpp
    engine/abstraction/include/neuralnet.cpp/core_config.hpp
    engine/abstraction/include/neuralnet.cpp/core_domain.hpp
    engine/abstraction/include/neuralnet.cpp/core_env.hpp
    exstl/include/exstl/errors.hpp
    exstl/include/exstl/observer_ptr.hpp
    exstl/include/exstl/parallel.hpp
    exstl/include/exstl/threadpool.hpp
    engine/abstraction/include/neuralnet.cpp/expr_graph.hpp
    engine/abstraction/include/neuralnet.cpp/expr_op_table.hpp
    engine/abstraction/include/neuralnet.cpp/expr_opt.hpp
    engine/abstraction/include/neuralnet.cpp/expr_spec.hpp
    engine/abstraction/include/neuralnet.cpp/int8_pack.hpp
    engine/abstraction/include/neuralnet.cpp/kernel_cache.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    engine/abstraction/include/neuralnet.cpp/ternary_pack.hpp
    exstl/include/exstl/error_macros.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
)
set(NN_MOD_LAYER_HEADERS
    ${NN_ABST_INC}/program_inputs.hpp
    ${NN_MOD_COMPUTE_HEADERS}
    exstl/include/exstl/assert.hpp
    exstl/include/exstl/errors.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/compute_layer.hpp
    include/neuralnet.cpp/context_attention.hpp
    include/neuralnet.cpp/compute_layer_attention.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/compute_layer_bitlinear.hpp
    include/neuralnet.cpp/compute_layer_bundle.hpp
    include/neuralnet.cpp/compute_layer_conv.hpp
    include/neuralnet.cpp/compute_layer_embedding.hpp
    include/neuralnet.cpp/compute_layer_feedforward.hpp
    include/neuralnet.cpp/compute_layer_gpt.hpp
    include/neuralnet.cpp/compute_layer_mlp.hpp
    include/neuralnet.cpp/compute_layer_rla.hpp
    include/neuralnet.cpp/tensor_math.hpp
    include/neuralnet.cpp/compute_layer_softmax.hpp
    include/neuralnet.cpp/compute_layer_transformer.hpp
    include/neuralnet.cpp/compute_position_encoding.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/tensor_schema.hpp
)
set(NN_MOD_LOSS_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    exstl/include/exstl/assert.hpp
    exstl/include/exstl/errors.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/tensor_math.hpp
    include/neuralnet.cpp/tensor_tape.hpp
    include/neuralnet.cpp/compute_loss.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/tensor_schema.hpp
)
set(NN_MOD_OPT_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    exstl/include/exstl/assert.hpp
    engine/abstraction/include/neuralnet.cpp/core_config.hpp
    exstl/include/exstl/errors.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/compute_optimizer.hpp
    include/neuralnet.cpp/lr_scheduler.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/tensor_schema.hpp
)
set(NN_MOD_MODEL_HEADERS
    ${NN_ABST_INC}/model_program.hpp
    include/neuralnet.cpp/training_program.hpp
    include/neuralnet.cpp/update_program.hpp
    include/neuralnet.cpp/compute_loss.hpp
    ${NN_MOD_COMPUTE_HEADERS}
    exstl/include/exstl/assert.hpp
    engine/abstraction/include/neuralnet.cpp/core_config.hpp
    exstl/include/exstl/errors.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/compute_layer.hpp
    include/neuralnet.cpp/context_attention.hpp
    include/neuralnet.cpp/compute_layer_attention.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/compute_layer_bitlinear.hpp
    include/neuralnet.cpp/compute_layer_bundle.hpp
    include/neuralnet.cpp/compute_layer_conv.hpp
    include/neuralnet.cpp/compute_layer_embedding.hpp
    include/neuralnet.cpp/compute_layer_feedforward.hpp
    include/neuralnet.cpp/compute_layer_gpt.hpp
    include/neuralnet.cpp/compute_layer_mlp.hpp
    include/neuralnet.cpp/compute_layer_rla.hpp
    include/neuralnet.cpp/tensor_math.hpp
    include/neuralnet.cpp/compute_layer_softmax.hpp
    include/neuralnet.cpp/compute_layer_transformer.hpp
    include/neuralnet.cpp/compute_optimizer.hpp
    include/neuralnet.cpp/compute_position_encoding.hpp
    include/neuralnet.cpp/core_file.hpp
    include/neuralnet.cpp/core_sha256.hpp
    include/neuralnet.cpp/model_container.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_serialization.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/tensor_schema.hpp
    include/neuralnet.cpp/train_state.hpp
    include/neuralnet.cpp/training_group_session.hpp
    include/neuralnet.cpp/training_session.hpp
)
set(NN_MOD_TRAIN_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    exstl/include/exstl/assert.hpp
    engine/abstraction/include/neuralnet.cpp/core_config.hpp
    exstl/include/exstl/errors.hpp
    exstl/include/exstl/parallel.hpp
    exstl/include/exstl/threadpool.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/batch_source.hpp
    include/neuralnet.cpp/compute_layer.hpp
    include/neuralnet.cpp/context_attention.hpp
    include/neuralnet.cpp/compute_layer_attention.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/compute_layer_bitlinear.hpp
    include/neuralnet.cpp/compute_layer_bundle.hpp
    include/neuralnet.cpp/compute_layer_conv.hpp
    include/neuralnet.cpp/compute_layer_embedding.hpp
    include/neuralnet.cpp/compute_layer_feedforward.hpp
    include/neuralnet.cpp/compute_layer_gpt.hpp
    include/neuralnet.cpp/compute_layer_mlp.hpp
    include/neuralnet.cpp/compute_layer_rla.hpp
    include/neuralnet.cpp/tensor_math.hpp
    include/neuralnet.cpp/compute_layer_softmax.hpp
    include/neuralnet.cpp/compute_layer_transformer.hpp
    include/neuralnet.cpp/compute_loss.hpp
    include/neuralnet.cpp/compute_optimizer.hpp
    include/neuralnet.cpp/compute_position_encoding.hpp
    include/neuralnet.cpp/core_file.hpp
    include/neuralnet.cpp/core_sha256.hpp
    include/neuralnet.cpp/dataset.hpp
    include/neuralnet.cpp/dataset_format.hpp
    include/neuralnet.cpp/dataset_samples.hpp
    include/neuralnet.cpp/domain_tokenizer.hpp
    include/neuralnet.cpp/domain_tokenizer_base.hpp
    include/neuralnet.cpp/domain_tokenizer_bpe.hpp
    include/neuralnet.cpp/domain_tokenizer_charbpe.hpp
    include/neuralnet.cpp/lr_scheduler.hpp
    include/neuralnet.cpp/model_container.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_serialization.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/rl_experience.hpp
    include/neuralnet.cpp/rl_pipeline.hpp
    include/neuralnet.cpp/rl_policy.hpp
    include/neuralnet.cpp/run_driver.hpp
    include/neuralnet.cpp/tensor_schema.hpp
    include/neuralnet.cpp/text_train_config.hpp
    include/neuralnet.cpp/text_trainer.hpp
    include/neuralnet.cpp/train_state.hpp
    include/neuralnet.cpp/training_session.hpp
)
set(NN_MOD_DOMAIN_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    exstl/include/exstl/assert.hpp
    exstl/include/exstl/errors.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/compute_layer.hpp
    include/neuralnet.cpp/context_attention.hpp
    include/neuralnet.cpp/compute_layer_attention.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/compute_layer_bitlinear.hpp
    include/neuralnet.cpp/compute_layer_bundle.hpp
    include/neuralnet.cpp/compute_layer_conv.hpp
    include/neuralnet.cpp/compute_layer_embedding.hpp
    include/neuralnet.cpp/compute_layer_feedforward.hpp
    include/neuralnet.cpp/compute_layer_gpt.hpp
    include/neuralnet.cpp/compute_layer_mlp.hpp
    include/neuralnet.cpp/compute_layer_rla.hpp
    include/neuralnet.cpp/tensor_math.hpp
    include/neuralnet.cpp/compute_layer_softmax.hpp
    include/neuralnet.cpp/compute_layer_transformer.hpp
    include/neuralnet.cpp/compute_position_encoding.hpp
    include/neuralnet.cpp/domain_cnn.hpp
    include/neuralnet.cpp/domain_gpt.hpp
    include/neuralnet.cpp/domain_mnist.hpp
    include/neuralnet.cpp/domain_rla.hpp
    include/neuralnet.cpp/model_container.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/tensor_schema.hpp
)
set(NN_MOD_CLI_HEADERS
    ${NN_MOD_COMPUTE_HEADERS}
    engine/abstraction/include/neuralnet.cpp/algebra_matrix.hpp
    engine/abstraction/include/neuralnet.cpp/algebra_ops.hpp
    engine/abstraction/include/neuralnet.cpp/algebra_span.hpp
    engine/abstraction/include/neuralnet.cpp/backend/compute_gpu_storage.hpp
    exstl/include/exstl/assert.hpp
    engine/abstraction/include/neuralnet.cpp/core_config.hpp
    engine/abstraction/include/neuralnet.cpp/core_domain.hpp
    engine/abstraction/include/neuralnet.cpp/core_env.hpp
    exstl/include/exstl/errors.hpp
    exstl/include/exstl/parallel.hpp
    exstl/include/exstl/threadpool.hpp
    engine/abstraction/include/neuralnet.cpp/expr_graph.hpp
    engine/abstraction/include/neuralnet.cpp/expr_op_table.hpp
    engine/abstraction/include/neuralnet.cpp/expr_opt.hpp
    engine/abstraction/include/neuralnet.cpp/expr_spec.hpp
    engine/abstraction/include/neuralnet.cpp/precision.hpp
    exstl/include/exstl/error_macros.hpp
    include/neuralnet.cpp/batch_source.hpp
    include/neuralnet.cpp/cli/cli_engine_factory.hpp
    include/neuralnet.cpp/cli/cli_gpu_option.hpp
    include/neuralnet.cpp/cli/cli_help.hpp
    include/neuralnet.cpp/cli/cli_jit_warmup.hpp
    include/neuralnet.cpp/cli/cli_lr_scheduler.hpp
    include/neuralnet.cpp/cli/cli_mnist_io.hpp
    include/neuralnet.cpp/cli/cli_precision.hpp
    include/neuralnet.cpp/cli/cli_precision_warning.hpp
    include/neuralnet.cpp/cli/cli_train_common.hpp
    include/neuralnet.cpp/cli/text_train_checkpoint.hpp
    include/neuralnet.cpp/cli/text_train_config.hpp
    include/neuralnet.cpp/cli/text_train_loop.hpp
    include/neuralnet.cpp/cli/text_train_recovery.hpp
    include/neuralnet.cpp/compute_layer.hpp
    include/neuralnet.cpp/context_attention.hpp
    include/neuralnet.cpp/compute_layer_attention.hpp
    include/neuralnet.cpp/compute_layer_base.hpp
    include/neuralnet.cpp/compute_layer_bitlinear.hpp
    include/neuralnet.cpp/compute_layer_bundle.hpp
    include/neuralnet.cpp/compute_layer_conv.hpp
    include/neuralnet.cpp/compute_layer_embedding.hpp
    include/neuralnet.cpp/compute_layer_feedforward.hpp
    include/neuralnet.cpp/compute_layer_gpt.hpp
    include/neuralnet.cpp/compute_layer_mlp.hpp
    include/neuralnet.cpp/compute_layer_rla.hpp
    include/neuralnet.cpp/tensor_math.hpp
    include/neuralnet.cpp/compute_layer_softmax.hpp
    include/neuralnet.cpp/compute_layer_transformer.hpp
    include/neuralnet.cpp/compute_loss.hpp
    include/neuralnet.cpp/compute_optimizer.hpp
    include/neuralnet.cpp/compute_position_encoding.hpp
    include/neuralnet.cpp/core_file.hpp
    include/neuralnet.cpp/core_sha256.hpp
    include/neuralnet.cpp/dataset.hpp
    include/neuralnet.cpp/dataset_format.hpp
    include/neuralnet.cpp/dataset_samples.hpp
    include/neuralnet.cpp/domain_cnn.hpp
    include/neuralnet.cpp/domain_gpt.hpp
    include/neuralnet.cpp/domain_mnist.hpp
    include/neuralnet.cpp/domain_rla.hpp
    include/neuralnet.cpp/domain_tokenizer.hpp
    include/neuralnet.cpp/domain_tokenizer_base.hpp
    include/neuralnet.cpp/domain_tokenizer_bpe.hpp
    include/neuralnet.cpp/domain_tokenizer_charbpe.hpp
    include/neuralnet.cpp/lr_scheduler.hpp
    include/neuralnet.cpp/model_container.hpp
    ${NN_KVREC_INC}/kvrecord.hpp
    include/neuralnet.cpp/model_serialization.hpp
    include/neuralnet.cpp/model_spec.hpp
    include/neuralnet.cpp/named_tensor_set.hpp
    include/neuralnet.cpp/run_driver.hpp
    include/neuralnet.cpp/tensor_schema.hpp
    include/neuralnet.cpp/text_train_config.hpp
    include/neuralnet.cpp/text_trainer.hpp
    include/neuralnet.cpp/train_state.hpp
    include/neuralnet.cpp/training_session.hpp
)

# ── 模块构建辅助函数（BMI 路径 / 引用旗标 / CRT 镜像 / 旗标总装）────────────
# nn_bmi_path / nn_module_ref / nn_bmi_crt_flags / nn_bmi_compile_flags。
# 把 nn_add_module 里按编译器×配置分派的旗标组装拆出来单独成函数：
# 路径与引用旗标只允许从这里构造（多处字面量 = 漂移风险），CRT 镜像是
# 最容易漏项的分支（漏一项 = 链接期/导入期才炸），总装函数持有完整清单。

# BMI 产物绝对路径 = nn.<mod>.${NN_BMI_EXT} 的唯一构造点：自定义命令的
# OUTPUT/DEPS、引用旗标、消费方 INTERFACE、nn_use_modules 的 OBJECT_DEPENDS
# 全部经此取值。
function(nn_bmi_path out_var mod)
    set(${out_var} "${NN_LIB_BINARY_DIR}/modules/nn.${mod}.${NN_BMI_EXT}"
        PARENT_SCOPE)
endfunction()

# 引用单个模块 BMI 的命令行旗标（BMI 自定义命令的 DEPS 段与 clang 消费方
# INTERFACE 共用同一形态）。MSVC 消费方不走此函数的形态——它经 rsp 见
# nn_add_module 的 MSVC 分支注释——但 BMI 命令行内仍需逐模块 /reference。
function(nn_module_ref out_var mod)
    nn_bmi_path(_bmi ${mod})
    if(MSVC)
        set(${out_var} "/reference nn.${mod}=${_bmi}" PARENT_SCOPE)
    else()
        set(${out_var} "-fmodule-file=nn.${mod}=${_bmi}" PARENT_SCOPE)
    endif()
endfunction()

# CRT 镜像旗标：自定义命令不继承目录级 add_compile_definitions 与 CMake
# 运行库机制，须按编译器显式重放，且必须与消费方**逐项同值**——
#   · cl：-MD[d]/-MT[d]（IFC 记录 RuntimeLibrary，缺失 = 导入不一致）+
#     _CRT_SECURE_NO_WARNINGS（WIN32 目录级 add_compile_definitions 的重放）。
#   · Windows + clang（GNU 驱动）：-D_DLL -D_MT + --dependent-lib=msvcrt[d]。
#     缺失的后果按配置分野：Release = 链接期 RuntimeLibrary mismatch
#     （40HX 实测）；Debug = 消费方 _DEBUG 决定 IDL=2 而 PCM 记 0 → 同一
#     obj 内 /failifmismatch 链接失败（c11-debug 树实测，2026-11-11）。
function(nn_bmi_crt_flags out_var)
    set(_flags "")
    if(MSVC)
        list(APPEND _flags -D_CRT_SECURE_NO_WARNINGS)
        if(CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "Static")
            if(NN_IS_DEBUG)
                list(APPEND _flags "-MTd")
            else()
                list(APPEND _flags "-MT")
            endif()
        elseif(NN_IS_DEBUG)
            list(APPEND _flags "-MDd")
        else()
            list(APPEND _flags "-MD")
        endif()
    elseif(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        list(APPEND _flags -D_DLL -D_MT)
        if(NN_IS_DEBUG)
            list(APPEND _flags -D_DEBUG -Xclang --dependent-lib=msvcrtd)
        else()
            list(APPEND _flags -Xclang --dependent-lib=msvcrt)
        endif()
    endif()
    set(${out_var} "${_flags}" PARENT_SCOPE)
endfunction()

# ── BMI 编译旗标总装：镜像消费方编译命令行的每一段 ─────────────────────────
# 目录级 add_compile_options 不作用于自定义命令，须在此显式重放消费方
# 命令行的每一段；任何缺项都会让 PCM 加载报 configuration mismatch：
#   ① 调用方/工具链全局 flags（NDK --target=、-stdlib= 等）
#   ② 构建类型 flags（CMAKE_CXX_FLAGS_<CONFIG>：Release -O3 -DNDEBUG / Debug -g）
#   ③ 公共选项单一真源（-fno-exceptions/-W*/-flto=thin/-fexperimental-library…）
#   ④ 优化档（DEBUG/RELEASE_FLAGS，与消费方目录级 genex 同值）+ 方言标准
#   ⑤ CRT 镜像（nn_bmi_crt_flags，按编译器×配置分派）
#   ⑥ Threads::Threads 的 INTERFACE_COMPILE_OPTIONS 原样镜像（消费方经
#      nn_core 拿到的就是这份；NDK 等环境为 -pthread，glibc≥2.34 为空——
#      判据直接取目标属性，与消费方严格同源）
#   ⑦ 探针门 + GPU 引擎宏（nn_gpu 在 add_subdirectory(engine) 才创建，
#      晚于模块注册 → 用生成期求值的 TARGET_EXISTS 规避顺序问题）
#   ⑧ include 路径 = nn_core 的 5 条，顺序亦一致
# 刻意不加任何模块消费宏（宏开关已随 P1 删除；任何头都不读它，见 D2 注）。
function(nn_bmi_compile_flags out_var)
    set(_flags "")
    separate_arguments(_user_flags UNIX_COMMAND "${CMAKE_CXX_FLAGS}")
    list(APPEND _flags ${_user_flags})
    if(CMAKE_BUILD_TYPE)
        # cache 变量名是大写（CMAKE_CXX_FLAGS_RELEASE），直接嵌套
        # ${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}} 会拼出 CMAKE_CXX_FLAGS_Release → 空。
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _cfg_type)
        separate_arguments(_cfg_flags UNIX_COMMAND
            "${CMAKE_CXX_FLAGS_${_cfg_type}}")
        list(APPEND _flags ${_cfg_flags})
        unset(_cfg_type)
    endif()
    list(APPEND _flags ${NN_COMMON_COMPILE_OPTIONS})
    if(NN_IS_DEBUG)
        list(APPEND _flags ${DEBUG_FLAGS})
    else()
        list(APPEND _flags ${RELEASE_FLAGS})
    endif()
    if(MSVC)
        # cl 不认 clang 形 -std=c++23（D9002）；方言用与消费方同值的
        # -std:c++latest（cl 接受 -std: 别名；消费方另有一份目录级
        # /std:c++latest，同值重复无害，IFC 记录的是解析后的方言值）。
        list(APPEND _flags "-std:c++latest")
    else()
        list(APPEND _flags "-std=c++${CMAKE_CXX_STANDARD}")
    endif()
    nn_bmi_crt_flags(_crt_flags)
    list(APPEND _flags ${_crt_flags})
    get_target_property(_thread_opts Threads::Threads INTERFACE_COMPILE_OPTIONS)
    if(_thread_opts)
        list(APPEND _flags ${_thread_opts})
    endif()
    if(NN_ENABLE_PROBES)
        list(APPEND _flags -DNN_ENABLE_PROBES=1)
    endif()
    list(APPEND _flags "$<$<TARGET_EXISTS:nn_gpu>:-DNN_GPU_ENGINE=1>")
    list(APPEND _flags
        -I "${NN_LIB_SOURCE_DIR}/exstl/include"
        -I "${NN_LIB_SOURCE_DIR}/kvrec/include"
        -I "${NN_LIB_SOURCE_DIR}/engine/abstraction/include/neuralnet.cpp"
        -I "${NN_LIB_SOURCE_DIR}/engine/abstraction/include"
        -I "${NN_LIB_SOURCE_DIR}/include")
    set(${out_var} "${_flags}" PARENT_SCOPE)
endfunction()

# ── 模块注册：nn_add_module(<短名> <模块源> DEPS <依赖短名...> HEADERS <闭包头...>) ──
# 短名 = "core" / "kvrecord" / "dataset" / "tokenizer"；C++ 模块全名 = nn.<短名>。
# 产出：
#   · <build>/modules/nn.<短名>.${NN_BMI_EXT} —— BMI（自定义命令，DEPENDS
#     头闭包 + 依赖 BMI）；路径统一走 nn_bmi_path
#   · nn_mod_<短名>（INTERFACE）—— 消费方 target_link_libraries 即得
#     引用旗标（依赖域的标志经 INTERFACE 传递）
#   · nn_<短名>_bmi（custom target）—— BMI 产物聚合，nn_use_modules 挂到消费方
# 旗标组装（镜像消费方命令行的完整清单）在 nn_bmi_compile_flags。
function(nn_add_module modname source)
    cmake_parse_arguments(NNM "" "" "DEPS;HEADERS" ${ARGN})
    set(_cpp "nn.${modname}")
    nn_bmi_path(_bmi ${modname})
    nn_bmi_compile_flags(_flags)
    set(_file_deps "")
    foreach(d IN LISTS NNM_DEPS)
        nn_module_ref(_ref ${d})
        list(APPEND _flags ${_ref})
        nn_bmi_path(_dep_bmi ${d})
        list(APPEND _file_deps "${_dep_bmi}")
    endforeach()
    foreach(h IN LISTS NNM_HEADERS)
        list(APPEND _file_deps "${NN_LIB_SOURCE_DIR}/${h}")
    endforeach()
    if(MSVC)
        # cl 无 --precompile：/interface 同时产 IFC + obj。IFC 文件名取源文件名
        # （nn.core.cpp → nn.core.ifc，实测 /Fo 只挪 obj、IFC 恒落命令工作目录）
        # ⇒ WORKING_DIRECTORY 钉到 modules/，使产物与 OUTPUT 对齐。
        # ⚠ obj 必须进 OUTPUT 并链给消费方：模块 TU 的 GMF 附件实体（const/非
        # inline 变量等）**只在模块 obj 里有定义**，消费方 import 后按外链引用 ——
        # 不链 = 全量 LNK2019（实测 nn::prof::g_enabled / g_trace_path /
        # __tlregdtor，63 个 exe 链接同挂）。clang 的 --precompile 只产 BMI、
        # 消费方自行实例化，故 clang 分支无此义务。
        set(_bmi_obj "${NN_LIB_BINARY_DIR}/modules/${_cpp}.obj")
        add_custom_command(
            OUTPUT ${_bmi} ${_bmi_obj}
            COMMAND ${CMAKE_CXX_COMPILER} ${_flags} /interface /c
                    /Fo${_bmi_obj}
                    ${NN_LIB_SOURCE_DIR}/${source}
            WORKING_DIRECTORY ${NN_LIB_BINARY_DIR}/modules
            DEPENDS ${NN_LIB_SOURCE_DIR}/${source} ${_file_deps}
            COMMENT "[exstl] module IFC: ${_cpp}"
            VERBATIM
        )
    else()
        add_custom_command(
            OUTPUT ${_bmi}
            COMMAND ${CMAKE_CXX_COMPILER} ${_flags} --precompile
                    -MD -MF "${_bmi}.d" -MT "${_bmi}"
                    -o ${_bmi} -x c++-module ${NN_LIB_SOURCE_DIR}/${source}
            DEPFILE "${_bmi}.d"
            DEPENDS ${NN_LIB_SOURCE_DIR}/${source} ${_file_deps}
            COMMENT "[exstl] module BMI: ${_cpp}"
            VERBATIM
        )
    endif()
    add_library(nn_mod_${modname} INTERFACE)
    if(MSVC)
        # /reference 统一走**响应文件**（@nn-ifc-refs.rsp）：朴素写法两条都被
        # CMake 的重复编译选项去重击穿——① 合成单串 "/reference nn.core=…"
        # = 单 argv，cl 不在空格处拆分 ⇒ C2230；② 拆成两个 argv 后，13 个
        # 字面相同的 "/reference" 被去重合并成 1 个，后 12 条 name=path 沦为
        # 裸参数（tiny CMake 工程复现）。rsp 内部是规范的两 argv 形态；接口侧
        # 只留唯一 @token，去重恰好是我们要的。
        target_compile_options(nn_mod_${modname} INTERFACE
            "@${NN_LIB_BINARY_DIR}/modules/nn-ifc-refs.rsp")
        set_property(GLOBAL APPEND PROPERTY NN_IFC_REF_LINES
            "/reference ${_cpp}=\"${_bmi}\"")
        # 模块 obj 参与链接（见自定义命令处注释：GMF 附件实体的唯一定义所在；
        # 缺它 = 全量 LNK2019：g_enabled / KVREC_VERSION_KEY / tl_worker_index …）
        target_link_libraries(nn_mod_${modname} INTERFACE "${_bmi_obj}")
    else()
        nn_module_ref(_self_ref ${modname})
        target_compile_options(nn_mod_${modname} INTERFACE "${_self_ref}")
    endif()
    foreach(d IN LISTS NNM_DEPS)
        target_link_libraries(nn_mod_${modname} INTERFACE nn_mod_${d})
    endforeach()
    target_link_libraries(nn_mod_${modname} INTERFACE nn_core)
    # BMI 产物挂到消费方的编译边：INTERFACE 目标的依赖会传递到消费方
    #（与 compile_gpu_shaders 同机制，见 GPU 块注释），nn_use_modules 另加
    # 一层显式 add_dependencies 兜底。
    add_custom_target(nn_${modname}_bmi DEPENDS ${_bmi})
    add_dependencies(nn_mod_${modname} nn_${modname}_bmi)
endfunction()

# ── 消费方接入：nn_use_modules(<目标> <模块...>) ──────────────────────────
# 链接模块 INTERFACE（-fmodule-file 链）：消费方经 BMI 取声明，与 import 的
# 域模块保持同一套符号绑定。
function(nn_use_modules target)
    foreach(m IN LISTS ARGN)
        if(TARGET nn_mod_${m})
            target_link_libraries(${target} PRIVATE nn_mod_${m})
            add_dependencies(${target} nn_${m}_bmi)
            # ── BMI 必须是消费方 TU 的**真实编译依赖**（P6 修复，2026-11-06）─
            # add_dependencies 在 ninja 里是 order-only（| 前缀）：BMI mtime 变
            # 不触发 TU 重编，且 clang 的 -MD depfile **不记录** -fmodule-file
            # 的 pcm（实测 .ninja_deps 无 pcm 条目）→ 改域头（inline 实现）
            # 只重编 BMI，import 它的消费方 .o 保留旧实例化 = 陈旧代码。
            # OBJECT_DEPENDS 是 build 边的真实依赖（必须显式补，只有
            # add_dependencies 时会静默用旧 .o）。代价 = 改公共头时
            # 消费方全量真实重编（正确行为，35 §2.4 口径预期）。
            get_target_property(_mod_srcs ${target} SOURCES)
            if(_mod_srcs)
                nn_bmi_path(_m_bmi ${m})
                foreach(s IN LISTS _mod_srcs)
                    # OBJECT_DEPENDS 路径按绝对路径解析（相对路径以构建目录为基）
                    get_filename_component(_s_abs "${s}" ABSOLUTE
                        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
                    set_property(SOURCE ${_s_abs} APPEND PROPERTY
                        OBJECT_DEPENDS "${_m_bmi}")
                endforeach()
            endif()
        endif()
    endforeach()
    # ── 模块消费方必须绕开编译 launcher（ccache/sccache）────────────────
    # 根因（ccache 4.13 手册明言 "does currently not support standard C++
    # modules"）：ccache 的 key 不含 -fmodule-file 的 BMI 内容——direct 模式
    # 的 depfile 只记录**文本包含**的头，import 进来的头（公共头改 inline、
    # 改实现）完全不可见。于是"BMI 重编 + 消费方源码没动"时 ccache 会吐出
    # **inline 语义改动前的旧 .o**（实测：text_train.cpp 的
    # parse_text_train_args 加 inline 后，dev 目录链出 undefined symbol、
    # 绕过 ccache 手工编译即正常）。禁用后正确性由 ninja 依赖（源 + BMI
    # mtime + depfile）保证；命中率损失可忽略——BMI 变化与文本头变化强相关，
    # 两种口径下消费方本来都会真实重编。
    set_property(TARGET ${target} PROPERTY RULE_LAUNCH_COMPILE "")
endfunction()

# ── 门禁：src/ 全量 import 化后不得残留文本 include 库头（P6-2，35 号）────
# src/*.cpp（含测试聚合体）一律经 `import nn.*` 取声明（P5/D8）；残留
# `#include <neuralnet.cpp/…>` 会绕过模块边界（GMF 文本包含 + import 同实体
# 的 ODR 隐患），且自 D8 起已无任何必要。合法例外：`<exstl/error_macros.hpp>`
#（宏岛头，宏不可导出）、`<kvrec/kvrecord.hpp>`（独立库头，可直接 include）
# 与 STL）。
if(NN_BUILD_APPS OR NN_ENABLE_TESTS)
    file(GLOB _nn_src_files CONFIGURE_DEPENDS src/*.cpp)
    foreach(_f IN LISTS _nn_src_files)
        file(READ "${_f}" _nn_src_content)
        if(_nn_src_content MATCHES "#include <neuralnet\\.cpp/")
            message(FATAL_ERROR
                "[nn-gate] ${_f} 残留文本 include 库头：src/ 已全量 import 化"
                "（35 号 D8，P5），请改用 `import nn.*`（合法 include 仅"
                " `<exstl/...>`、`<kvrec/...>` 与 STL）")
        endif()
    endforeach()
endif()

# ── 四个叶子域模块（DAG：core → kvrecord → dataset → tokenizer）──────────
# 域边界 = 合并回主仓的四个子仓域；其余域的模块化按 35 号 P4 铺开。
nn_add_module(core        modules/nn.core.cpp
    HEADERS ${NN_MOD_CORE_HEADERS})
nn_add_module(kvrecord    modules/nn.kvrecord.cpp
    DEPS core
    HEADERS ${NN_MOD_KVRECORD_HEADERS})
nn_add_module(dataset     modules/nn.dataset.cpp
    DEPS core kvrecord
    HEADERS ${NN_MOD_DATASET_HEADERS})
nn_add_module(tokenizer   modules/nn.tokenizer.cpp
    DEPS core kvrecord dataset
    HEADERS ${NN_MOD_TOKENIZER_HEADERS})

# ── P4 新域（35 号）：全部 DEPS core（薄模块 + 命名空间导出，DAG 无域间环）──
nn_add_module(expr     modules/nn.expr.cpp     DEPS core HEADERS ${NN_MOD_EXPR_HEADERS})
nn_add_module(engine   modules/nn.engine.cpp   DEPS core HEADERS ${NN_MOD_ENGINE_HEADERS})
nn_add_module(layer    modules/nn.layer.cpp    DEPS core HEADERS ${NN_MOD_LAYER_HEADERS})
nn_add_module(loss     modules/nn.loss.cpp     DEPS core HEADERS ${NN_MOD_LOSS_HEADERS})
nn_add_module(opt      modules/nn.opt.cpp      DEPS core HEADERS ${NN_MOD_OPT_HEADERS})
nn_add_module(model    modules/nn.model.cpp    DEPS core HEADERS ${NN_MOD_MODEL_HEADERS})
nn_add_module(train    modules/nn.train.cpp    DEPS core HEADERS ${NN_MOD_TRAIN_HEADERS})
nn_add_module(domain   modules/nn.domain.cpp   DEPS core HEADERS ${NN_MOD_DOMAIN_HEADERS})
nn_add_module(cli      modules/nn.cli.cpp      DEPS core HEADERS ${NN_MOD_CLI_HEADERS})

# 全域清单（D8 单点接线用；保持与上方注册一致——新增域必须同步追加）
set(NN_ALL_MODULES
    core kvrecord dataset tokenizer
    expr engine layer loss opt model train domain cli)

# ── MSVC：全域 IFC 引用响应文件 ────────────────────────────────────────────
# 注册全部完成后一次性生成；消费方经 nn_mod_* 接口拿到唯一 @token（见
# nn_add_module 的 MSVC 分支注释：为何不能直接铺 /reference）。引号只包
# 路径段（nn.core="C:/…"），cl 的 rsp 分词把它与前段合并为单 token，
# 路径含空格也安全。
if(MSVC)
    get_property(_nn_ifc_lines GLOBAL PROPERTY NN_IFC_REF_LINES)
    string(REPLACE ";" "\n" _nn_ifc_content "${_nn_ifc_lines}")
    file(GENERATE OUTPUT "${NN_LIB_BINARY_DIR}/modules/nn-ifc-refs.rsp"
         CONTENT "${_nn_ifc_content}\n")
endif()

# ── 测试/验证目标开关（默认关闭） ──────────────────────────────────────
# 默认只构建应用与基准工具目标，避免生成大量验证程序；
# 需要时用 -DNN_ENABLE_TESTS=ON 开启全部 gradcheck / *_test / *_probe / *_debug。
option(NN_ENABLE_TESTS "Build test/verification executables" OFF)

# ── 库外消费样例的冒烟门禁开关（默认开，实际还要求 NN_ENABLE_TESTS=ON）────
# examples/downstream 是唯一"第三方 add_subdirectory + 链 neuralnet::nn"的
# 验收样例，ctest 用例 downstream_smoke 会在一次性目录里配置并构建它。
# 关掉它的场景：需要极短 ctest 墙钟的本地循环（它会二次构建整个库）。
option(NN_ENABLE_DOWNSTREAM_SMOKE "Register the examples/downstream consumer smoke test" ON)

# ── 诊断探针开关（默认关闭）─────────────────────────────────────────────
# "探针" = 会在**热路径**采样/打印/下载/扫描的诊断代码 + 只服务于排障的可执行
# 目标。打开后：① 库头里的探针门打开（`nn_dbg_scan`/`NN_F16_DEBUG` 中间量扫描、
# `NN_PREC_TRACE` 变体与边界 cast 归因、`text_train` 的 `NN_NAN_TRACE` /
# `NN_MEM_STATS`）；② 创建探针可执行目标（f16_cpu_probe / gpu_stability_probe；
# 显存分项探针 mem_probe 已随引擎 .so 化迁往新仓库 compute.neuralnet.cpp）。
# 关闭（默认）时这些代码**不参与编译**：没有额外分支、没有字符串、没有 host
# 下载路径，相关环境变量一律无效——探针只在排障时按需打开，不允许"设了环境
# 变量就悄悄拖慢正常训练/推理"。运行时**行为开关**（NN_VULKAN_DEVICE 设备选择、
# NN_VULKAN_* 设备/特性逃生阀、NN_POOL_* 池 A/B）不在本门内：它们读取一次并
# 缓存，不产生热路径开销（新增同类开关必须遵守"读一次 + 缓存"）。
# ⚠ 打开会改变库头语义 → 探针构建的二进制/缓存与正常构建不可混用；
#   覆盖率/归因类验收（如 docs 里 `NN_PREC_TRACE` 的 V1 覆盖实测）需用本开关配置。
option(NN_ENABLE_PROBES "Compile diagnostic probes (hot-path trace hooks + probe executables)" OFF)

# 收集实际构建的目标，供 GPU 统一启用（避免引用未定义目标）
set(NN_APP_TARGETS "")
set(NN_TEST_TARGETS "")
set(NN_EXECUTABLE_TARGETS "")   # 所有经 nn_add_executable 创建的可执行目标
set(NN_BENCH_TARGETS "")   # 性能基准已移除（bench 工具不注册 ctest 且无法在 -Werror 下编译）

# ── libnn.so 外部消费者验证（旧 C ABI 门面）已随引擎 .so 化移除 ─────────
# 新架构（docs/internal/34 §10）：双引擎 .so（libnn-cpu.so / libnn-gpu.so）
# C++ 直出（nn::create_cpu_engine / create_gpu_engine），旧 nn_api C ABI 门面
# 与其验证目标 nn_consumer_test 一并删除（src/nn_api.cpp / src/nn_consumer_test.cpp）。

# ── 应用 / 探针 / 基准目标（NN_BUILD_APPS，默认 = 是否顶层工程）───────────
# 嵌入消费方（add_subdirectory）默认 OFF：只拿库目标（neuralnet::nn），
# 不被迫编译本仓 12 个可执行文件。需要复现应用时显式 -DNN_BUILD_APPS=ON。
# ⚠ f16_writeback_probe 同时是 ctest 用例（见 NN_ENABLE_TESTS 块），故它
#   单独按「任一开关」创建；其余 app 只看 NN_BUILD_APPS。
if(NN_BUILD_APPS)
    # ── MNIST 目标（标准构建核心应用） ─────────────────────────────────────
    nn_add_executable(mnist_train src/mnist_train.cpp)
    nn_add_executable(mnist_infer src/mnist_infer.cpp)
    list(APPEND NN_APP_TARGETS mnist_train mnist_infer)

    # ── 文本目标（GPT 训练/推理 + BPE 分词器训练/推理，标准构建核心应用） ──
    nn_add_executable(text_train src/text_train.cpp)
    nn_add_executable(text_infer src/text_infer.cpp)
    nn_add_executable(tokenizer_train src/tokenizer_train.cpp)
    nn_add_executable(tokenizer_infer src/tokenizer_infer.cpp)
    list(APPEND NN_APP_TARGETS text_train text_infer tokenizer_train tokenizer_infer)
        
    # ── 数据集工具（生成器 + 旧格式转换器）────────────────────────────────
    nn_add_executable(dataset_gen src/dataset_gen.cpp)
    nn_add_executable(dataset_convert src/dataset_convert.cpp)
    list(APPEND NN_APP_TARGETS dataset_gen dataset_convert)
    
    # ── 运行期 JIT 演示（Phase 2；docs/internal/33）───────────────
    # 展示"不在内嵌注册表的表达式 → JIT 现编 + .nnk 缓存命中 + CPU 对拍"。
    # 仅演示用，不注册 ctest、不 install。
    nn_add_executable(jit_demo src/jit_demo.cpp)
    
    # ── 构建期/发布期 JIT 预热目标（P3/D5，docs/internal/35）─────────────────
    # 常用架构 × 代表性 shape 过 GPU forward → kernels.nnk（随发布物分发，
    # 部署首跑免 kernelgen 现编；与各 app 的 model_warmup/--no-warmup 配套）。
    nn_add_executable(nn_warmup src/nn_warmup.cpp)
    list(APPEND NN_APP_TARGETS nn_warmup)

    # ── 层吞吐量基准（CPU/Vulkan GPU；--all 或 --layer <name> 指定） ────────
    nn_add_executable(layer_bench src/layer_bench.cpp)
    list(APPEND NN_APP_TARGETS layer_bench)

    # ── 探针目标（诊断专用；需 -DNN_ENABLE_PROBES=ON，默认不构建）───────────
    # 这两个只服务排障，不进任何正常流程：正常构建里连可执行文件都不存在，
    # 文档里引用它们的复现步骤须先配置 NN_ENABLE_PROBES=ON。
    if(NN_ENABLE_PROBES)
        # 运行时显存分项探针（双池采样 + nvidia-smi + 逻辑分项归因）
        # ⚠ mem_probe 依赖引擎实现头（已被引擎 .so 化移除），已随迁新仓库
        # （compute.neuralnet.cpp）——需要时在新仓库构建。

        # CPU f16 组件级诊断探针（A-I 阶段定位发散；NN_F16_DEBUG=1 开逐中间量扫描）
        nn_add_executable(f16_cpu_probe src/f16_cpu_probe.cpp)
        list(APPEND NN_APP_TARGETS f16_cpu_probe)

        # CPU/GPU 训练 run-to-run 确定性探针（ComputeEngine Refresh P0 / D9 实测；
        # 手动运行不注册 ctest，退出码 0=逐位一致 1=非确定 2=运行错误）
        nn_add_executable(gpu_stability_probe src/gpu_stability_probe.cpp)
        list(APPEND NN_APP_TARGETS gpu_stability_probe)
    endif()
endif()

# ── GPU f16 参数写回探针（issue #13 P0-②：MSVC 下权重冻结定位）──────────────
# app 与 ctest 双身份 → 任一开关打开就创建（目标重复创建会报错，故统一在此）。
# ⚠ 刻意**不**并入 NN_ENABLE_PROBES：它是注册在 ctest 里的**回归用例**
#   （断言 in-place f16 写回值正确 + 8 步 Adam 后参数必须移动），去掉会削弱
#   测试门禁；它自身不含热路径探针，不参与 NN_ENABLE_PROBES 的语义。
if(NN_BUILD_APPS OR NN_ENABLE_TESTS)
    nn_add_executable(f16_writeback_probe src/f16_writeback_probe.cpp)
    if(NN_BUILD_APPS)
        list(APPEND NN_APP_TARGETS f16_writeback_probe)
    endif()
endif()

# cli 安装到 bin/（D8 完整布局：bin/ + lib/ + include/，无散落 .o/.obj）。
# cli 仍用 header-only C++ 面（模板 + 引擎内联；libnn.so 是为纯 C ABI 消费方 /
# LGPL 场景）——编译慢的根治（引擎实现抽 .so）见 docs/internal/34 §6，双轨保留。
# 放此处是因为 NN_APP_TARGETS 要到上面才填满（install 在生成期解析列表）。
install(TARGETS ${NN_APP_TARGETS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ── 测试 / 验证目标 ────────────────────────────────────────────────────
# 构建门 = **NN_ENABLE_TESTS**（编译门与注册门合一，2026-12 性能口径变更）。
# 变更原因（实测）：本库是 header-only + 模板，每个可执行文件都要独立做一次
#   全库 -O3 codegen（thin LTO 把它整体推到链接期，单 exe 链接数十秒）。旧门
#   `NN_BUILD_APPS OR NN_ENABLE_TESTS` 让默认（顶层 NN_BUILD_APPS=ON）也把
#   ~71 个测试程序全部编出来 —— 改一行公共头就要 84 次全库 codegen，占掉
#   "改公共头"墙钟的绝大部分。
# 现在的口径：`release`（tests OFF）= 只编 13 个 app，日常改动循环走它；
#   需要跑测试时用 `dev`（tests ON）或 `ninja <某个测试目标>` 单个构建。
# 旧的"只编不注册（NN_BUILD_APPS=ON + NN_ENABLE_TESTS=OFF + 手工跑）"不再
#   成立——直接开 NN_ENABLE_TESTS 而不跑 ctest 即可，等价且少一个组合。
if(NN_ENABLE_TESTS)

    # ══════════════════════════════════════════════════════════════════════
    # 测试目标（19 个，按功能域分组合并）
    # 合并策略：wrapper .cpp 通过 #define main + #include 聚合原测试源文件
    # ══════════════════════════════════════════════════════════════════════

    # ── GPU 集成测试（需要 Vulkan）────────────────────────────────────────
    # ⚠ gpu_test 等引擎实现级测试（gpu_test / gpu_f16_test / scan_bitwise_test /
    #   gpt/rapt_offload_test / expr_graph_test / fused_gpu_test）已随引擎 .so 化
    #   迁往 compute.neuralnet.cpp（新仓库 tests/）——主仓库不再编引擎实现头。

    # ── GPU f16 参数写回回归（issue #13 P0-②：MSVC 下权重冻结）───────────
    # 复用 app 目标 f16_writeback_probe（已在 NN_APP_TARGETS 构建）：
    # 断言 in-place f16 写回值正确 + 8 步 Adam 后参数必须移动（防"静默冻结"）
    list(APPEND NN_TEST_TARGETS f16_writeback_probe)

    # ── 多精度类型系统（f16 转换 / 舍入 / 张量精度 / f16 计算）──────────
    nn_add_test_target(precision_test)

    # ── 多精度适配层（f16 存储真正生效：PrecisionEngine + DSL + 端到端）──
    nn_add_test_target(f16_precision_test)

    # ── 三值（T1_58）精度 + BitLinear（层能力校验 / 量化规则 / STE / 端到端）──
    nn_add_test_target(t1_58_test)

    # ── BitNet b1.58 2B4T 的结构开关（SubLN / GQA / tied embedding，docs 22）──
    nn_add_test_target(bitnet_struct_test)

    # ── 写版本（write epoch）契约 + BitLinear 量化缓存（docs 21 §4.11）──
    nn_add_test_target(write_epoch_test)

    # ── 三值打包权重 + 量化 GEMM（P2/F3，docs 21 §5 的 P2 验收）──
    nn_add_test_target(ternary_gemm_test)

    # ── int8 激活量化（W1.58A8，P3，docs 21 §4.16）：quantize/unpack/matmul_q_i8
    #    + BitLinear int8-act 接线（前向界 / backward STE / 端到端收敛）──
    nn_add_test_target(int8_act_test)

    # ── 模型文件角色（v7：.nnmodel / .nnckpt）+ 参数形态协议 ──
    nn_add_test_target(model_roles_test)

    # ── 量化状态优化器 AdamWQuant（F5 第一步，docs 21 §4.13）──
    nn_add_test_target(adam_quant_test)

    # ── int8 打包状态优化器 AdamWInt8（docs 21 §4.19）：融合原语逐位对拍 +
    #    收敛 A/B + 状态账 + save/load 往返 ──
    nn_add_test_target(adam_int8_test)

    # ── Embedding 层（issue #32：查表 / 伴随散射 / padding / 整数入口）──
    nn_add_test_target(embedding_test)

    # ── Attention（梯度检查 + forward 一致性 + batch 行号回归）──────────
    nn_add_test_target(attn_test)

    # ── CLA（跨层 KV 共享：参数账 / 解码共享 cache / 保存载入）────────────
    nn_add_test_target(cla_test)

    # ── 逐层上下文策略宿主侧工具层（context_attention.hpp：锚点/查询缓冲布局 +
    #    解码计划；纯 host 侧 std::vector<float>，CPU-only 无 GPU 变体）──────────
    nn_add_test_target(context_attention_test)

    # ── CrossAttention（issue #33：双输入 / 矩形 / 双路梯度）─────────────
    nn_add_test_target(cross_attention_test)

    # ── 基础层数值梯度检查（SwiGLU / RMSNorm / Softmax）─────────────────
    nn_add_test_target(layer_gradcheck_test)

    # ── BatchNorm（工厂不回落 + 训练/推理双态 fwd/bwd + running EMA
    #    + Model::set_training 转发 + save/load 往返逐位一致）────────────
    nn_add_test_target(batchnorm_test)

    # ── CNN（MaxPool2D 独立参考比对 + 缓存/checkpoint 契约 + 端到端冒烟）──
    nn_add_test_target(cnn_test)

    # ── GPT 模型（整链梯度检查 + 梯度检查点一致性）──────────────────────
    nn_add_test_target(gpt_test)

    # ── 采样器（P0-5：top-k / top-p / 重复惩罚 / 种子；默认配置 ≡ 旧路径）──
    nn_add_test_target(sampling_test)

    # ── 文档感知注意力（端到端不变性 + 灵敏度/跨样本隔离对照；掩码构建
    #    单测已随 build_attention_mask 删除）────────────────────────────────
    nn_add_test_target(doc_attn_test)

    # ── ZiPT / AttnZip 已移除（保留在 legacy/zipt 分支）──
    #     恢复前提见 docs/history/history.md「ZiPT 移除」条。

    # ── RAPT / ReLU 线性注意力（梯度 + 冒烟 + 梯度检查点）──────────────
    nn_add_test_target(rapt_test)

    # ── 表达式/IR 纯 CPU（DSL + 归约 + matmul + 优化 pass + 图 IR）────
    nn_add_test_target(expr_cpu_test)

    # ── 表达式/IR GPU（图融合端到端 + 运行期 JIT kernel + 表达式求值）────
    nn_add_test_target(expr_gpu_test)

    # ── DSL 无形状重载（dsl::compute / compute_reduce 的推导口径，P4-4）──
    # 纯 CPU（推理规则与后端无关）：推导形状 == 显式形状、逐位值一致、
    # 显式 P 透传、负例（冲突 / 无网格贡献者 → 明确报错、不猜形状）
    nn_add_test_target(dsl_shape_infer_test)

    # ── ModelSpec 架构校验（load_model 文件头 vs 模型规格比对）──────────
    nn_add_test_target(model_spec_validation_test)

    # ── 稀疏交叉熵融合（loss/grad vs 参考，CPU+GPU）─────────────────────
    nn_add_test_target(ce_fusion_test)

    # ── 复合层逐子层默认广播（issue #29：set_precision_profile / set_training /
    # clear_cache 按 param_children() 默认转发）
    nn_add_test_target(layer_broadcast_test)

    # ── GPU 单次推理 batch 作用域（issue #28：InferenceScope / Model::forward
    # 自动作用域 / batch_active 查询）。无 Vulkan/无卡 → 77 = SKIP。
    nn_add_test_target(gpu_batch_scope_test)

    # ── 宿主桥公开 API（issue #30：nn::upload_span / download_span / download_vector）
    # 覆盖：F32/F16 往返（RHE 与 from_matrix 逐位同口径）、形状不匹配报错、
    # nn::detail:: 旧名过渡别名向后兼容。
    nn_add_test_target(host_bridge_test)

    # ── RV-01：前置条件校验（EX_ASSERT_ALWAYS / EX_FATAL）在 NDEBUG 下也终止 ──
    # 负例经子进程断言：越界 at / 未绑定 Tensor::engine() / 空 logits 采样
    # 必须非零退出、打印 `file:line`、且 tag 是新宏（不是 NDEBUG 下为空的 EX_ASSERT）
    nn_add_test_target(assert_always_test)

    # ── 生命周期 v3（设备域 / Layer 状态机 / 引擎先析构路径）────────────
    # 覆盖：域模型与跨域拒绝、import 唯一入口、backend weak 缓存回收、
    # init 失败回滚、跨引擎重绑拒绝、Tensor 活过引擎。
    nn_add_test_target(layer_lifetime_test)

    # ── P0 生命周期契约负例（docs/internal/28 §5 P0）──────────────────────────
    # 覆盖：ExprSegment 强引用（录制段内丢外部引擎句柄仍可 end）、
    # ActivationOffloader 状态机（未 import 的重复 export = fail-fast；
    # discard 作废通道）与精度门（slab 恒 f32 ⇒ 非 F32 激活拒绝）、
    # optimizer 先于 Model 析构的正常顺序。
    nn_add_test_target(lifetime_contract_test)

    # -- P2a: TrainingSession (Model + Optimizer 同生共死, docs/internal/29) --
    nn_add_test_target(training_session_test)
    # step_graph_test 的轨迹导入依赖探针门（NN_STEP_TRACE），但 `probes` preset
    # 继承 dev 已带 NN_ENABLE_TESTS=ON，故无需在此重复判 NN_ENABLE_PROBES。
    nn_add_test_target(step_graph_test)

    # ── RL 公共基础：有序 tensor schema / 具名张量 / 梯度包（docs/internal/31 §3）
    nn_add_test_target(tensor_schema_test)

    # ── RL-0：named outputs / OutputBundleLayer / RowBandPacking / ModelSpec ─
    nn_add_test_target(rl_output_test)

    # ── RL-1a：experience schema / GAE / return/group normalization ───────
    nn_add_test_target(rl_experience_test)

    # ── RL-1b：categorical distribution / objective components / REINFORCE ─
    nn_add_test_target(rl_policy_test)

    # ── RL-1c：PPO policy/value clip + 标准 preset 组合等价 ────────────────
    nn_add_test_target(rl_ppo_test)

    # ── RL-1d：group advantage + GRPO preset ──────────────────────────────
    nn_add_test_target(rl_grpo_test)

    # ── RL Vulkan smoke：图融合 + GPU 设备域（无卡时 77=SKIP）──────────────
    nn_add_test_target(rl_gpu_smoke_test)

    # ── RL-2a：通用多模型 TrainingGroupSession ────────────────────────────
    nn_add_test_target(training_group_session_test)

    # ── RL-2b：rollout/buffer/sampler/metrics/checkpoint 编排 ─────────────
    nn_add_test_target(rl_pipeline_test)

    # ── RL end-to-end：named PPO gradients → optimizer update ─────────────
    nn_add_test_target(rl_training_integration_test)

    # ── F1：危险精度组合启动期告警（仅警告，不拒绝；docs/internal/24 §2.3）────
    # [1][2] 头文件函数组合矩阵（含 all=f16）单测；[3] 子进程跑 text_train/
    # mnist_train，捕获 stderr 断言告警出现 + 退出码不变；二进制缺失 → 77 = SKIP
    nn_add_test_target(cli_precision_warning_test)

    # ── P1-1：text_train 模块化（recovery / checkpoint 的恢复路径单测）──────
    # [1] 断点路径派生；[2] --resume 角色门禁；[3] 断点往返（参数逐位一致）；
    # [4] 断点记账 + 收尾退出码语义（P1-1 第一刀回归锁）；[5] 推理模型角色。
    # 全 CPU、秒级、无外部依赖（临时目录自建自清）。
    nn_add_test_target(text_train_modules_test)

    # ── P1-2 + P2-1：v8 训练状态段 + 整文件校验和（role 门禁 / 往返 / 截断）──
    # [1] TrainState ⇄ kvrec 往返；[2] Checkpoint 往返（状态 + 优化器张量逐位）；
    # [3] role 门禁；[4] Model 角色状态段长度为 0；[5] 校验和（翻字节/截断报错）；
    # [6] load_model 跳过状态段后参数逐位一致；[7] 数据集身份差异说明；
    # [8] 剥成 v7 后仍可加载（零破坏）。全 CPU、秒级、临时目录自建自清。
    nn_add_test_target(train_state_test)

    # ── TrainingSession 断点编排（issue #37：save_checkpoint/resume）──
    nn_add_test_target(session_checkpoint_test)

    # ── issue #39 RFC 32 阶段 B：BatchSource 数据供给契约 ──────────────────
    nn_add_test_target(batch_source_test)

    # ── issue #39 RFC 32 阶段 C：RunDriver 领域无关训练骨架 ────────────────
    nn_add_test_target(tensor_tape_test)
    nn_add_test_target(run_driver_test)
    # ── S01·第 4 项：仅用既有层的留出任务（声明层 = src/holdout_tagger_decl.hpp）──
    # 断言 = 数据规则自洽 / double+中心差分对拍整链梯度 / 产品事务训练与留出准确率 /
    # 断点续跑逐位一致 / 形状变化与拒绝；GPU 变体证明后端。
    nn_add_test_target(holdout_tagger_test)

    # ── A01：投影 → CE → 自动梯度 → 正式会话更新（层兼容边界 = ExpressionLayer）──
    # 断言 = 手算固定输入（W=0/H=[2,3,4]/mask{1,0,1} ⇒ ln2、dW=[−0.5,+0.5]、dH=0、
    # SGD lr0.1 ⇒ W=[+0.05,−0.05]）/ double 参考 + 中心差分（W(3,2)×H(2,3) 非对称）/
    # 判据红灯 / 第二个更新 / 失败清理；训练断言全部走 RunDriver→Session 产品路径。
    nn_add_test_target(autodiff_session_test)

    # ── A02：即时 Tape → 可派生 / 可解释 / 可捕获的表达（TensorGraph）──────
    # 断言 = 同一建模语句"只记录"与"即时求值"产生同一结构 / 同一输出 / 同一导数程序 /
    # 逐位相同的梯度；四种转置组合对 double 参考 + 中心差分；扇出与重复操作数稳定累加；
    # 保存集由拉回规则推导；一次建图一次求导后 A/B 两组绑定重放（计数零增量）；
    # 外图值 / 形状 / 精度 / 保存值被改写 / 断开目标 / 终态后再发射全部拒绝；
    # Tape 入口委托（求导不重发射前向图，与图 API 逐位一致）。
    nn_add_test_target(tensor_graph_test)

    # ── B01：声明的损失（一份数值、一个种子、一处符号）──────────────────────
    # [1] 一热稠密 ↔ 稀疏等价（分子/单位/种子/正损失）；[2] 软标签不重归一化 +
    # 掩码只改稀疏声明的分母；[3] 越界标签不贡献、不越界 gather、不改写成有效类别；
    # [4] 目标错长/类别数不符/vocab 越界/MSE 形状的拒绝分类；[5] 零有效单位（无 0/0）；
    # [6] ±1e4 极端有限 logits 的稳定形式；[7] MSE（单位 = 元素数，与 CE 同一票据）；
    # [8] Tape 委托同一节点（恒等权重下与直调逐位同级 + MSE dW 对中心差分）；
    # [9] 多目标 λ₁L₁+λ₂L₂（分母独立：逐头梯度/共同输入导数/共享参数总导数）；
    # [10] 票据累积与回读独立性（单位相加、均值不依赖回读槽）。
    nn_add_test_target(loss_definition_test)

    # ── B02：更新配方声明 / 帧内系数 / 断点载入两阶段（42 号 §6）────────────
    # 判据：声明与实现同源、槽表精度不受调用顺序影响、多参数槽名不越界且
    # 载入失败零写、系数推导唯一、四个算法对独立 double 参考（含 wd 与顺序敏感性）。
    nn_add_test_target(update_recipe_test)

    # ── B03：计划执行 == 顺序执行 / 损失是声明（42 号 §6）─────────────────────
    # 无偏置修正家族（SGD / Momentum）逐位对拍；MSE 走同一捕获入口；声明不符在录制期拒绝。
    nn_add_test_target(plan_parity_test)

    # ── C01：直接原语按族录制（42 号 §7）─────────────────────────────────────
    # 重放 == 顺序执行逐位；转置/奇数尺寸/尾维/别名/广播；不可证明组合在录制期拒绝。
    nn_add_test_target(primitive_record_test)

    # ── C02：散加的复现性与长表（42 号 §7）───────────────────────────────────
    # 重复执行逐位相同 + 有序宿主参考逐位一致；长度边界 1…8193；索引模式含
    # 全相同/交替/首尾重复/非法值；f16 跨行共享打包字的半字所有权哨兵。
    nn_add_test_target(scatter_add_determinism_test)

    # ── issue #31：epoch/step 学习率调度（multistep / step_cosine / 统一 warmup）─
    # [1] constant 兜底；[2] cosine warmup+退火+越界钳；[3] multistep ×gamma；
    # [4] step_cosine 分段重启（SGDR）+ 末段吸收余数；[5] warmup 对所有 schedule；
    # [6] lr_per_epoch 逃生舱优先级；[7] compute_step_lr 回归。
    nn_add_test_target(lr_scheduler_test)

    # ── P0-5 尾项：多轮对话闭环（prompt 构建 + CLI --turn/--reply-out 接线）──
    # [1] 对话模板结构；[2] ★ 上下文不丢（第 N 轮 prompt 以第 N-1 轮为前缀）；
    # [3] 助手轮 tokens 原样回灌；[4] 整轮截断（system + 末轮恒保留）；
    # [5] 纯文本词表回退；[6] 真实 text_infer 子进程端到端（prompt 与库逐 token
    # 一致、--reply-out == 生成 token 解码）；[7] CLI 负例（--turn 形状/互斥）。
    # app 缺失 → 77 = SKIP（CLI 半边跳过）。
    nn_add_test_target(chat_prompt_test)

    # ── P1-2：优化器断点状态（save_state/load_state + 重启轨迹连续）────────
    # 覆盖 = kOptimizerTable 全表：状态存在性/非零 + 步计数器；中途存状态→重启续跑
    # 与直跑参数**逐位一致**（含冷启动负例做判别力检查）；张量数/形状不符报错。
    nn_add_test_target(optimizer_state_test)
    # ── RV-04 优化器元数据表（唯一真源 ↔ 工厂）+ RV-03 同目标写序回归 ──────
    # [1] 表内每个 name 都能被 create_optimizer 构造、名单文本与表一致；
    # [2] AdamW（wd≠0）单步 vs 手写参考 + 顺序对调的负例；
    # [3] 同目标两次写必须建顺序边、不合组，反序时 validate_dst_order 必须报错
    nn_add_test_target(optimizer_test)

    # ── P2b：训练样本概念（数据集的训练单位 = 窗口样本；step 是派生量）───────
    # [1] 切窗/样本视图；[2] make_batch 逐位约定（PAD/目标/掩码/doc_ids/
    # batch-major 扁平化）；[3] assistant 掩码按目标位置；[4] 缺 test 子集与
    # 非法窗口参数报错；[5] 断点状态段旧键 dataset_windows 兼容读。
    nn_add_test_target(dataset_samples_test)

    # ── P1/P1.5：流式取数后端 + 异步预取（docs/internal/39）──────────────────
    # [1] Mapped vs Materialized 逐位对拍（seq/stride/batch 矩阵 + 跨 doc 窗 +
    # 末窗 PAD + assistant 掩码）；[2] O(1) 元数据 == 物化结果；
    # [3] sample(i)/masked_token_count 两后端一致；[4] 预取产出与同步装配逐字节
    # 相同（lookahead 0/1/4、换 epoch、跳步 acquire）。
    nn_add_test_target(dataset_stream_test)

    # ── P2b：训练工厂 TextTrainer（数据集直接接入 + 训练状态 + 断点）─────────
    # [1] create(dataset) 建样本集/词表/数据身份；[2] fit 端到端（步数/参数移动/
    # 输出锚）；[3] max-steps/start_step；[4] 断点钩子 → TrainState → .nnckpt；
    # [5] 前置条件（batch=0 / 裁剪配置不一致）。
    nn_add_test_target(text_trainer_test)

    # ── 基础件（原 base 子仓下沉测试回归主仓 ctest）─────────────────────────
    nn_add_test_target(error_macro_test)
    nn_add_test_target(assert_test)
    nn_add_test_target(file_test)
    nn_add_test_target(sha256_test)
    nn_add_test_target(precision_type_test)

    # ── 可移植算子缓存（kernels.nnk）round-trip 逐位锁 ────────────────────
    nn_add_test_target(kernel_cache_test)

    # ── 并行（原 threadpool 子仓）───────────────────────────────────────────
    nn_add_test_target(threadpool_test)
    nn_add_test_target(parallel_test)

    # ── KVRecord（原 kvrecord 子仓）─────────────────────────────────────────
    nn_add_test_target(kvrec_test)

    # ── 数据集 / 分词器（原 dataset / tokenizer 子仓）────────────────────────
    nn_add_test_target(dataset_test)
    nn_add_test_target(tokenizer_test)
    nn_add_test_target(nnvocab_test)
    nn_add_test_target(dataset_integration_test)
                
endif()

# ── 测试目标统一处理：输出到 <构建根>/test ──────────────────────────────
# 编译门（上面）与注册门（下方 NN_ENABLE_TESTS）解耦，故输出目录在此统一设置。
# 可执行文件位置不硬编码生成器差异：
#   - 单配置生成器（Ninja / Make）：默认可执行目录为 build 根目录 → build/test
#   - 多配置生成器（MSVC）：CMake 自动追加配置子目录 → build/test/Release(或 Debug)
# add_test 直接传目标名，CTest 会按当前配置自动解析出真实可执行文件路径。
foreach(TARGET ${NN_TEST_TARGETS})
    set_target_properties(${TARGET} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/test)
endforeach()

# ── 附加参数变体用例：nn_add_test_variant(<用例名> <目标> <参数...>) ────────
# 等价于 `if(TARGET) add_test(NAME … COMMAND <目标> <参数…>) + 退出码 77=SKIP`
# 的固定三件套（77 由被测程序在无 Vulkan/无设备时返回，ctest 记 Skipped 而
# 非 FAILED，否则 CPU-only 构建/CI 假红）。目标不存在（编译门未开）则不注册。
function(nn_add_test_variant name target)
    if(TARGET ${target})
        add_test(NAME ${name} COMMAND ${target} ${ARGN})
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()

# ── ctest 注册（NN_ENABLE_TESTS 门；编译门见上方 NN_BUILD_APPS 块）──────────
# 注册门与编译门解耦：默认（NN_BUILD_APPS=ON）测试程序**已编译**，但只有
# NN_ENABLE_TESTS=ON 才把 NN_TEST_TARGETS 逐一 add_test —— 用于「本地直接跑、
# 不注册 ctest」的场景。输出目录已在上方统一设为 <构建根>/test。
if(NN_ENABLE_TESTS)
    enable_testing()
    foreach(TARGET ${NN_TEST_TARGETS})
        add_test(NAME ${TARGET} COMMAND ${TARGET})
        # 退出码 77 = 依约定"跳过"（如纯 CPU 构建下需要 Vulkan 的测试）：
        # 记 Skipped 而非 FAILED，否则 CPU-only 构建/CI 出现假红。
        set_tests_properties(${TARGET} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    # CNN 的 GPU 变体：DSL 表达式校验只在 GPU/scan 路径发生（CPU 模板路径不校验），
    # 默认的纯 CPU cnn_test 测不出"只在 GPU 触发"的表达式结构回归
    # （如 MaxPool2D 裸视图根 → 空指令表）。无 Vulkan 构建下返回 77 = SKIP。
    nn_add_test_variant(cnn_test_gpu cnn_test --gpu)
    nn_add_test_variant(step_graph_test_gpu step_graph_test --gpu)
    nn_add_test_variant(step_graph_model_cpu step_graph_test --model-graph)
    nn_add_test_variant(step_graph_model_gpu step_graph_test --model-graph --gpu)
    nn_add_test_variant(step_graph_update_cpu step_graph_test --update-graph)
    nn_add_test_variant(step_graph_update_gpu step_graph_test --update-graph --gpu)
    nn_add_test_variant(step_graph_accum_cpu step_graph_test --update-graph --adamw --clip --accumulate)
    nn_add_test_variant(step_graph_accum_gpu step_graph_test --update-graph --adamw --clip --accumulate --gpu)
    nn_add_test_variant(session_checkpoint_update_gpu session_checkpoint_test --update-gpu)
    nn_add_test_variant(tensor_tape_test_gpu tensor_tape_test --gpu)
    nn_add_test_variant(run_driver_test_gpu run_driver_test --gpu)
    nn_add_test_variant(holdout_tagger_test_gpu holdout_tagger_test --gpu)
    # 损失声明/单位/符号边界在 GPU 上走不同内核（fold logsumexp、稀疏 RowGather），
    # 同一套判据必须在 Vulkan 上复验；无设备返回 77 = SKIP。
    nn_add_test_variant(loss_definition_test_gpu loss_definition_test --gpu)
    nn_add_test_variant(update_recipe_test_gpu update_recipe_test --gpu)
    nn_add_test_variant(plan_parity_test_gpu plan_parity_test --gpu)
    nn_add_test_variant(primitive_record_test_gpu primitive_record_test --gpu)
    nn_add_test_variant(scatter_add_determinism_test_gpu scatter_add_determinism_test --gpu)
    nn_add_test_variant(autodiff_session_gpu autodiff_session_test --gpu)
    nn_add_test_variant(tensor_graph_test_gpu tensor_graph_test --gpu)
    nn_add_test_variant(text_trainer_update_gpu text_trainer_test --update-gpu)
    # Keep checkpoint files and mapped training fixtures local to this build.
    if(WIN32)
        foreach(case IN ITEMS text_trainer_test text_trainer_update_gpu
                              session_checkpoint_test session_checkpoint_update_gpu)
            if(TEST ${case})
                set_property(TEST ${case} APPEND PROPERTY ENVIRONMENT
                    "TMP=${CMAKE_CURRENT_BINARY_DIR}")
            endif()
        endforeach()
    endif()
    foreach(mode IN ITEMS repro fast)
        nn_add_test_variant(step_graph_${mode}_gpu step_graph_test --gpu)
        set_tests_properties(step_graph_${mode}_gpu PROPERTIES ENVIRONMENT "NN_CAPTURE_BLOCK=${mode}")
    endforeach()
    # Exercise heap-backed trace paths in a modular consumer, including process exit.
    nn_add_test_variant(training_session_profile_path_test training_session_test)
    set_tests_properties(training_session_profile_path_test PROPERTIES
        ENVIRONMENT "NN_PROFILE_TRACE=training_session_profile_path_test.json")
    # CNN / RAPT 的 f16 端到端变体（P2-3）：Conv2D 权重/梯度按 param、融合算子
    # 按 compute 走 f16 → 断言"loss 有限且下降 / 梯度无 NaN"。CPU 与 GPU
    # 各一条（GPU 才暴露精度边界 cast 与 f16/f32 槽位错配）。
    nn_add_test_variant(cnn_test_f16 cnn_test --f16)
    nn_add_test_variant(cnn_test_f16_gpu cnn_test --f16 --gpu)
    nn_add_test_variant(rapt_test_f16 rapt_test --f16)
    nn_add_test_variant(cla_test_gpu cla_test --gpu)
    # tile 路径数值对拍变体：seq>512 且缓存容量不超过序列一半时 Full 注意力改走
    # context_attention.hpp 的分块实现（与 fold 路径是两套独立实现）；--seq 513
    # 使 §6 的 forward≡增量解码对拍覆盖 tile 路径（CPU 与 GPU 各一条）。
    nn_add_test_variant(cla_test_tile cla_test --seq 513)
    nn_add_test_variant(cla_test_tile_gpu cla_test --gpu --seq 513)
    nn_add_test_variant(rapt_test_f16_gpu rapt_test --f16 --gpu)
    # BatchNorm 的 GPU 变体：推理态/EMA 表达式的 ExprSpec 校验只在 GPU
    # 路径发生（CPU 模板路径不校验），且表达式现编/缓存只在 GPU 运行期暴露。
    # 无 Vulkan 构建下返回 77 = SKIP。
    nn_add_test_variant(batchnorm_test_gpu batchnorm_test --gpu)
    # 基准工具已移除（2026 清理：无法在 -Werror 下编译，且无 ctest 覆盖）
    # 三值（T1_58）BitLinear 的 GPU 变体：BitLinear 的表达式要经运行期 JIT 现编
    # （.nnk 缓存）并走一遍 f16 边界 cast；纯 CPU 构建/无设备 → 77。
    nn_add_test_variant(t1_58_test_gpu t1_58_test --gpu)
    # BitNet 结构开关的 GPU 变体：SubLN 的 norm 表达式 / GQA 的 reshape+gather
    # 要在 GPU 上现编成 kernel。无 Vulkan 构建/无设备 → 77。
    nn_add_test_variant(bitnet_struct_test_gpu bitnet_struct_test --gpu)
    # 写版本 + BitLinear 量化缓存的 GPU 变体：写版本记在 GpuBuffer 上（别名
    # 安全），且缓存命中路径不得让量化缓存与设备侧权重脱节。无设备 → 77。
    nn_add_test_variant(write_epoch_test_gpu write_epoch_test --gpu)
    # 三值打包 GEMM 的 GPU 变体：打包/解码在设备侧（GpuEngine 接打包路径后生效），
    # 未接的后端上 BitLinear 自动退回 f16 稠密缓冲（本用例会打印跳过）。无设备 → 77。
    nn_add_test_variant(ternary_gemm_test_gpu ternary_gemm_test --gpu)
    # int8 激活量化 GEMM 的 GPU 变体（quantize_i8/matmul_q_i8 设备侧 pipeline +
    # 2B4T 量级形状对拍）。无设备 → 77。
    nn_add_test_variant(int8_act_test_gpu int8_act_test --gpu)
    # 量化状态优化器的 GPU 变体（状态读写全在设备侧；GPU 上表达式走运行期 JIT）。
    nn_add_test_variant(adam_quant_test_gpu adam_quant_test --gpu)
    # int8 状态优化器的 GPU 变体（quantized_adamw_step 设备侧 pipeline）。无设备 → 77。
    nn_add_test_variant(adam_int8_test_gpu adam_int8_test --gpu)
    foreach(TARGET ${NN_BENCH_TARGETS})
        set_target_properties(${TARGET} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/test)
    endforeach()

    # ── 库外消费样例的冒烟门禁（examples/downstream）───────────────────────
    # 该样例是独立 project（不进主构建图），没有门禁就会静默腐烂；这里把它
    # 变成一个真的 ctest 用例：cmake/downstream_smoke.cmake 在一次性目录
    # <构建根>/downstream_smoke 里配置并只构建 downstream_demo（纯 CPU，
    # 下游测试/探针全关）。默认构建零额外成本——只有跑到这个用例才发生。
    # 不支持的环境在 configure 期显式 skip（不是注册后让用例挂）：
    #   · 交叉编译：下游工程要用本机工具链构建并链接本机 .so
    #   · 非顶层工程：被嵌入时 NN_ENABLE_TESTS 也可能为 ON，但那次 configure
    #     属于消费方自己的构建，再复制一份本仓构建没有意义
    #   · examples/ 或 engine/（submodule）缺位：下游会二次 add_subdirectory
    if(NOT NN_ENABLE_DOWNSTREAM_SMOKE)
        message(STATUS "downstream_smoke: skipped（NN_ENABLE_DOWNSTREAM_SMOKE=OFF）")
    elseif(CMAKE_CROSSCOMPILING)
        message(STATUS "downstream_smoke: skipped（交叉编译，下游样例需本机工具链）")
    elseif(NOT PROJECT_IS_TOP_LEVEL)
        message(STATUS "downstream_smoke: skipped（非顶层工程：嵌入消费方的 configure）")
    elseif(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/downstream/CMakeLists.txt"
           OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/CMakeLists.txt")
        message(STATUS "downstream_smoke: skipped（examples/downstream 或 engine submodule 缺位）")
    else()
        if(CMAKE_CONFIGURATION_TYPES)
            # 多配置生成器没有 CMAKE_BUILD_TYPE：取第一个配置，避免 `--build`
            # 落到生成器默认（通常是 Debug）而与主构建口径不一致。
            list(GET CMAKE_CONFIGURATION_TYPES 0 _nn_ds_config)
        else()
            set(_nn_ds_config "")
        endif()
        add_test(NAME downstream_smoke
            COMMAND ${CMAKE_COMMAND}
                    "-DNN_DOWNSTREAM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
                    "-DNN_DOWNSTREAM_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}/downstream_smoke"
                    "-DNN_DOWNSTREAM_GENERATOR=${CMAKE_GENERATOR}"
                    "-DNN_DOWNSTREAM_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
                    "-DNN_DOWNSTREAM_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
                    "-DNN_DOWNSTREAM_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
                    "-DNN_DOWNSTREAM_CONFIG=${_nn_ds_config}"
                    "-DNN_DOWNSTREAM_NATIVE=${NN_ENABLE_NATIVE}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/downstream_smoke.cmake")
        # 二次构建整个库 ⇒ 墙钟远超普通单测；给足超时但不无限挂。
        set_tests_properties(downstream_smoke PROPERTIES
            TIMEOUT 3600
            LABELS downstream)
        unset(_nn_ds_config)
    endif()

    # 测试运行环境：测试 exe 在 <根>/test、引擎 DLL 在 <根>/engine（子目录默认
    # 输出），Windows 下 loader 按 exe 目录/PATH 搜索，两者不同目录 —— 无 PATH
    # 注入时缺 nn-cpu.dll/nn-gpu.dll：直跑得 0xC0000135，ctest 下则弹"系统错误"
    # 对话框把子进程挂死（测试 Timeout/卡住，报错框不进任何日志流）。
    # 统一给本文件注册的全部测试 prepend 引擎目录，ctest 不再依赖调用方 shell
    # 的 PATH（genex 在 generate 期解析，engine 子目录在下方才 add 不影响）。
    get_property(_nn_tests DIRECTORY PROPERTY TESTS)
    set_tests_properties(${_nn_tests} PROPERTIES
                         ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:nn_cpu>")
    unset(_nn_tests)
endif()

# ══════════════════════════════════════════════════════════════════════════
#  引擎 .so（submodule engine/，LGPL）：libnn-cpu.so / libnn-gpu.so
# ══════════════════════════════════════════════════════════════════════════
# 引擎实现（CpuEngine/GpuEngine + 原语 + Vulkan backend + 手写原语 shader +
# kernelgen JIT 生成器）全部编进 compute.neuralnet.cpp（submodule）的两个 .so，
# 经 MIT 抽象层接口（abstraction/include/neuralnet.cpp/compute_engine.hpp）
# C++ 直出（nn::create_cpu_engine / nn::create_gpu_engine / nn::last_error）。
# 本仓（MIT）只保留模板面（Layer/DSL/训练/数据集/分词器 + cli 业务），所有
# 可执行目标链接 .so；本仓不编引擎实现、不产出 shader 中间物、不需要
# Vulkan SDK（GPU 能力全部经 libnn-gpu.so）。
#
# NN_ENABLE_GPU 语义（与旧版一致，直接透传给 submodule）：
#   OFF  = 纯 CPU：不编 libnn-gpu.so（cli --gpu 链接不到 → 明确报错）
#   AUTO / ON = 编 libnn-gpu.so（submodule 内部 find Vulkan，缺则跳过并提示；
#               ON 的"强制要求"语义由 submodule 自行处理）
# submodule 自带测试（consumer_test / gpu_consumer_test / kernelgen_smoke）
# 默认不并入本仓 ctest；审查与完整验收时可显式设置 NN_BUILD_TESTS=ON。
option(NN_BUILD_TESTS "Build compute.neuralnet.cpp self-tests" OFF)
add_subdirectory(engine)
if(TARGET step_graph_test AND TARGET nn_gpu AND TARGET nn_kernelgen)
    add_dependencies(step_graph_test nn_kernelgen)
endif()

# 门面携带引擎 .so：外部消费方只写 `target_link_libraries(app PRIVATE
# neuralnet::nn)`（AGENTS §1 / docs/usage/05-consume-as-library）。少了这两行，
# 下游会拿得到头却链接不到 `nn::create_cpu_engine` / `nn::last_error`
# （examples/downstream 的 downstream_smoke 门禁实测：undefined symbol）。
target_link_libraries(neuralnet_cpp INTERFACE nn_cpu)
if(TARGET nn_gpu)
    target_link_libraries(neuralnet_cpp INTERFACE nn_gpu)
endif()

# 所有可执行目标（应用 + 测试）统一链接引擎 .so：
#   nn_cpu 恒有；nn_gpu 仅 Vulkan 可用时存在（if(TARGET) 守卫）。
# 模板面（Layer/DSL）在本仓 TU 展开，原语执行落在 .so 虚方法分派。
# NN_GPU_ENGINE 宏 = 本构建链接了 GPU 引擎（cli_engine_factory 据此决定
# 是否引用 create_gpu_engine 符号；GPU OFF 时引用会链接失败）。
foreach(TARGET ${NN_EXECUTABLE_TARGETS})
    target_link_libraries(${TARGET} PRIVATE nn_cpu)
    if(TARGET nn_gpu)
        target_link_libraries(${TARGET} PRIVATE nn_gpu)
    endif()
endforeach()
if(TARGET nn_gpu)
    target_compile_definitions(nn_core INTERFACE NN_GPU_ENGINE=1)
endif()

