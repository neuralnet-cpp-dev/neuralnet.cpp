# 作为库使用（add_subdirectory / FetchContent 嵌入）

> 面向**把 neuralnet.cpp 放进自己工程**的使用者。目标形态：CMake 两行 + 源码一个 include。
> 本仓自身的构建/测试见 `AGENTS.md` §2；本文只讲消费侧。
> **读者**：要用本库跑训练/推理的调用者。总索引见 [`../README.md`](../README.md)；历史归档在 [`../history/history.md`](../history/history.md)。
> **一句话结论**：`add_subdirectory` 后 `target_link_libraries(app PRIVATE neuralnet::nn)` + `#include <neuralnet.cpp/nn.hpp>` 即可（C++26/线程/Vulkan/SPIR-V 头目录全部经门面传递）；GPU 首次执行走运行期 JIT，可用 `nn::model_warmup()` 预热。
> **状态**：现行。

## 1. 快速开始

把仓库放到自己的源码树里（任意路径，下例为 `3rd_party/`）：

```cmake
cmake_minimum_required(VERSION 3.30)
project(my_app LANGUAGES CXX)

# ① 嵌入库（路径按你的摆放方式调整）
add_subdirectory(3rd_party/neuralnet.cpp)

# ② 链接门面目标——C++ 标准、include 目录、线程库、（GPU 时）NN_HAS_VULKAN、
#    SPIR-V 嵌入头目录、Vulkan 链接、shader 生成顺序依赖，全部由它传递
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE neuralnet::nn)
```

```cpp
// ③ 源码侧唯一的入口
#include <neuralnet.cpp/nn.hpp>

int main() {
    auto engine_owner = nn::create_cpu_engine();
    nn::ComputeEngine& engine = *engine_owner;
    // ... 构建模型、训练/推理，见 docs/usage/01、02
}
```

最小可运行样例见 [`examples/downstream/`](../../examples/downstream/)（独立工程，
CPU/GPU 双路径 + ctest 注册）。

FetchContent 同理，把 ① 换成：

```cmake
include(FetchContent)
FetchContent_Declare(neuralnet.cpp GIT_REPOSITORY <url> GIT_TAG <tag>)
FetchContent_MakeAvailable(neuralnet.cpp)
target_link_libraries(my_app PRIVATE neuralnet::nn)
```

## 2. 构建开关（嵌入方在 `add_subdirectory` 之前设置）

| 变量 | 取值 | 默认 | 含义 |
|------|------|------|------|
| `NN_ENABLE_GPU` | `AUTO` / `ON` / `OFF` | `AUTO` | `AUTO` = 探测到 Vulkan+glslc 就启用 GPU（本仓历史行为）；`ON` = 强制要求，缺 Vulkan 或 glslc **配置期直接失败**（不静默降级 CPU）；`OFF` = 完全跳过——不探测 Vulkan、不生成 shader（纯 CPU 最快路径） |
| `NN_BUILD_APPS` | `ON` / `OFF` | **嵌入时 OFF** | 是否构建本仓 app/基准可执行文件（探针目标另受 `NN_ENABLE_PROBES` 控制）。顶层工程默认 ON，`add_subdirectory` 嵌入默认 OFF——消费方只拿到库目标，不被迫编译整个应用集 |
| `NN_ENABLE_PROBES` | `ON` / `OFF` | `OFF` | **探针编译门**：打开才编译库内热路径探针（`nn_dbg_scan`/`NN_F16_DEBUG`、`NN_PREC_TRACE` 归因、`NN_NAN_TRACE`、`NN_MEM_STATS`）并创建本仓探针目标（`f16_cpu_probe`/`gpu_stability_probe`；GPU 显存分项探针 `mem_probe` 已随引擎 .so 化迁往新仓库 `compute.neuralnet.cpp`）。默认关闭时这些代码不参与编译、相关环境变量一律无效（详见 AGENTS §2；打开会改变库头语义，不可与默认构建的对象/缓存混用） |
| `NN_ENABLE_TESTS` | `ON` / `OFF` | `OFF` | 本仓 ctest 用例（嵌入场景一般不开） |
| `NN_ENABLE_NATIVE` | `ON` / `OFF` | `ON` | `-march=native`（只作用于本仓目标，不影响消费方编译选项） |
| `NEURALNET_CPP_DIR` | 路径 | `../..` | 仅 `examples/downstream` 样例用：库位置（可指向 3rd_party 摆放处） |

```cmake
# 例：纯 CPU、不编本仓应用
set(NN_ENABLE_GPU OFF)
add_subdirectory(3rd_party/neuralnet.cpp)
```

命令行等价：`cmake -B build -DNN_ENABLE_GPU=OFF`。

## 3. GPU 语义（重要）

- **GPU 能力随目标传递**：只要链接 `neuralnet::nn` 且配置期 GPU 启用，你的目标就自动获得
  `NN_HAS_VULKAN` 宏、原语 SPIR-V 嵌入头的 include 目录、`Vulkan::Vulkan` 链接、以及
  「shader 生成先于你的 TU 编译」的顺序依赖。
  源码里 `#ifdef NN_HAS_VULKAN` 即可分支，无需自己写任何 Vulkan 相关 CMake。
- **表达式执行（预热）**：所有 `nn::dsl::compute` 结构（库内层与你的自研层同一路径）在 GPU
  首次执行时走运行期 JIT：按 `expr_spec_key` 查 `.nnk` 缓存，miss 则懒加载 `libnn-kernelgen`
  现编 SPIR-V 并落盘。部署首跑可用 `nn::model_warmup()` 预热（构建期/发布期预热目标见
  CMakeLists 的 `nn_warmup` 与各 app 的 `--no-warmup` 语义）。
- **`NN_ENABLE_GPU=AUTO` 的静默降级**：找不到 Vulkan 时走纯 CPU（与本仓行为一致）。
  想要"没 GPU 就失败"用 `ON`。

## 4. 自研算子的 GPU 执行（无需额外 CMake）

你在自己的层里用
`nn::dsl::compute` 写表达式后，**什么都不用加**：GPU 首次执行时运行期 JIT 现编并写入
`.nnk` 缓存，后续进程命中；`nn::model_warmup()` 可把冷启动提前到部署首跑。

本仓样例 `examples/downstream/` 只演示最小消费形态（`add_subdirectory` +
`neuralnet::nn`），不涉及融合注册。

## 5. 已知限制

- **编译耗时**：header-only，单 TU 首次 parse `nn.hpp`（含全部层 + SPIR-V 嵌入头，
  约 7MB 头文本）较慢（本机实测约 17.5s）。消费方可对**自己的**
  目标用 `target_precompile_headers(my_app PRIVATE <path>/neuralnet.cpp/nn.hpp)` 加速。
- **`-Wno-pass-failed` / `-fexperimental-library`（Clang）与 `/utf-8`（MSVC）**
  已作为接口选项随 `neuralnet::nn` 传递——库头文件的 `#pragma clang loop` 与
  UTF-8 中文注释需要它们，否则消费方开 `-Werror` 会编译失败。
- **`-fno-exceptions` 不传递**：库头文件不使用异常（铁律 #1），消费方按自己的
  异常策略编译即可。
- **标准要求 C++26**（接口以 `target_compile_features` 传递：Clang/GNU 传
  `cxx_std_26`；MSVC cl 不识别 `cxx_std_26`，降级传 `cxx_std_23`——其映射即
  `/std:c++latest`，C++26 预览全开）。MSVC 下消费方源码也须为 UTF-8（`/utf-8` 已传）。
- **install / `find_package` 尚不支持**：当前只支持源码嵌入（add_subdirectory /
  FetchContent）。`install()`/export 见 `docs/internal/18-roadmap.md` P0-4 的剩余部分
  （`CMakePresets.json` 已于 2026-10-11 落地，但它是**本仓开发**用的构建口径，
  消费方不需要它——你只要 `add_subdirectory` + 链 `neuralnet::nn`）。
- **只支持 CPU / Vulkan 双后端**（无 CUDA）。

## 6. 故障排查

| 症状 | 原因 / 处理 |
|------|------------|
| `target was not found: Vulkan::Vulkan` | 在自己的 CMakeLists 里直接 `target_link_libraries(... Vulkan::Vulkan)`——imported 目标不可跨目录引用。改为链接 `neuralnet::nn`（Vulkan 作为接口需求传递） |
| GPU 报 `libnn-kernelgen` 加载失败 | JIT 生成器缺失 → 确认引擎 .so 部署目录含 `libnn-kernelgen.so`（Windows = `nn-kernelgen.dll`），或用 `NN_KERNELGEN_PATH` 指定 |
| 自研 `dsl::compute` 首次执行慢 | 运行期 JIT 冷启动 → 用 `nn::model_warmup()` 预热，或复用 `.nnk` 缓存（`NN_KERNEL_CACHE_PATH`） |
| 编译报 `cxx_std_26 not known to CXX compiler` | 编译器不支持 C++26；换一个支持 C++26 的版本即可（不限厂商/具体版本） |
| 消费方目标找不到 `neuralnet.cpp/nn.hpp` | 确认链接的是 `neuralnet::nn`（include 目录经它传递），且在 `add_subdirectory` **之后** |
| 找到了 Vulkan 但想要纯 CPU | `-DNN_ENABLE_GPU=OFF`（在 add_subdirectory 之前或命令行） |
