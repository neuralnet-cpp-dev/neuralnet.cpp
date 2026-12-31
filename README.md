<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/icon-dark.svg">
  <img src="assets/icon-light.svg" alt="neuralnet.cpp logo" width="96">
</picture>

# neuralnet.cpp

**从零实现的 C++26 神经网络库**——不依赖 PyTorch/CUDA，CPU 与 Vulkan GPU 双后端，
覆盖 MLP 到 GPT 的训练与推理全流程；消费面 = **抽象层 header-only + 双引擎 .so**（CPU / Vulkan），可嵌进你自己的工程。

[![CMake (Clang, C++26)](https://github.com/neuralnet-cpp-dev/neuralnet.cpp/actions/workflows/cmake-single-platform.yml/badge.svg)](https://github.com/neuralnet-cpp-dev/neuralnet.cpp/actions/workflows/cmake-single-platform.yml)
[![C++26](https://img.shields.io/badge/C%2B%2B-26-00599C?logo=c%2B%2B&logoColor=white)](https://en.cppreference.com/w/cpp/26)
[![Vulkan](https://img.shields.io/badge/GPU-Vulkan%20Compute-AC162C?logo=vulkan&logoColor=white)](https://www.khronos.org/vulkan/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[快速开始](#-快速-start) · [为什么选它](#为什么选它) · [它不做什么](#它不做什么) · [文档](#文档) · [参与](#参与)

</div>

---

## 🚀 快速开始

```bash
git -c url.https://github.com/.insteadOf=git@github.com: clone --recurse-submodules https://github.com/neuralnet-cpp-dev/neuralnet.cpp.git
cd neuralnet.cpp
cmake --preset dev && cmake --build --preset dev        # 需要 CMake ≥3.30 + Ninja + GNU 驱动 Clang
```

Windows 二进制压缩包须整体解压（EXE 与同目录的引擎 / JIT DLL 不可拆开）；运行需要
Windows x64、Microsoft Visual C++ x64 Redistributable 与 Vulkan loader（GPU 用户通常随显卡驱动安装）。
无需安装构建用 Vulkan SDK 即可运行已打包的 JIT 算子生成器。

训练你的第一个模型（MNIST，默认数据目录 `datasets/mnist_data/`）：

```bash
./build/dev/mnist_train --gpu --epochs 10               # GPU 训练（无 GPU 去掉 --gpu）
./build/dev/mnist_infer my_digit.csv --model mnist_model.nnmodel
```

把它当库用——几行核心代码构建一个 MLP：

```cpp
#include <neuralnet.cpp/nn.hpp>

auto engine = nn::create_cpu_engine();                  // GPU: nn::create_gpu_engine("")（空串 = 自动选卡）
nn::Model model(*engine);                               // add<T>(args...) 返回 Result<void>，
if (!model.add<nn::Linear>(784, 128)) return 1;         //   构造后自动 init(engine)；
if (!model.add<nn::ReLU>()) return 1;                   //   库内写法用 EX_UNWRAP / EX_TRY 宏族
if (!model.add<nn::Linear>(128, 10)) return 1;
auto pred = model.forward(input);                       // engine 在 Model 内自动传递
if (!pred) return 1;                                    // 失败即 Result 错误，不带异常
```

<details>
<summary>准备训练数据（MNIST / 文本语料）</summary>

- MNIST：从 [Releases](https://github.com/EthanPeng-2048/neuralnet.cpp/releases) 下载
  `mnist_data` 压缩包，解压到 `datasets/mnist_data/`（`train.csv` / `test.csv`）。
- 文本语料：`scripts/` 下的 `download_*.py` 脚本；GPT 训练数据统一为 `.nndataset`：

  ```bash
  ./build/dev/tokenizer_train corpus.txt --vocab-size 10000 --output my_bpe.nnvocab
  ./build/dev/dataset_gen corpus.txt --vocab my_bpe.nnvocab -o corpus.nndataset
  ./build/dev/text_train corpus.nndataset --gpu
  ```

</details>

## 为什么选它

| 亮点 | 说明 |
|------|------|
| **从零实现，全程可读** | 计算引擎、表达式 DSL、运行期 JIT 算子生成（`.nnk` 缓存）、Vulkan 后端、BPE 分词器、训练循环全部自研——想搞懂"框架底层发生了什么"，每一层都有源码与文档 |
| **CPU / Vulkan GPU 双后端** | 同一套模型代码切换后端；GPU 侧表达式折叠成 `ExprSpec` 后**按结构 key 运行期现编 kernel**（首次执行落 `.nnk` 缓存，`nn::model_warmup()` 可预热）；f16 混合精度 |
| **C++26 抽象层 header-only + 双引擎 .so** | 消费侧只 include 抽象层头 + 工厂 + 链 `libnn-cpu.so` / `libnn-gpu.so`；`FetchContent` / `add_subdirectory` 接入；零手动内存管理 |
| **训练 + 推理闭环** | MLP / CNN / ViT / Transformer / GPT；优化器目录由 `nn::optimizer_names()` 提供（真源 = `kOptimizerTable`，含 SGD / Adam / AdamW / Muon 与量化状态变体）；`.nnpkg` 训练包跨设备复现；桌面 GUI 与**浏览器控制台**（`gui_web/`，零第三方依赖，日志可回放） |
| **RL 与可组合训练** | GAE、REINFORCE/PPO/GRPO、具名多输出、多模型 Session 与可替换 rollout pipeline |
| **严谨的工程口径** | 数值梯度自检、CPU/GPU 位级一致门禁、可引用的研究档案（每个结论带证据 + 重跑命令 + 边界，见 [`research/`](research/README.md)） |

## 开发分支现状

训练包仅复用通过清单及数据校验的已有目录，不清空不匹配目录；显式恢复失败直接报错，不静默新训。模型保存采用原子替换。GPT 共享 K/V 与激活卸载不兼容，明确拒绝。详见 [训练包使用](docs/usage/04-train-package.md) 和 [训练/恢复指南](docs/usage/02-quickstart-train-infer.md)。

默认训练入口仍采用常规逐层路径；开发分支提供显式启用的整步训练图实验。

| 能力 | 当前边界 |
|---|---|
| 整模型捕获与重放 | 固定形状 FP32；记录现有前向及反向，换批重绑参数、梯度与输入；暂非通用自动微分。 |
| 整步训练图 | MNIST 与文本共用捕获入口；FP32 稀疏/稠密交叉熵、已验收的 Adam/AdamW、SGD/Momentum、微批累积与裁剪；MSE 通过声明式计划用例。已匹配分桶重放，未匹配形状在执行前回退。 |
| 临时显存规划 | 帧内按生存期复用；可选 Vulkan 跨帧缓存，围栏完成后才复用。参数、优化器状态和逃逸值独立。 |
| 尚待完成 | 任意模型自动微分、全图自动分块/融合、Vulkan 命令缓冲重放、整步图的混合精度、重算与卸载覆盖。已实现部分高层张量自动微分与通用捕获，尚非全功能训练编译器。常规路径不因此受限。 |

CPU 与 Vulkan 的 GPT、MNIST 小型 FP32 样例已做百步状态对拍；可复现策略与同设备逐层路径逐字节一致。40HX 的 G2 同构建小样本逐层/整步耗时中位数为 GPT 3.694/3.066 ms、MNIST 2.835/1.413 ms（含异步损失回读收益、排除首次捕获编译）。G3 是独立计时，不将不同轮次的收益直接叠加。见 [G2 实测](research/training-step-graph/UPDATE.md)、[G3 显存实验](research/training-step-graph/WORKSPACE.md) 与 [实施台账](docs/internal/40-training-step-graph.md)。这里描述开发分支能力，不代表新发行版或任意模型/设备的性能承诺。

## 它不做什么

诚实设定边界，避免不匹配的预期：

- **当前单机训练**：以单机单卡/CPU 为主，尚无多机多卡、模型并行或流水线并行；
- **性能按同机同配置实测**：历史发布基准中的 GPT f32 步耗时差距约 **1.2×**（同卡同配置 GPT d64 复测
  ≈65–67 ms/step vs torch 53.5，见 [v1.18.0 release notes](docs/release-notes/v1.18.0.md) §1.3；
  [基准报告](docs/benchmarks/2026-11-12-vulkan-vs-torch.md) 采集时为 2.03×），
  本项目的价值在**可读、自研、可嵌入**，不是 benchmark 榜单；
- **尚非 Python 生态替代品**：实验性训练图捕获的是现有反向，不是通用 autograd；当前没有 pip 包，不承诺 ONNX 或第三方 checkpoint 兼容；
- **当前 GPU 后端为 Vulkan**：没有 CUDA/Metal 后端；部分精度路径（全 f16 训练）有已知数值限制，
  现状见 [`research/`](research/README.md) 与 [多精度文档](docs/development/05-mixed-precision.md)。

## 文档

**总索引见 [`docs/README.md`](docs/README.md)**（按读者分册）。最常去的入口：

| 我想… | 去看 |
|-------|------|
| 跑通训练/推理（CLI + GUI） | [docs/usage/02-quickstart-train-infer.md](docs/usage/02-quickstart-train-infer.md) |
| 用浏览器界面跑（`gui_web/`） | [docs/usage/09-web-ui.md](docs/usage/09-web-ui.md) |
| 用 C++ API 写自己的模型 | [docs/development/02-cpp-api-manual.md](docs/development/02-cpp-api-manual.md) |
| 把库嵌进自己的工程 | [docs/development/01-cmake-integration.md](docs/development/01-cmake-integration.md) |
| 了解架构与数据流 | [docs/introduction/01-architecture.md](docs/introduction/01-architecture.md) |
| 整步训练图的当前边界与验收 | [docs/internal/40-training-step-graph.md](docs/internal/40-training-step-graph.md) · [research/](research/README.md) |
| 引用本仓的实测结论 | [research/README.md](research/README.md) |

## 依赖

| 组件 | 要求 |
|------|------|
| 编译器 | **GNU 驱动 Clang**（C++26）。`src/` 全量走 C++ 模块（`--precompile` + `-fmodule-file`），**GCC / cl.exe / clang-cl 无法构建本仓**，见 [CONTRIBUTING.md](CONTRIBUTING.md) §1 |
| 构建 | CMake ≥ 3.30 + Ninja（预设：`cmake --preset dev` 等，见 [CMakePresets.json](CMakePresets.json)） |
| 标准库 | 跟随编译器默认选择，但**编译与链接两侧必须一致**（否则链接期大量 `std::__cxx11::*` 未定义） |
| GPU（可选） | Vulkan SDK；无 GPU 用 `--preset cpu` 纯 CPU 构建 |
| GUI（可选） | 桌面 GUI：Python 3.10+ + `pip install customtkinter pillow`；浏览器控制台 `gui_web/` 只需要 Python 标准库 |

<details>
<summary>项目结构</summary>

```
neuralnet.cpp/
├── include/neuralnet.cpp/   ← 消费侧头（nn.hpp 统一聚合入口）
├── engine/                  ← 子模块 compute.neuralnet.cpp：抽象层头 + 双引擎实现（LGPL）
│   ├── abstraction/include/ ←   MIT 抽象层：ComputeEngine 接口 / Tensor / expr DSL / 工厂
│   ├── engine/include/      ←   LGPL 引擎实现 + 运行期 JIT 生成器（libnn-cpu.so / libnn-gpu.so）
│   └── engine/shaders/      ←   GPU 手写原语 shader（matmul / scan / trit_pack 等）
├── src/                     ← 可执行入口：mnist/text 训练与推理、tokenizer、数据集工具
├── docs/                    ← 文档总索引（docs/README.md）：usage / development / contributors / internal / history
├── research/                ← 可引用的研究档案（定义基线 / 实测结论 / 明确标注的 TODO）
├── gui.py                   ← 图形化操作界面（CustomTkinter）
├── gui_web/                 ← 浏览器控制台：本地服务端 + 页面（零第三方依赖）
├── datasets/ · pretrained/  ← 训练数据 · 预训练模型
├── scripts/ · bench/ · compare_with_torch/  ← 数据脚本 · 基准测试 · torch 对拍
└── CMakePresets.json        ← 预设构建（dev / portable / cpu / probes ...）
```

</details>

## 参与

- **用库遇到问题**：提 issue，附最小复现与构建环境（编译器版本 + preset）。
- **想贡献代码**：入口是 [CONTRIBUTING.md](CONTRIBUTING.md)（构建、测试口径、PR 自查清单）；
  改代码前先读 [C++ 开发规范](docs/contributors/cpp-standards.md) 与 [踩坑警示录](docs/contributors/pitfalls.md)。
- **维护者**：@EthanPeng-2048。发布与版本号规则见 [release-policy](docs/contributors/release-policy.md)
  （**版本号由人提出，agent 不得擅自发布**）。
- 所有参与方须遵守 [行为准则](CODE_OF_CONDUCT.md)。

## 许可证

主仓 [LICENSE](LICENSE) 为 MIT License；引擎子模块分别保留 [MIT 抽象层许可](https://github.com/neuralnet-cpp-dev/compute.neuralnet.cpp/blob/dev/LICENSE.MIT) 与 [LGPLv3 实现许可](https://github.com/neuralnet-cpp-dev/compute.neuralnet.cpp/blob/dev/LICENSE.LGPLv3)，以各自文件及源码声明为准。主仓许可证不替代引擎或其他依赖的许可证。

> **数据集说明**：`scripts/` 的下载脚本从第三方获取数据（TinyStories、OpenWebText、中文 wiki 等），数据集各自持有独立许可证，请自行遵守其条款。

## 🤖 AI 工具致谢

本项目的部分代码由 AI 辅助生成，当前使用：DeepSeek V4 / V4.1、Mi Mimo v2.5 / v2.6、
Qwen3.8、VS Code Copilot、ChatGPT Codex。AI 仅作为辅助工具，代码所有权与最终版权
归 EthanPeng-2048，适用许可证以各仓库与源码声明为准。
