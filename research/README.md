# research/ — 可引用的研究档案（定义 / 实测结论 / 待办）

> **读者**：想**引用本仓实测结果**、核对算法定义、或想知道"某个数字是怎么来的、该怎么重跑"的人——包括库外使用者。
> 与 `docs/` 的分工：`docs/` 写"项目**现在**是什么"（见 [`../docs/README.md`](../docs/README.md)）；
> `research/` 写"我们**实测过**什么、结论是什么、边界在哪"，也承载尚在研究中的算法定义与待办。
> 全仓的历史叙事在
> [`../docs/history/history.md`](../docs/history/history.md)，这里只放**自包含的研究报告 + 可重跑的脚本/数据**。

## 1. 怎么读 / 怎么引用

每条**实测研究**都按同一口径组织，引用效果结论时请**连口径一起引用**：

* **结论**——一句话、带数字与样本量（例：`99.34% ± 0.049, n=5`，而不是"约 99.3%"）；
* **证据**——什么数据 / 多少轮 / 什么设备；
* **重跑**——从零复现的入口命令（不需要读源码）；
* **边界**——"本实测**不能**说明什么"（每条都单列一节，请勿跨边界外推）。

算法定义基线可以没有效果数字，但必须引用源码版本并区分“机械事实 / 设计意图 / 未验证主张”；
尚未执行的研究必须标为 `TODO`，不得写成结果。

两个通用注意事项：

1. **单轮差异不要当结论**：轮间 std 常在 0.05 个百分点量级；凡未标 `n=` 的数字都是单轮。
2. **设备/口径必须一起写**：本仓的 GPU 结论多来自 CMP 40HX（Windows / clang）；换卡
   （尤其无 `shaderFloat16` 的 Maxwell 卡）可能落到不同的 f16 路径。

## 2. 结论索引

> **证据等级**：标为“实测”的条目可引用为结果；标为“定义基线”的条目只说明当前实现；
> 标为“TODO”的条目**不可**引用为效果结论。

### 2.1 [`mnist/`](mnist/README.md) — MNIST：模型尺寸 / 训练超参 → 准确率

* **结论（可引用）**：**743 KB 的 CNN（Conv16k5+Pool → Conv32k5+Pool → FC256 → FC128 → 10，
  BatchNorm@conv）在 MNIST 上 5 轮独立运行均值 `99.34% ± 0.049`（99.26~99.38）**，
  训练成本约 114 s/轮（GPU，18 epoch）。推荐超参：
  `adamw / wd=1e-3 / lr=3e-3 / cosine + warmup 3 / batch 128 / 18 epoch`。
* **证据**：41 轮确定性广度扫描（模型尺寸 × lr × optimizer × wd × batch × 精度）+ 聚焦筛选 +
  5 轮确认。汇总表 [`results/REPORT_TABLES.md`](mnist/results/REPORT_TABLES.md)、逐 run 明细
  [`results/all_runs.csv`](mnist/results/all_runs.csv)、图
  [`results/charts/*.svg`](mnist/results/charts)、聚焦实验
  [`results/focus_cnn/REPORT.md`](mnist/results/focus_cnn/REPORT.md)。
* **重跑**：`cmake -B build_rel -G Ninja -DCMAKE_BUILD_TYPE=Release` → MNIST 报告 §6「复现」
  （含 `scripts/focus_cnn.py --stage screen/confirm/report` 与广度扫描口径）。
  权重不进仓，理由与「从零重训」的命令见 [`models/README.md`](mnist/models/README.md)。
* **边界**：见该报告 **§5.1「本实测不能说明什么」**——结论**不能外推到更难的数据集**；
  CLI 无 `--seed`，单轮差异（<0.1 pp）不当结论，能站住的只有「743 KB 稳定到 99.3 级」；
  本报告只量准确率与体积，不含吞吐/显存；训练时间为单卡单次观察值。工程细节（未跑完的扫描组、
  "训练中日志别当结果"）见该报告 §7。

### 2.2 [`f16_weight_decay/`](f16_weight_decay/REPORT.md) — GPU `param=f16` 训练 loss 中途回弹的根因

* **结论（可引用）**：`--precision-param f16` 下 AdamW 的权重衰减写回 `p *= (1-lr·wd)` 走融合
  shader 的 `float16_t(...)`（SPIR-V `OpFConvert`），**在实测驱动上按"向零截断"舍入**：该差值
  远小于 1 ULP，正确舍入应为恒等，截断则**每 optimizer step 恰好掉 1 个 f16 网格步**
  （与 lr 无关，只要 wd>0）→ 权重以 ≈0.07%/步衰减，数万步后下溢为 0 → loss 回到 `ln(V)=9.01`。
* **现状**：**根因已修**——`expr_glsl_gen.hpp` 的 f16 写出改为 `glsl_f16_store()`
  （`float16_t(nn_f16_rne(v))`，整数位运算做精确 RNE）。⚠ 报告里建议的 `packHalf2x16`
  **实测同样截断**（Vulkan-Docs #1825），最终没有采用它。
* **证据**：现场模型张量解析 + 同数据 A/B 隔离 + 收缩量的定量性质 + 最小探针
  （[`decay_probe.cpp`](f16_weight_decay/decay_probe.cpp)）+ SPIR-V 反汇编 + 时间线对账。
* **重跑**：报告 §7.2「重建探针」/ §7.3「复现实验组」。
* **边界**：舍入模式是**驱动相关**事实（"规范没钉死它"才是规范侧结论）；`wd=0` 或短跑看不到该
  现象——所以"f16 轨迹与 f32 一致"这类旧结论只在 `wd=0/短跑`下成立。

### 2.3 [`ternary_ste/`](ternary_ste/REPORT.md) — 三值 / 二值权重的 STE 训练可行性

* **结论（可引用）**：**用现有公开 API 就能跑通三值 `{-1,0,+1}`（1.58 bit）与二值 `{-1,+1}`
  的 STE 训练，零库改动**：两个探针都把教师权重模式**逐项 100% 还原**
  （三值 1370/1370、二值 2048/2048；MSE 14.21→0 / 20.95→0）。
* **证据**：两个自包含探针 [`poc_ternary_ste.cpp`](ternary_ste/poc_ternary_ste.cpp) /
  [`poc_binary_ste.cpp`](ternary_ste/poc_binary_ste.cpp)（`dsl::compute` + `select` + `rparam` + `matmul`）。
* **重跑**：报告 §1「复现」（本目录自带独立 CMake 入口，`cmake -S research/ternary_ste …`；
  两个程序毫秒级跑完 3000 步）。
* **边界**：**只证明算法路径可行，不证明性能**——全部是 CPU、f32 存储、单层玩具问题。它是
  [`../docs/internal/21-quantized-weights.md`](../docs/internal/21-quantized-weights.md) 的**前置证据**，
  不等于三值整机能力（打包内核 / 精度枚举 / 能力声明是另一条线）。

### 2.4 [`ternary_scale/`](ternary_scale/REPORT.md) — 三值量化的「尺度规则 × 粒度」（D1 裁定依据）

* **结论（可引用）**：三值化 `w → q·τ` 的统计量**必须用 absmean（τ = 组内 mean|w|），不能沿用
  llama.cpp TQ1_0 的 absmax**。三个真实模型一致：absmean 的三值分布携带 **1.567~1.585 bit/权重**
  （≈ `log2 3` 的理论上限），absmax 只有 **0.53~1.29 bit**（GPT 上 absmax 把 77~84% 权重归零）。
  **粒度是次要变量**：absmean 下 tensor / row / blk256 / 128 / 64 的零化率与重构误差相差 ≤2 个百分点。
* **证据**：GPT d128(3.18M) / MNIST ViT d64(198K) / MNIST CNN(108K) 三个真实权重，逐矩阵明细见报告 §3.2。
* **重跑**：探针 [`probe_scale.cpp`](ternary_scale/probe_scale.cpp)（只调公开 API）+ 报告 §1。
* **边界**：只量**权重侧统计量**（零化率 / 重构误差 / 信息熵），**不含任务准确率**；结论是
  "统计量选错会浪费 30%~92% 的存储"，不是"absmean 训练效果一定更好"。

### 2.5 [`rla/`](rla/README.md) — RLA-2 / RAPT：算法定义基线 + 效果研究 TODO

* **定义基线（可引用）**：当前 `RLA-2` 是 ReLU 线性注意力变体：Q/K 经逐头 RMSNorm、RoPE、
  逐元素 ReLU 后，用 `M_t=Σv k'ᵀ`、`z_t=Σk'` 和非负 score 加权 value；训练/推理均为序列长度
  线性的固定状态路径。详见 [`rla/01-what-is-rla.md`](rla/01-what-is-rla.md)。
* **效果结论（当前不可引用）**：质量、长上下文、吞吐、显存与可解释性实验**尚未执行**。实验矩阵、
  消融、统计口径与入库门槛见 [`rla/02-rla-effectiveness.md`](rla/02-rla-effectiveness.md)。
* **边界**：定义文档不是“RLA 优于 GPT”的证据，也不证明学术首创性；正确性测试通过不等于
  模型质量或实际效率。

### 2.6 [`modules-import-nn/`](modules-import-nn/README.md) — `import nn` vs `#include <nn.hpp>` 编译速度

* **结论(可引用,2026-11-01 clang 24 / Linux / -O3 / 纯 CPU)**:**全量 `import nn` 不采纳**——
  热路径 **0.19s**,慢于现行 **ccache 命中 0.01s** 约 **19×**;include 冷 13.58s(前端 12.23 / 后端 1.60),
  module 冷建 BMI 14.85s(一次性,比 include 冷还慢)。**但方向不是否决模块**:改库加载路径的动机
  还有**标准符合性**(库应是 C++20/26 模块形态);真正的提速来自**粒度导入**——按功能域拆窄模块
  (`nn.tokenizer` 库内闭包仅 12 头 vs 全库 200+ 头)、消费者只 `import` 所需域,而非全量塞进一个巨型 BMI。
* **证据**:n=3 取 min;`nn.pcm` **86.3 MB**;BMI 跨 consumer 复用已实测(两个不同 consumer
  复用同一 PCM 均 0 error)。报告 `modules-import-nn/README.md`(四段式,含踩坑)。
* **重跑**:`cd research/modules-import-nn && ./measure.sh`(clang++ 24 / -O3 / 纯 CPU;
  `-DNN_ENABLE_PROBES` 无关,纯编译计时)。
* **边界**:仅 clang+libstdc++,未测 MSVC/libc++;未验证 `import` 与 `include` 的运行时数值等价。
  **全量 import 已否决;粒度拆分已落地**(见下)。
* **落点**:全量 `import nn` 不进主线;**粒度导入已随主线落地(2026-11-01)**——按功能域拆
  薄接口模块(全局片段文本包含域头 + `export import` 依赖链),消费者只 `import` 所需域。
  当时实测**不是提速路径**(价值 = 标准符合性 + 精确依赖),该结论保持。**现状**:模块构建
  已**无条件**(无开关)、13 个域全部薄模块化、`src/` 全量 import 化、共享 PCH 已删——
  演进细节与当前口径以 `modules-import-nn/README.md` §6 头部的 P5/P6 更新条与
  AGENTS §2/§3(模块行) 为准,本段只记录当时的落点结论。

### 2.7 [`dataset_load/`](dataset_load/REPORT.md) — `.nndataset` 启动成本与取数路径（流式加载立项依据）

* **结论（可引用）**：`.nndataset` 的启动等待是**加载实现**问题而非格式问题——`load_text` 对每 token 做一次
  8 字节 `istream::read` + 三次 `push_back`，`tinystories_full`（3.64 GB / 450,239,458 tokens）实测
  **195–321 s、常驻 7514 MB（17.50 B/token）**，而同文件**顺序读满仅 21.75 s**（约 90% 时间在 CPU）；
  `fineweb_edu_en_10000mb`（19.95 GB / 2,489,338,489 tokens）外推 **约 18–30 min + 约 43.6 GB**。
  `doc_index` 可**零 IO 反演**每 doc token 数（2.1M docs / **9–10 ms**，与 `load_text` 计数逐值相同；
  逐 doc seek 读块头要 76.8 s）。随机窗口取数：`ifstream` seek+read **3.107 ms/batch（97.1 µs/window，
  页缓存热了也一样）** vs 只读内存映射 **0.027 ms/batch（0.84 µs/window）**。
* **证据**：单机（Windows / 64 GB / 顺序读 167 MB/s / clang++ 23）两个真实数据集 + 探针
  [`dataset_load/probe_dataset_load.cpp`](dataset_load/probe_dataset_load.cpp)；逐步数字见报告 §2。
* **重跑**：报告 §3（`open` / `load` / `index` / `scan` / `stream` / `mmap` / `sha` 七个模式，一条 clang++ 命令构建）。
* **边界**：只量宿主侧装配（不含训练 step）；未覆盖 `loss_scope=assistant`、冷盘随机访问、Linux 映射与非 x64；
  映射失败环境仅作设计约束记录。**落点**：[`../docs/internal/39-dataset-streaming.md`](../docs/internal/39-dataset-streaming.md)
  （流式后端 = `kvrec` 提供只读映射 + nn 侧反演索引）。

### 2.8 [`training-step-graph/`](training-step-graph/REPORT.md) — 整步训练图 G0

* **结论**　AMD Radeon R5 240 上，原路径 GPT 和 MNIST 每次更新分别派发 154、40 次，三轮同步窗口的中位数分别为 6.04、2.49 ms/步。
* **证据**　两份任务共享训练会话测试。每份连续更新两步，同卡复跑逐字节一致。另用独立公式复核词表投影、稀疏交叉熵和因果注意力的前反向。[数据与方法分类](training-step-graph/baseline.json)
* **重跑**　按[构建与复跑](training-step-graph/REPORT.md#5-从零复现)准备两个 Release 构建，再运行 `python research/training-step-graph/baseline.py`。
* **边界**　固定样本用于回归。计时来自关闭探针的原路径，显存取设备本地内存池保留量峰值。本 G0 报告不验证跨设备收益、自动微分或整步重放；后者的实测见下方 G2。

### 2.9 [整模型前反向重放](training-step-graph/REPLAY.md)

* **结论**　40HX 上，小型 GPT 仅重放时从 3.73 降至 3.46 ms/步，MNIST 大致持平。两种融合模式保留独立验收。
* **证据**　同一计划在两批不同输入上复用，跟踪确认前反向各一次。可复现模式和原路径快照逐字节一致。
* **重跑**　运行 [model.py](training-step-graph/model.py)，设备、探针和计时参数见[复跑说明](training-step-graph/REPLAY.md#4-复跑)。
* **边界**　固定形状 FP32。本 G1 模式的模型外损失、归一化、优化器与回读由原会话管理；G2 整步实验见下一节。

### 2.10 [交叉熵、梯度累积与 Adam 系列整步重放](training-step-graph/UPDATE.md)

* **结论**　40HX 上 GPT 和 MNIST 各重放 100 步，关闭融合和可复现模式的两份完整状态流都与当前逐层路径逐字节相同。
* **证据**　每步重绑输入与有效单位，分别比对参数、梯度和 Adam 两个矩。跟踪检查每步只提交一个 Adam 表达式段。[核对脚本](training-step-graph/update.py)
* **重跑**　按[构建与复跑](training-step-graph/UPDATE.md#4-复跑)分别执行探针、普通 Release 和独立 CPU 构建。
* **边界**　FP32，支持 Adam 或 AdamW、可选全局范数裁剪和微批累积。[文本尾批分桶及百步对拍](training-step-graph/UPDATE.md#6-g4-训练覆盖)覆盖同一更新中的不同微批大小。

### 2.11 [整步重放的临时缓冲区复用](training-step-graph/WORKSPACE.md)

* **结论**　40HX 上每步瞬态池子分配从 GPT 的 109 次降到 86 次，从 MNIST 的 28 次降到 23 次。
* **证据**　同一构建开关复用，交替运行六轮，每个进程预热 20 步再测 200 步。对比临时池累计申请字节、活跃峰值及同步步耗时。
* **重跑**　[整步核对脚本](training-step-graph/update.py)用 `--memory` 测量帧内复用，追加 `--frames` [单测跨帧缓存](training-step-graph/WORKSPACE.md#5-vulkan-跨帧临时区)。新版相较旧跨帧策略，GPT 和 MNIST 的临时池活跃峰值中位数分别下降了 10.2% 和 1.0%。用 `--compare-frames` 指定旧版构建目录复跑。
* **边界**　固定形状 FP32、小型合成样例。峰值受在途帧数量影响，命令录制成本仍在每步计时内。

## 3. 目录约定

| 入库 | 不入库（可重跑，`.gitignore` 全域忽略） |
|------|------|
| 报告 `*.md`、脚本/探针 `*.py`/`*.cpp`、汇总 `*.csv`、图 `*.svg` | 权重 `*.bin`、日志 `*.log`、中间产物 |

每个子目录是**一次独立研究/排查的自包含归口**（报告 + 脚本 + 汇总数据），互不混写。脚本里的路径
常量按本目录解析（`ROOT` = 仓库根，三层 `dirname`），因此从仓库根或子目录执行都应能跑通。

## 4. 新增一份研究时

1. 建 `research/<主题>/` 并写 `REPORT.md`（或 `README.md`），**结论先行**：开头一段给出可引用的
   结论 + 数字 + 样本量，然后才是过程。
2. 单列一节 **「本实测不能说明什么」**——边界比结论更常被人误用。
3. 给出**从零复现**的入口命令（含构建口径、设备、数据集来源）；原始日志与权重不要进仓。
4. 结论若影响代码/设计决策，在 [`../docs/internal/`](../docs/internal/) 的相应设计稿里引用本报告
   （例：`ternary_scale` → `docs/internal/21-quantized-weights.md` 的 D1 裁定）。
5. 在本文件 §2 加一条索引（结论 / 证据 / 重跑 / 边界 四段式）。

尚未执行的研究可以先用 `TODO` 状态入库，但必须明确：它不提供效果结论，不可被代码/设计稿
当作已有证据引用。算法定义与实测结果应分文件，避免后续把“设计意图”误读成“实测结论”。

### 2.12 [声明式训练与 C01/C02 验收](training-step-graph/UPDATE.md#7-已验证的声明式训练与捕获)

- 共用捕获入口、声明损失与更新、原语记录重放和有序散加的已测范围、验证快照及未完成边界。
