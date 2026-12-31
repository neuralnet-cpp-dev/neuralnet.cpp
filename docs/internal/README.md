# internal/ —— 项目开发者内部工作区

> **本分册写给项目开发者**（改这个库的人），不是给调用者的。
> 调用者要看的开发文档在 [`../development/`](../development/)；历史归档在 [`../history/history.md`](../history/history.md)；
> 贡献者/作者的**规范与治理**（C++ 规范、踩坑警示录、文档规范、发布规则）在 [`../contributors/`](../contributors/README.md)。
> **读者**：项目开发者（改这个库的人）。本分册定位见 [`README.md`](README.md)；历史归档在 [`../history/history.md`](../history/history.md)。
> **状态**：现行。

## 这里的文档怎么组织

- **一件事一篇**：设计稿（含未实施部分）、路线图与裁定、现状盘点、未修故障、审查/评审整改立项。
  **长期规范不放这里**——编码规范 / 踩坑 / 发布规则属"长期真源"，在 [`../contributors/`](../contributors/README.md)。
- **裁定与计划分家（2026-10-15 起）**：**裁定台账**（要不要做 / 条件触发 / 不做 + 验收口径）住
  [`18-roadmap.md`](18-roadmap.md)；**执行计划**（先做哪个 / 第一步动作 / 并行与工时）一律**单独成文**，
  18 号只留指针（当前执行排序 = [`27-execution-plan.md`](27-execution-plan.md)，专项方案 = `31` / `26` / `04` / `25` / `28` / `29`）。
  新增内容先判断属于哪一类：能二值化成"做/不做"的进 18，只描述顺序与动作的进 27。
- **允许带进度状态**（✅ 已实施 / ⏳ 待做 / ❌ 已否决），但**不写历史叙事**——
  演进过程、被否决方案的理由、旧数字一律进 `../history/history.md`。
- **编号 = 稳定台账 ID**（文档规范见 [`../contributors/documentation-standard.md`](../contributors/documentation-standard.md) §1）：
  **新增接当前最大号，永不重排**，缺号是历史正常痕迹（`05`–`11`、`13`、`15`、`16`、`20`、`25`
  要么留在 `development/`、要么已删除/搬去 `contributors/`/并入 `history/`）。

## 分类与索引

### 立项 / 计划 / 台账（先看这些）

| 文档 | 何时读 |
|------|--------|
| [`35-modules-migration-implementation.md`](35-modules-migration-implementation.md) | **src/ 全量 import 化与 AOT 收集 → JIT 预热实施文档（只读，用户提供）**：P0–P6 分阶段任务、验收门 A–G、D1–D9 清单；配套台账 = 36 号 |
| [`36-compromise-ledger.md`](36-compromise-ledger.md) | **模块迁移妥协式设计台账（35 号配套，最终验收门 G 前必须清零）**：为解锁验收门引入的绕行（optimizer=f16 跳录制 / NN_NO_GRAPH 旁路 / 诊断改道 / A/B 残留）逐条登记 + 消灭方案与时机；根因级修复不入表 |
| [`00-code-review-remediation.md`](00-code-review-remediation.md) | **2026-10-11 代码审查整改立项台账**：审查发现的问题逐条立项（现象/证据/根因/方案/验收/优先级） |
| [`37-review-remaining-items.md`](37-review-remaining-items.md) | **11-02 / 11-09 两轮全库审查的剩余项台账**：**四项已全部处置完毕（2026-11-10）**（#P13 否决 / #P10-③ fold 后收尾落地 / 注释修正 / Linux `.so` 消费方录制 WSL 实机复验 P10-④ 10/10）；原两份审查报告已移除（归档见 `docs/history/history.md`） |
| [`18-roadmap.md`](18-roadmap.md) | **"某件事该不该做"的唯一入口**：未来 6–12 个月方向 + 未完成项**裁定**台账（做 / 条件触发 / 不做）+ 验收口径 + 现状实测；**§4.5 P4 = 持续优化方向**（性能利用率 / 算子性能 / 显存开销 + API 易用性与 Fold 自动化扫描）。**不含执行计划**（见下一行） |
| [`27-execution-plan.md`](27-execution-plan.md) | **执行计划（优先级象限）**：把 18 号 §3/§4/§6 与 00 号 RV 台账里当前可动手的项排成"先做哪个"（重要×简单四象限 + 第一步动作 + 串行依赖）——**想知道"下一个先做哪个"读它** |
| [`38-model-level-fusion.md`](38-model-level-fusion.md) | **Model 级融合试点设计（P4-5，状态 TODO）**：首跑/手动捕获一次 model forward/backward → 训练步只执行模型级融合计划；结构障碍草案（写穿建模 backward 缓存、录制内归约、分段预算）+ 四期计划 + 验收口径 |
| [`40-training-step-graph.md`](40-training-step-graph.md) | **整步训练图实施方案/验收台账**。G0–G3 已验证，G4 部分覆盖，B01–B03/C01/C02 的已验证子项见 [研究档案](../../research/training-step-graph/UPDATE.md)。全图自动分块、融合和调优仍待验收。 |
| [`41-unified-semantics-audit.md`](41-unified-semantics-audit.md) | **统一语义与单一训练路径架构审查**：已确认的原则、源码证据、整改及强制验收门禁；继续 40 号前必读 |
| [`42-training-implementation-handoff.md`](42-training-implementation-handoff.md) | **训练图与统一语义实施及验收手册**。按 40、41 号拆分未完任务，含禁止设计、可复现实验、证据与接力模板。 |
| [`39-dataset-streaming.md`](39-dataset-streaming.md) | **流式数据集加载设计（P2-4 后半，状态 TODO）**：`doc_index` 零 IO 反演 token 前缀和 + `kvrec` 提供的只读映射（`MappedFile`）→ 启动 O(1)、内存交给页缓存；nn 侧 `TextCorpusMode` / `TextCorpusView` 两后端 + 单一装配实现 + **异步预取（P1.5）** + 逐位对拍门禁 |
| [`32-trainer-skeleton-and-openspec.md`](32-trainer-skeleton-and-openspec.md) | **领域无关训练骨架（RunDriver）与开放模型规格（ModelSpecBase）RFC**（已实施）：TrainState/BatchSource/RunDriver 分层 + ModelSpecBase 多态规格（issue #39/#26） |
| [`26-f16-speedup-plan.md`](26-f16-speedup-plan.md) | **f16 提速 + 两套 f16 计划**：F4 存储路径提速已收口；§8 分 A/B 两条路线——**A = 标准 `--f16`（参考 PyTorch AMP，补动态 loss scaling/master weights）**；**B = 全流程真 f16（B-Mem 无 f32 持久态；capable 设备的 B-Arith 零转换）**。**§8.B.7 汇总 SR / GradientStabilizer / ECO / Unit Scaling / Peri-LN / attention δ 修复的外部证据与 R2.5 落地顺序**。A 是推荐默认，B 是实验/性能目标 |
| [`04-memory-optimization.md`](04-memory-optimization.md) | 显存优化计划：L1 激活重计算（已实施）/ L2 内存池归还（已实施）/ L3 远期 |

### 现行设计 / 总纲（改对应模块前读）

| 文档 | 何时读 |
|------|--------|
| [`17-unified-tensor-engine.md`](17-unified-tensor-engine.md) | Tensor / ComputeEngine / MemoryPool 底层总纲（M1–M6 已实施；M7 未立项）：访问不变量、InitSpec、批量读写、Matrix 降级、内存契约、`import`、Layer 删 engine 形参 |
| [`33-kernel-cache-and-engine-decouple.md`](33-kernel-cache-and-engine-decouple.md) | **ComputeEngine 解耦与可移植算子缓存（`kernels.nnk`）**：`.nnk` 是运行期 JIT 算子缓存（非部署代码模块），`K=生成器版本+expr_spec_key → V=SPIR-V`，KVRecord v2 承载、存系统缓存目录；引擎 miss 经版本化生成器 `.so`（内嵌 glslang）现编；warmup 驱动、无闭合世界注册。定稿定位 + Phase 1（KVRecord v2 容器）验收口径 |
| [`34-engine-link-abi-boundary.md`](34-engine-link-abi-boundary.md) | **ComputeEngine link 阶段 C ABI 边界清单（Phase 3 第一步，立项）**：`libnn.so` 只编具体引擎 + 手写原语 + 生成器；DSL/Layer 模板留 header。边界协议 = 不透明句柄 + 序列化载荷（STL 不跨界）；`nnn_api.h` 入口清单 + install 布局 + LGPL 验证口径。动拆分代码前先读 |
| [`02-operator-fusion.md`](02-operator-fusion.md) | 算子融合全篇（归约语义 IR → 表达式录制 → matmul 参与融合 → 跨 kernel 自动融合）：改融合/IR 前必读 |
| [`03-ir-optimization.md`](03-ir-optimization.md) | IR-A/B/C/D 优化链设计（IR-C = 图 IR + `begin_expr/end_expr` 融合分析） |
| [`19-unified-dataset.md`](19-unified-dataset.md) | 统一数据集（`.nndataset` / `.nnvocab` / KVRecord v2）格式与 `nn::Dataset`；**P2b 起含样本层**（`dataset_samples.hpp`：存储单位 = doc、训练单位 = 样本/窗口，`step` 是派生量） |
| [`21-quantized-weights.md`](21-quantized-weights.md) | 三值（1.58-bit）量化权重与 `BitLinear`：`Precision::T1_58`、按槽能力声明、打包 GEMM |
| [`22-bitnet-2b4t-architecture.md`](22-bitnet-2b4t-architecture.md) | BitNet b1.58 2B4T 的结构对齐：SubLN / GQA / tied embedding（与 21 号正交） |
| [`23-library-design-cleanup-and-model-file-roles.md`](23-library-design-cleanup-and-model-file-roles.md) | 库级违规设计清理：模型文件角色（`.nnmodel` / `.nnckpt`）+ 参数形态协议 + 引擎能力体系 |
| [`28-lifecycle-v3.md`](28-lifecycle-v3.md) | **生命周期 v3（2026-10-20 立项）**：删 `EngineId`/`stamp_`/`adopt`/`bound`/`NN_BIND_DEBUG`，设备域从存储派生（统一 CPU/GPU 域）；P0/P1/P3/P4 + CPU 独立轨道 P-CPU。改生命周期/Tensor/引擎绑定前读 |
| [`29-session-architecture.md`](29-session-architecture.md) | Session 层历史与所有权设计：Model + Optimizer 同生共死、`InferenceSession` / 通用 `TrainingGroupSession` 占位；`RLTrainingSession` 不是核心类型。P2b 的训练状态归属已由 30 号修订 |
| [`30-training-session-step.md`](30-training-session-step.md) | **TrainingSession 单步协议（已实施）**：Session 接收 micro-batch、内置梯度累积、按 global batch 有效单位归一化并完成一次 optimizer update；`batch_size` 是理论 batch；Loss mask 固化在 Sample；epoch/lr 曲线/评估/运行态 `TrainState` 归 `TextTrainer`。改训练入口前读 |
| [`31-rl-training-primitives.md`](31-rl-training-primitives.md) | **RL 与通用训练基础设施（✅ 已实施）**：具名多输出、schema 化 experience、可组合 policy objectives、通用多模型 Session 与可替换编排；落点/门禁见 §11 |

### 现状盘点 / 故障台账

| 文档 | 何时读 |
|------|--------|
| [`12-compute-engine-inventory.md`](12-compute-engine-inventory.md) | 引擎接口现状盘点（复现：`bench/doc_inventory.ps1`）：virtual 方法数、Layer 直调分类、两套 CPU 求值机制、ctest 计数 |
| [`14-f16-stable-gpu-loss-frozen.md`](14-f16-stable-gpu-loss-frozen.md) | **已修故障报告（根因已订正）**：GPU `--precision-stable f16` 训练 loss 打印冻结——真因 = CE 的 `(1,1)` 归约输出按 f16 落盘溢出（不是回读链） |
| [`24-f16-training-defects.md`](24-f16-training-defects.md) | **f16 训练缺陷台账**：全 f16 NaN / loss 冻结 / `--f16` 降速——含报告核对与立项 F1–F7（F5 = 可训练性已完成；**F6 = 真 f16（Plan B）**；**F7 = 标准 `--f16`（Plan A）**） |

## 相关（相邻分册 / 总档）

| 想去哪 | 文档 |
|--------|------|
| 贡献者/作者规范（C++ 规范 / 踩坑 / 文档规范 / 发布规则） | [`../contributors/README.md`](../contributors/README.md) |
| 全仓历史归档（演进 / 勘误 / 否决 / A-B） | [`../history/history.md`](../history/history.md) |
| 总索引与分册定位 | [`../README.md`](../README.md) |
| 性能对比基准 | [`../benchmarks/`](../benchmarks/) |
