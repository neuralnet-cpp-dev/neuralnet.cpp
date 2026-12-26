# 修复轮共识简报（每个修复 agent 必读）

本文件由主 agent 下发，统一本轮所有修复的裁定口径。**凡与本简报冲突的局部判断，以本简报为准**；若你认为简报某条判断有误，写进报告，不要擅自偏离。

## 0. 你的唯一任务来源

- **你的条目清单**：`audit-report/parts/<分片>.md`（主 agent 在任务里点名）。逐条按报告给出的 `文件:行号` 打开**当前工作区**代码核对：行号可能漂移，个别条目可能已被修掉或不再成立——这三种情况都要在报告里说明，不要凭行号盲改。
- 总体报告 `audit-report/全仓库审查报告-通用AI编程规范.md`（244 KB）只在需要跨分片背景时按需检索（用 grep/offset 读局部），**不要整篇通读**。
- 项目规范正文：`AGENTS.md`（§4 分层、§5 铁律、§7 表达式/JIT）、`docs/contributors/documentation-standard.md`（写文档前必读）、`docs/contributors/cpp-standards.md`（写代码前必读）。

## 1. 全局裁定（本轮统一口径，不得自行另立）

1. **错误宏族真名 = `EX_*`**（真源 `exstl/include/exstl/error_macros.hpp`：`EX_TRY` / `EX_TRY_MSG` / `EX_TRY_CHECK` / `EX_UNWRAP` / `EX_EXIT` / `EX_FAIL` / `EX_ASSERT_ALWAYS` / `EX_FATAL`）。代码现状全量 `EX_*`。
   → 文档、注释、迁移工具一律对齐 `EX_*`；**不要**在 exstl 里新增 `NN_*` 别名，也不要把文档写成"NN_* 与 EX_* 互为别名"。
2. **已删机制只写当前状态。** 下列机制已于 2026-11-08（P3/D4）整体删除，任何文档/注释都不得再以**现役机制**描述：构建期 AOT 融合注册表、`scan_exprs`、per-layer dry-run 登记、`fused_registry.hpp` / `fused_generate.hpp`、`NN_EXPR_SCAN`、`nn_enable_gpu_fusion()`、构建期 glslc 步、PCH（`NN_ENABLE_PCH`）、`NN_ENABLE_MODULES`。
   现行口径 = 运行期 JIT 按纯结构 key 现编 → `.nnk` 缓存；`nn::model_warmup()` 预热；模块构建无条件。
   → 删掉不成立的描述后**不要**改写成历史叙事（"曾经……现已删除"这类句子**也不许**写进 `docs/` 普通文档）；只写现状。确有归档价值的原文，写进你的报告，由主 agent 统一归档到 `docs/history/history.md`。
3. **优化器名单唯一真源 = `include/neuralnet.cpp/compute_optimizer.hpp` 的 `kOptimizerTable`**（RV-04）。任何需要"优化器名集合"的地方一律 `nn::find_optimizer` / `nn::optimizer_names()` 查表，**禁止手写名单**。
4. **文档规范**：改 `docs/` 前先读 `docs/contributors/documentation-standard.md`（头部模板 / 状态词 / 禁用历史性记载 / 机器审查口径）；改完必跑 `python scripts/doc_audit.py`（只读审计，允许运行），必须零 FAIL。新增内容不得带"本次修复 / 审查整改 / 第几轮"之类过程叙事。
5. **代码铁律**（AGENTS §5，违者返工）：无 `throw`/`try`/`catch`；无 `new`/`delete`/裸指针所有权；错误 = `Result<T>` + `EX_*` 宏族（手写 `auto r = f(); if (!r) return std::unexpected(r.error());` 一律改宏）；铁律 #12：L2+（Layer/Loss/Optimizer/Model 头）不得出现 `Matrix`/`MatrixT` 与 Matrix 型 I/O 动词；`//` 注释内不得出现反斜杠；注释只解释"为什么"，不写"改了什么/为哪个任务改"。
6. **数值不变原则**：除审查报告明确要求（如 `PatchEmbedding` 改走 `im2col`/`col2im`）之外，任何重构必须**保持数值逐位不变**（不改求和/归约顺序、不改表达式累加序、不改参数初始化顺序）。若某条修复无法避免数值序变化，必须在报告里显著标注"锚点需重测"。

## 2. 硬性禁止

- **禁止运行 `cmake` / `ninja` / `ctest` 及任何构建命令**；禁止写 `build/`、`build-engine-ci/`。回归构建由主 agent 统一做（并行构建会互相破坏）。
- **禁止任何改变仓库状态的 git 操作**（commit / checkout / reset / stash / add / clean / push）。只读 git（`status`/`diff`/`log`/`show`）可以用。
- 禁止按"看起来像"批量替换：每条都要读到实际代码再改。大范围机械替换（正则跨文件）必须先用 `-DryRun` 或先列清单核对，再执行。
- 禁止改动你被分配文件集合之外的文件（需要跨界改动时写进报告，由主 agent 协调）。
- 禁止创建新文件（除非某条修复本身明确要求创建，且该条在你的任务里）。
- 禁止修改 `audit-report/`（审查报告是基线证据，只读）。

## 3. done 标准与报告格式

**done 标准**：分片里属于你文件集合的**每一条 P0/P1/P2 都已处理**——修好，或给出"不应修/应豁免"的项目规范依据，或写明被他人文件阻塞。P2 也不许静默跳过。

完成后回复一份结构化小结（≤500 字）：

```
## 已修
- P0: n 条；P1: n 条；P2: n 条（按文件数一行概览即可）
## 未修 / 判定不改（逐条一行）
- <文件:行> — 原因（引用规范原文或阻塞点）
## 跨文件依赖请求
- <需要在哪个文件做什么>（主 agent 协调）
## 数值序变化警示
- 无 / <条目 + 影响面>
## 已跑验证
- <命令 + 结果>
```
