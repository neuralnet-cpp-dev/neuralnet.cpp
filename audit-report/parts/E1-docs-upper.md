# 分片 E1：docs/ 上半（介绍·开发·使用·基准·版本说明）

- 覆盖声明：应审 50 个文件 / 14,393 行（`[System.IO.File]::ReadAllLines` 实测）；实审 50 个文件 / 14,393 行；全部逐行通读（超长文件 `02-cpp-api-manual.md` 1207 行、`03-compute-engine-usage.md` 1742 行、`05-mixed-precision.md` 898 行等均分段读到最后一行）。
- 文件清单核对：应审 50，实审 50，遗漏 0。
- 判据优先级：用户指示（逐文件逐行、100% 覆盖）> 项目侧（`AGENTS.md` §5 铁律 / `docs/contributors/documentation-standard.md`）>《通用规范》。release-notes/`benchmarks/` 按 documentation-standard §2.2/§3.4 豁免头部模板与历史性记载禁令，但仍核对 (a)(c)(e) 维度。
- 行号以当前工作区文件内容为准。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| docs/README.md | 124 | 有发现 | 0/2/1/0 |
| docs/introduction/01-architecture.md | 409 | 有发现 | 0/2/3/0 |
| docs/introduction/02-performance.md | 327 | 有发现 | 0/1/1/0 |
| docs/introduction/03-algorithm-reference.md | 551 | 有发现 | 0/0/2/0 |
| docs/introduction/04-innovative-designs.md | 306 | 有发现 | 0/4/2/0 |
| docs/development/README.md | 56 | 有发现 | 0/0/2/0 |
| docs/development/01-cmake-integration.md | 292 | 有发现 | 0/0/2/0 |
| docs/development/02-cpp-api-manual.md | 1207 | 有发现 | 0/1/1/0 |
| docs/development/03-write-a-custom-layer.md | 374 | 逐行审查通过 | 0/0/0/1 |
| docs/development/04-compute-engine-development.md | 875 | 有发现 | 0/1/6/1 |
| docs/development/05-mixed-precision.md | 898 | 有发现 | 0/3/2/0 |
| docs/development/06-vulkan-backend-map.md | 195 | 有发现 | 0/0/2/0 |
| docs/development/07-engine-ownership.md | 142 | 有发现 | 0/0/1/0 |
| docs/development/08-rapt-algorithm.md | 231 | 有发现 | 0/0/1/0 |
| docs/development/09-custom-layer-ergonomics.md | 249 | 有发现 | 0/0/1/1 |
| docs/development/10-kvrecord-format-spec.md | 98 | 逐行审查通过 | 0/0/0/0 |
| docs/usage/01-quickstart-model.md | 382 | 有发现 | 0/1/1/0 |
| docs/usage/02-quickstart-train-infer.md | 759 | 有发现 | 0/2/2/0 |
| docs/usage/03-compute-engine-usage.md | 1742 | 有发现 | 0/3/4/0 |
| docs/usage/04-train-package.md | 132 | 有发现 | 0/1/2/0 |
| docs/usage/05-consume-as-library.md | 117 | 有发现 | 0/0/1/0 |
| docs/usage/06-reinforcement-learning.md | 337 | 有发现 | 0/1/1/0 |
| docs/usage/07-thread-safety.md | 78 | 有发现 | 0/1/0/0 |
| docs/usage/08-engine-so-guide.md | 150 | 有发现 | 0/0/2/0 |
| docs/benchmarks/2026-09-25-vulkan-vs-cuda.md | 248 | 有发现 | 0/0/1/1 |
| docs/benchmarks/2026-10-06-vulkan-vs-torch.md | 239 | 逐行审查通过 | 0/0/0/1 |
| docs/benchmarks/2026-11-12-vulkan-vs-torch.md | 307 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/README.md | 51 | 有发现 | 0/0/1/0 |
| docs/release-notes/v1.5.0.md | 384 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.5.1.md | 81 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.6.0.md | 187 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.6.1.md | 70 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.7.0.md | 177 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.7.1.md | 37 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.8.0.md | 83 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.8.1.md | 114 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.8.2.md | 103 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.9.0.md | 167 | 有发现 | 0/0/1/1 |
| docs/release-notes/v1.10.0-rc0.md | 148 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.10.0-rc0.1.md | 160 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.10.0.md | 412 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.11.0.md | 157 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.12.0.md | 158 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.13.0.md | 93 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.14.0.md | 211 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.14.1.md | 35 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.15.0-rc0.md | 183 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.16.0.md | 129 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.17.0.md | 162 | 逐行审查通过 | 0/0/0/1 |
| docs/release-notes/v1.18.0.md | 266 | 逐行审查通过 | 0/0/0/1 |

合计：P0 = 0；P1 = 23；P2 = 42；豁免 = 28（时点记录豁免 26 + 项目规范豁免 2）。

## 二、发现明细

### [P1] docs/README.md:105 — `internal/33` 索引行与 AGENTS/该文档实际内容矛盾（维度 e）
索引写"ComputeEngine 解耦与可移植算子缓存（`kernels.nnk`）：AOT 融合注册表解耦为可移植数据文件，引擎运行期加载，C++/Python 共用数据契约（Phase 1 实施中）"。AGENTS §3/§11 对 33 号的定位是"运行期 JIT 算子缓存与引擎解耦：`.nnk` + 版本化生成器 `.so` + `model_warmup()` 预热；论证 AOT 闭合世界 → 运行期 JIT"，且 P3/D4 已删除一切 AOT 注册表机制。索引行的"AOT 融合注册表解耦""Phase 1 实施中"与两侧都对不上。建议按 33 号当前内容重写。

### [P1] docs/README.md:120 — release-notes 索引范围过期（维度 e）
"`release-notes/v1.5.0.md` … `v1.13.0.md` | 覆盖 v1.5.0 → v1.13.0 的全部 tag"——目录实际已有 23 册到 `v1.18.0.md`。调用者按索引会以为最新版本是 v1.13.0。建议改为"v1.5.0.md … 最新（以 `git tag` 为准）"。

### [P1] docs/introduction/01-architecture.md:26,272 — "AOT 融合为主、JIT 兜底"主从关系写反且机制已删（维度 e）
:27 "复杂度来源：…表达式 DSL 和 AOT 融合"；:272 "表达式 | `eval_expr`, `eval_expr_reduce`（AOT 融合 shader 入口；主路径未命中 JIT 兜底）"。P3/D4 起构建期 AOT 收集/注册链整体删除，运行期 JIT 是唯一路径（AGENTS §7/§12）；同文件 :292 自己也写"运行期 JIT（唯一路径）……构建期收集/生成链已整体删除"，前后矛盾。建议统一为"运行期 JIT（`.nnk` 缓存）"口径。

### [P1] docs/introduction/01-architecture.md:292 — commit hash 历史性记载（维度 d，documentation-standard §3.4 / 审查器 H 类 FAIL 级）
"构建期收集/生成链（…）已整体删除（`818a63a`/`cd92ab1`）"——`history/` 之外禁止"已在 commit xxx 删除/修复"式记载。删 hash、留当前事实 + history 指针即可。

### [P2] docs/introduction/01-architecture.md:288 — `expr_registry.hpp` 描述过期（维度 e）
"表达式结构/精度变体登记载体（仅 `NN_EXPR_SCAN` 扫描模式编译…）"——`NN_EXPR_SCAN`/构建期扫描/按签名枚举变体均已删除（AGENTS §7"精度签名不再是构建期集合"）；现该头是抽象层纯接口头。建议按现状改写。

### [P2] docs/introduction/01-architecture.md:278 — 虚方法计数 52 过期（并入汇总条 C）。
### [P2] docs/introduction/01-architecture.md:3-4,65 — 头部缺"一句话结论"（汇总条 A）；:65 "`engine/engine/shaders/`" 路径应为 `engine/shaders/`（汇总条 F）。

### [P1] docs/introduction/02-performance.md:300 — "GPU AOT 融合"残留（维度 e）
"expr_dsl.hpp — …CPU 编译期模板求值 / GPU AOT 融合"——GPU 侧现为运行期 JIT + `.nnk`；同文 §5.3（:177）已是"表达式 DSL（当前主力）"口径，此处属残留。

### [P2] docs/introduction/02-performance.md:3-4 — 头部模板缺"一句话结论"（汇总条 A）。

### [P2] docs/introduction/03-algorithm-reference.md:380 — "引擎只提供 52 个 virtual 方法"过期（汇总条 C）。
### [P2] docs/introduction/03-algorithm-reference.md:527-534 — 优化器工厂表缺 `adamwquant` / `adamwint8`（维度 e）
表只列 5 个名字 + 默认，而 `kOptimizerTable` 现有 7 个（AGENTS §3；`02-cpp-api-manual.md` §10.1 已列全），文档间不一致。建议补齐或指向 `nn::optimizer_names()` 动态名单。

### [P1] docs/introduction/04-innovative-designs.md:19,72,287 — "AOT 注册表表达系统（JIT 兜底）"与自身 §2.2 及 AGENTS 矛盾（维度 e）
§0 表、§2 标题、§11 表把"AOT 注册表 + JIT 兜底"当现行核心创新，同文件 :90 却写"运行期 JIT（唯一路径）……构建期 AOT 收集/生成链已整体删除（`818a63a`/`cd92ab1`）"。AOT 注册表已不存在、JIT 非"兜底"。建议整节改名"运行期 JIT 表达式系统"。

### [P1] docs/introduction/04-innovative-designs.md:41-43 — 代码示例 `Layer::forward(ComputeEngine&, …)` 签名过期（维度 c/e）
M6 段 C 后 `forward/backward` 不带 engine 形参（AGENTS §8 注；同系列 01-architecture:182-190 与 03-write-a-custom-layer 均为新签名）。示例 API 签名与实际不符。

### [P1] docs/introduction/04-innovative-designs.md:127 — "转置标志进 key"与 IR 编码约束相反（维度 e）
AGENTS §7「融合二期状态与 IR 编码约束」第 4 条：`MatmulSpec.transA/transB` **不进** `expr_spec_key`（转置走 `mm_trans` push constant + shader 双加载路径）。写反会误导扩展者设计 key。

### [P1] docs/introduction/04-innovative-designs.md:90 — commit hash 历史性记载（维度 d，同 01-architecture:292）。
### [P2] docs/introduction/04-innovative-designs.md:192,288 — `NN_EXPR_SCAN`/"GPU 融合未命中 = 硬报错（暴露扫描覆盖缺口）"均为已删除机制语境（现为 JIT 兜底/复合 kernel 逐成员降级"可观测、非错误"）（维度 e）。
### [P2] docs/introduction/04-innovative-designs.md:3-4 — 头部模板缺"一句话结论"（汇总条 A）。

### [P2] docs/development/README.md:5 — 编号说明与自身索引矛盾（维度 d）
"按 01→09 的阅读顺序编号"与 :39 索引里的 `10-kvrecord-format-spec.md` 自相矛盾（应为 01→10；documentation-standard §1.2 要求阅读顺序编号连续且与实际一致）。

### [P2] docs/development/README.md:16,20,52 — "自研算子融合注册""如何进 AOT 注册表"措辞过期（维度 e）
三处均指向已删除的构建期注册链（现为运行期 JIT、无需登记）。

### [P2] docs/development/01-cmake-integration.md:7,198 — "自研算子融合注册""AOT 融合注册表"残留（维度 e）
同文 §6（:129-130）与 §8 第 2 条已声明 AOT 收集链删除，前后矛盾。:139 的 `nn_warmup`/`--no-warmup` 经核实存在（`src/nn_warmup.cpp`、各 CLI 解析分支），不计问题。

### [P2] docs/development/01-cmake-integration.md:3-8 — 头部模板缺"一句话结论"（汇总条 A）。

### [P1] docs/development/02-cpp-api-manual.md:385-386 — 教用户做已不存在的"一行 CMake 注册"，且与本文 §2 自相矛盾（维度 a/e，本分片最误导调用者的单点）
"GPU 侧：库内层的融合 shader **构建期已生成**；**自研表达式**需一行 CMake 注册（见 §2 / 01-cmake-integration.md），否则运行期硬报错"。同文 :153-154 明确"自研 `nn::dsl::compute` 表达式**无需任何构建期注册**：GPU 首次执行时走运行期 JIT"，AGENTS §7 同（"新增调用点无需改动其他文件"）。必须删改。

### [P2] docs/development/02-cpp-api-manual.md:1084 — "给引擎加新原语（…shader、**AOT 注册表登记**）"残留（维度 e；op 级原语现无需登记，见 06-vulkan-backend-map:145）。

### [豁免] docs/development/03-write-a-custom-layer.md — 全文符合项目规范（项目规范覆盖）
示例层正确使用 `NN_FAIL`/`NN_UNWRAP`/`NN_TRY_CHECK`、`engine_ref()`、`p_.param/compute`、宿主桥 `upload_span`（铁律 #11/#12 口径），无 throw/new/裸指针所有权；:55 明示 void 函数须用 `NN_UNWRAP` 而非 `NN_FAIL`（与铁律 #1 一致）。头部"一句话结论"以"经实测…"句承载（标签偏差并入汇总条 A）。

### [P1] docs/development/04-compute-engine-development.md:569-617 — 示例与自身前置判断相反，示范加"逐元素类"引擎原语（维度 a）
:569 前置判断写明"新需求若是**逐元素 / 广播 / 条件选择**类，不要加引擎原语——用表达式 DSL"，紧接着步骤 1–3 的假想原语 `elementwise_abs_diff` 恰是逐元素算子并给出完整引擎实现（逐元素循环 + `Tensor::from_matrix`）。作为"扩展引擎"教程反向示范了与铁律 3 / DSL 政策（引擎不设逐元素原语，AGENTS §4.3）冲突的扩展方式。建议换数据搬运/结构类原语（如 `im2col` 形态）作示例。

### [P2] docs/development/04-compute-engine-development.md:62-68,394,481 — 引擎头文件位置过期（维度 e）
"文件结构"与 CPU/GPU"文件位置"均写主仓 `include/neuralnet.cpp/compute_cpu_engine.hpp` 等——引擎实现（LGPL）现在 submodule `engine/`（`engine/include/…`），抽象层在 `engine/abstraction/include/`（AGENTS §1）。

### [P2] docs/development/04-compute-engine-development.md:661,664,760,784 — 测试写法与仓库现状不符（维度 e）
"在 `test/` 目录创建测试文件" + `TEST_CASE`/`REQUIRE`（Catch 风格）——主仓测试是 `src/*_test.cpp` 独立目标（自写 main），引擎级测试在新仓库 `tests/`（AGENTS §2）。

### [P2] docs/development/04-compute-engine-development.md:792 — `gradcheck(engine, layer, input)` 不存在（维度 e，文档间矛盾）
03-write-a-custom-layer:246 明确"库**不提供**公共梯度检查工具"，09-custom-layer-ergonomics:182-188 同；此处示例调用幽灵 API。

### [P2] docs/development/04-compute-engine-development.md:834,874-875 — `key#a`→`key#x`→边界 cast"三档"机制残留（维度 e）
AGENTS §7："历史三档 `#a` → `#x` → 边界 cast 已不适用"（构建期签名枚举已删；当前唯一入口 = NVI 边界 cast + V0，v1.18.0 起另有运行期 typed JIT 直通，见汇总条 AC 注）。

### [P2] docs/development/04-compute-engine-development.md:431-432,603-605 — 示例手写 `return std::unexpected(Error{…})`（维度 c/d，轻微）
铁律 #1 规定手写错误检查一律宏族、错误源头用 `NN_FAIL`（`doc_inventory.ps1` §5 基线 0）；教程示例教手写形态（引擎实现上下文可用宏族，无豁免必要）。

### [豁免] docs/development/04-compute-engine-development.md:412,556,608,616 — 引擎实现示例调用私有静态工厂/访问器（`Tensor::cpu/from_matrix/from_gpu`、`cpu_matrix()`）：铁律 #11 下引擎为 friend，实现侧示例合法（项目规范覆盖）。

### [P1] docs/development/05-mixed-precision.md:190 — 声称"IR-C 不在库中"与 AGENTS 矛盾（维度 e）
"**图 IR 录制机制不存在**（IR-C 不在库中，`Tensor` 无 `virtual_tag_`）"。AGENTS §7/§12：IR-C 图融合是**现行能力**（`expr_graph.hpp` + `begin_expr/end_expr`，已接入 `Adam/AdamW::step`，回归 `expr_fuse_test`）。

### [P1] docs/development/05-mixed-precision.md:445-448,672-680,733,880 — 精度变体"注册表机制"整体停在被删除的中间态（维度 e）
§11.1、§12.10⑤、§12.11④ 以"f16 变体按 `(key, sig)` 注册""精度路径三档 `key#a`→`key#x`→边界 cast""生成阶段对每个结构发运行期精度分派 shader…注册表自动多出三条"为**当前机制**。构建期签名枚举/变体登记/`ExprRegistry::variants`/`tools/prec_backfill.txt` 已随 AOT 链删除（AGENTS §7）；§12.7 自称"历史机制已由 §12.10⑤ 取代"，而 §12.10⑤ 又被 P3/D4 取代（v1.18.0 §2.6 的"typed JIT 直通"是**运行期**按签名现编，不是构建期注册表，见汇总条 AC 注）。文档应改写为"边界 cast + 运行期 JIT（typed 直通）"两层现状。

### [P1] docs/development/05-mixed-precision.md:568-570,738-788 — 历史性记载（修复叙事/日期/订正）违反 §3.4（维度 d）
§12.5 "**订正（2026-10-13）**：原记的…当时的修复是…"、§12.12 整节"双根因与修复"（症状→修复→验证的时间叙事）属历史性记载，`development/` 不在时点豁免清单内，应迁 `history/`，正文只留当前行为/当前结论。

### [P2] docs/development/05-mixed-precision.md:381-387 — 构造 API 示例与现行签名不符（维度 e，文档间）
`Model model(engine, PrecisionProfile{…})`、`create_optimizer(…, /*state_p =*/ Precision::F32)` 与 02-cpp-api-manual §5/§10.1（`set_default_precision_profile`、`create_optimizer(…, nn::PrecisionProfile precision, beta1, beta2)`)不一致。

### [P2] docs/development/05-mixed-precision.md:495-833 — 分册定位偏差（维度 d，轻微）
决策记录/需求追溯/分期计划/开放问题属 `internal/` 设计稿内容（documentation-standard §1.1：`development/` 写当前状态/教程/手册/扩展指南）。AGENTS 将本文定位为"语义契约"，建议设计过程叙事迁 internal/history，正文留 §7.2 语义锚 + §12 已知限制。

### [P2] docs/development/06-vulkan-backend-map.md:51,99 — "AOT 融合 kernel""融合注册表"措辞残留（维度 e；:145 "scan_exprs 收集链已不存在（P3/D4）"与 AGENTS 一致，是好的现状声明）。
### [P2] docs/development/06-vulkan-backend-map.md:138 — "`engine/engine/shaders/<name>.comp`" 路径错误（汇总条 F）。

### [P2] docs/development/07-engine-ownership.md:42 — "引擎虚表口径（52 方法）"过期（汇总条 C，权威 59/59）。
（:7 "原转发页 `08-object-lifetimes.md` 已随 2026-11 文档重构删除"属轻微历史记载，正文其余为当前契约，不单独计。）

### [P2] docs/development/08-rapt-algorithm.md:198 — "不进融合注册表（注册表不受影响，AOT 收集条数不变）"过期措辞（维度 e；结论仍成立，机制名需更新为"不进融合/无需登记"）。正文对"设计意图 vs 实测"的三分纪律执行良好（:13-14、:93-95、:125-126 明示"待测/无证据"，符合 §3.1）。

### [P2] docs/development/09-custom-layer-ergonomics.md:242 — "这是 AOT 注册表的结构性约束"过期措辞（维度 e；单 matmul/表达式约束仍成立）。其余为状态词合法的冻结实测报告（见豁免）。

### [豁免] docs/development/09-custom-layer-ergonomics.md — 冻结实测报告（documentation-standard §2.1 状态词 `冻结` 合法）；"已解决（2026-10-11，RV-02）"属台账式进度状态引用；:249 自注"不维护逐条修订记录"。

### [P1] docs/usage/01-quickstart-model.md:152-157 — 示例未检查即解引用 `Result`（维度 c，违反一.5 / 铁律 #1 纪律）
"`nn::Tensor t2 = std::move(*t_result);` / `nn::Matrix m2 = std::move(*m_result);`"——失败态解引用是 UB；同文 :111 自己刚警告"不要写 `std::move(*model_result)` 而不先判断——失败态解引用是未定义行为"。应改 `NN_UNWRAP` 形态。

### [P2] docs/usage/01-quickstart-model.md:21-23,299-301 — 两处示例直接丢弃 `add<T>` 的 `Result<void>`（维度 c/d，轻微）
与同文 :75-86"必须 `NN_UNWRAP` 解掉"的口径不一致（概念图与"添加到 Model"段），误导可直接丢弃。

### [P1] docs/usage/02-quickstart-train-infer.md:279-280,310-326,424-426,445-458 — C++ API 示例大面积未检查解引用 `Result`（维度 c）
MNIST 训练段 `std::move(*model_result)`、`std::move(*x_t)`、`*out`、`*grad`、`*loss`；GPT 推理段 `std::move(*load_result)`、`model.forward(*x_t)`、`engine.to_matrix(*logits)` 均无错误检查；且 :424-442 使用未声明的 `model`/`spec`、:454 `Scalar` 未加 `nn::` 限定。与 02-cpp-api-manual §1.3/usage-01 的错误处理纪律相悖，属教程级错误示范。

### [P1] docs/usage/02-quickstart-train-infer.md:495-499 — 模型保存格式表过期（维度 e）
"V5 … `save_model` 当前写入版本"——当前写出为 **v8**（AGENTS §12"模型文件角色（v8）"；02-cpp-api-manual §12"v8"；v1.9.0 release note"写出一律为 v8"）。表格只到 v5 会误导调用者对文件头/角色（role 1B）的理解。

### [P2] docs/usage/02-quickstart-train-infer.md:741,752 — 分词器 Tab 文案"保存/加载 JSON 文件"过期（维度 e）
词表输出为 `.nnvocab`（kvrec v2），旧 JSON 词表不直读、JSON 写出已废弃（v1.7.0 §6.2；同文 :234 自己也这么写）。

### [P2] docs/usage/02-quickstart-train-infer.md:582 — GUI 优化器名单缺 `sgd_momentum`（6/7，维度 e，轻微）。

### [P1] docs/usage/03-compute-engine-usage.md:68,690 — "匹配构建期预生成的融合 shader（AOT 注册表；主路径未命中走运行期 JIT 兜底）"（维度 e）
构建期预生成/注册表已删（P3/D4），运行期 JIT 是唯一 miss 路径（AGENTS §7"结构不再构建期枚举"）。该文是引擎"唯一权威用法文档"（:3 自述），此表述把主从关系教反。

### [P1] docs/usage/03-compute-engine-usage.md:680 — "`compute` **没有 3 参重载**——必须给 `rows, cols`"与同文 :174-176 及 AGENTS 矛盾（维度 e）
AGENTS §7："`dsl::compute` / `dsl::compute_reduce` 可省输出形状"（`compute(engine, expr[, P])`，`GridInfer` 推导）；同文 §2.3 要点与 §22 表内口径也不一致。形状推导重载是现行能力（`dsl_shape_infer_test` 锁定）。

### [P1] docs/usage/03-compute-engine-usage.md:982 — "transA/transB 与输入槽位是结构，**进 key**"与 IR 编码约束相反（维度 e）
AGENTS §7 第 4 条：`transA/transB` 不进 `expr_spec_key`（`mm_trans` push constant）。与 intro/04:127 同源错误，两处需同修。

### [P2] docs/usage/03-compute-engine-usage.md:746,937,950,966,998-999,1292,1317,1570-1571,1659,1689,1691 — AOT 注册表 / `scan_exprs` / `NN_EXPR_SCAN` / `FoldAnchor` 自登记叙事残留（维度 e，汇总）
"破坏 AOT 注册表的结构 key 语义""构建期扫描（`NN_EXPR_SCAN`）…硬失败（`_Exit(3)`）""注册表：…被构建期 `scan_exprs` 覆盖后运行时才命中预生成 shader""登记是自登记：…经 `FoldAnchor` 把全部组合登记进扫描集合…无需改 `scan_exprs`""改 Layer 表达式后需重新构建（`scan_exprs` → 生成阶段自动跑）"等——全部指向已删除的构建期链。⚠ 边界注：`2026-11-12` 基准 §8/§9 与 `v1.18.0.md` §2.6 证明 v1.18.0 起引擎有**运行期 typed JIT 直通**（按签名 f16 直读直写、失败回退边界 cast），故"f16 有原生路径"并非全错；错的是"构建期预生成/注册表/scan_exprs 登记"这套叙事。结构 key 语义本身（值/trans/R/精度签名不进 key）仍然正确，措辞换掉机制名即可。

### [P2] docs/usage/03-compute-engine-usage.md:199,222 — `NN_ASSERT` 被当作 fail-fast 手段（维度 e，轻微）
"少数不可恢复点用 `NN_ASSERT` fail-fast""未绑定 → `NN_ASSERT`"——RV-01 后 `NN_ASSERT` 是"可选诊断"（NDEBUG 展开为空，生产代码零调用点）；fail-fast 应 `NN_ASSERT_ALWAYS` / `NN_FATAL`。

### [P2] docs/usage/03-compute-engine-usage.md:197 — `nn::check_result` 符号名不符（维度 e，轻微）
实际符号是 `exstl::check_result`（`exstl/include/exstl/errors.hpp:28`）；全仓无 `nn::check_result`。

### [P2] docs/usage/03-compute-engine-usage.md:1099,1452-1473,1639 — `supports_*` 能力钩子写进调用手册（维度 b/e，轻微）
v1.8.0 已"能力内敛"：`supports_native_data_move` 等基类谓词删除/私有化，能力只经 `describe()` 披露且禁止据此选路（铁律 #13）。文档以 `[[nodiscard]] virtual bool supports_…` 形式向调用者展示这组钩子（虽有"通常不直接调"的提示），与铁律 #13 的"不得被 Layer/L4/L5/CLI/测试调用"口径冲突。建议改为"引擎内部事实，仅供引擎实现者"。

### [P1] docs/usage/04-train-package.md:132 — 文档背书"CLI 静默接受 `cuda` 并按 cpu 跑"（维度 a/e）
"`--device` 取值 `cpu` / `gpu`…；CLI 同时接受 `cuda`，但引擎没有 CUDA 后端，该值不会启用 GPU，效果等同 `cpu`"。项目哲学是"不静默降级"（AGENTS 多处"不静默降级/硬报错"），且 AGENTS 明言"文档勿声称支持 CUDA、CLI 无 `--cuda` 参数"——文档为 `train_pkg.py` 的静默降级背书，会让用户误以为 CUDA 通道存在。建议 CLI 显式拒绝 `cuda` 并在文档写明"不支持 CUDA"（可保留 v1.5.1 的迁移口径"旧包 `device: "cuda"` 显式忽略"）。

### [P2] docs/usage/04-train-package.md:113-114 — 与 :68 自相矛盾（维度 e）
GUI 导出段写"训练集（…GPT 是文本/词表）"，:68 明确"GPT 的 `data.train` 是 `.nndataset` 数据集文件"。

### [P2] docs/usage/04-train-package.md:95 — `--save runs/gpt.bin` 旧扩展（维度 e，轻微）
模型文件角色现为 `.nnmodel`/`.nnckpt`（v8），`.bin` 为旧格式扩展（AGENTS："旧 `.bin` 只读不写"）。

### [P2] docs/usage/05-consume-as-library.md:91-92 — "（含全部层 + SPIR-V 嵌入 + **融合注册表**，约 7MB 头文本）"残留（维度 e）。
（:82-87 "构建期 AOT 收集链…已整体删除…不涉及融合注册"是正确现状声明；:106 "只支持 CPU / Vulkan 双后端（无 CUDA）"与 AGENTS 一致。）

### [P1] docs/usage/06-reinforcement-learning.md:328-329 — 教用户运行已删除的 `tools/scan_exprs.cpp`（维度 e）
"新增 RL 内联表达式时，`tools/scan_exprs.cpp` 必须触达对应运行路径；GPU 未登记结构会在执行时返回带 key 的注册表 miss 错误（主路径 JIT 兜底）"。`tools/scan_exprs.cpp` 已随 P3/D4 从主仓与 engine 子仓删除；AGENTS §7："新增调用点无需改动其他文件——GPU 首次执行即现编"。RL 页是调用者文档，教了一个不存在且不再需要的构建步骤。

### [P2] docs/usage/06-reinforcement-learning.md:311,326 — "测试与 **AOT**"标题与"`rl_gpu_smoke_test` | Vulkan **AOT 注册表**"过期措辞（维度 e）。

### [P1] docs/usage/07-thread-safety.md:55 — 线程安全口径建立在已删除机制的过期前提上（维度 e）
全局资源表："**AOT 融合注册表** | 构建期生成、运行期只读 → 安全"。注册表已不存在；现行是运行期 JIT **写** `.nnk` 缓存（`NN_KERNEL_CACHE_PATH`，多进程/多线程首次现编的缓存写入虽有进程锁——`v1.15.0-rc0` §2 提及"进程锁防并发写"——但本文作为线程安全契约未声明该口径）。"运行期只读"的前提不再成立，该行应改写为".nnk 缓存写入口径 + 首次现编的并发行为"。

### [P2] docs/usage/08-engine-so-guide.md:58 — 结构图仍列 `tools/scan_exprs`（维度 e）
图中 `engine/（LGPL 实现）` 一行含 "tools/scan_exprs"，而 :85 自述"scan_exprs 工具…全部删除"、AGENTS 亦称两仓皆删——图与正文/现实双重矛盾。

### [P2] docs/usage/08-engine-so-guide.md:28 — "（Clang 另开 thin LTO）"与他处矛盾（维度 e）
06-vulkan-backend-map:163 "默认构建**不引入 LTO**…任何'必须 LTO 才能回到原性能'的拆分方案直接否决"；AGENTS §2 的 Release 标志无 LTO。但 `v1.15.0-rc0.md` §1.2 又记 "`NN_ENABLE_LTO`（默认 ON，需 clang + lld）"。三处对"默认是否 thin LTO"口径不一，需以 CMakeLists 现状定准并统一（本审查只报矛盾，未核 CMakeLists 实现）。

### [P2] docs/benchmarks/2026-09-25-vulkan-vs-cuda.md:227-233 — 复现命令基于已移除接口（维度 e）
命令用 `text_train datasets\tinystories_bench40.txt --vocab …`（txt 语料 + `--vocab`）——v1.7.0 起 `text_train` 只收 `<dataset.nndataset>`、`--vocab` 已移除。时点快照豁免历史禁令，但复现命令已不可执行且本文自身未标注失效（`2026-10-06` 报告 :48 已代为注明"09-25 报告 §6 的 nn 复现命令已失效"）。建议在本文补一行失效标注。

### [豁免] docs/benchmarks/2026-10-06-vulkan-vs-torch.md / 2026-11-12-vulkan-vs-torch.md — 时点记录豁免（头部模板/历史禁令）；内容自洽、方法论披露充分、无 CUDA 支持声称（对比对象是 torch 的 CUDA 路径，不涉本库后端）。11-12 报告 §8/§9 的 typed JIT 直通修复叙事属豁免范围，且是判定"当前 f16 路径"的重要旁证。

### [P2] docs/release-notes/README.md:3-5,22 — 该文件不在豁免清单：缺"一句话结论" + 历史性记载（维度 d）
documentation-standard §2.2 只豁免 `release-notes/v*.md`，分册 `README.md` 仍需头部模板（:3-5 只有读者+状态）。:22 "子仓库编号规则**已随 2026-11-01 子仓合并回主仓而失效**"是历史性记载（§3.4），应改写为当前规则陈述（"子仓已合并回主仓，子仓编号不再使用"可保留为兼容性契约，但"已随…失效"的事件叙事属历史）。

### [P2] docs/release-notes/v1.9.0.md:73 — 重复自链笔误（维度 e，轻微，冻结件）
"生命周期契约见 `07-engine-ownership.md` 与 `07-engine-ownership.md`"——两个链接同指一文（第二处疑应为 `internal/29-session-architecture.md`）。随 tag 冻结，只记录不强求改。

### [豁免] docs/release-notes/ 其余 22 册（v1.5.0 … v1.18.0）— 时点记录豁免（§2.2/§3.4）：头部四要素（发布范围/主题/兼容性/验收基线）齐全，与各自时代代码一致；未见 CUDA 支持声称（v1.5.1 反而记录"GUI 的 CUDA 选项删除、CUDA 后端早已移除"）、未见 throw/new/裸指针示例、未见教唆穿透分层的内容。各册引用的旧机制（AOT 注册表、scan_exprs、`NN_STRICT_CLOSED_WORLD`、supports_* 等）均为其 tag 时点事实，不构成矛盾。

### 汇总条（跨文件）

#### [P2] 汇总条 A — 头部模板缺"一句话结论"要素（documentation-standard §2，维度 d）
首屏引用块有"读者 + 状态"但缺强制三要素中的"**一句话结论**"的文件：`docs/introduction/01-architecture.md:3`、`02-performance.md:3`、`03-algorithm-reference.md:3`、`04-innovative-designs.md:3`、`docs/development/01-cmake-integration.md:3`、`02-cpp-api-manual.md:3`（以"目标"代）、`03-write-a-custom-layer.md:3`、`04-compute-engine-development.md:3`、`05-mixed-precision.md:3`、`06-vulkan-backend-map.md:3`、`07-engine-ownership.md:3`（正文 §1 有"一句话"）、`08-rapt-algorithm.md:3`、`docs/usage/01-quickstart-model.md:3`、`02-quickstart-train-infer.md:3`、`03-compute-engine-usage.md:3`、`04-train-package.md:3`、`05-consume-as-library.md:3`、`06-reinforcement-learning.md:3`、`docs/release-notes/README.md:3`。`introduction/` 四篇与 `usage/` 主力教程全数缺该要素，属批量模板执行缺口（`doc_audit.py` E 类理应拦截，疑对"目标/实测句"作了宽松匹配）。合规对照组：`docs/README.md`、`development/README.md`、`usage/07-thread-safety.md`、`usage/08-engine-so-guide.md`、`development/09`、`10` 均有该要素。

#### [P2] 汇总条 C — 引擎 virtual 方法计数过期（维度 e）
`docs/introduction/01-architecture.md:278`（52）、`docs/introduction/03-algorithm-reference.md:380`（52）、`docs/development/07-engine-ownership.md:42`（52）、`docs/usage/03-compute-engine-usage.md:1426`（49）与 `:1730`（52）。权威口径 **59 declarations / 59 unique**（AGENTS §4.3；`v1.18.0.md` §4.4 门禁实录亦为 59/59）。52 为 v1.8–v1.14 时代快照。建议不写死数字、指向 `bench/doc_inventory.ps1` 输出。

#### [P2] 汇总条 F — shader 目录路径 `engine/engine/shaders/` 错误（维度 e）
`docs/introduction/01-architecture.md:65`、`docs/development/04-compute-engine-development.md:636`、`docs/development/06-vulkan-backend-map.md:138`（`05-mixed-precision.md:879` 同病）。实际为 `engine/shaders/*.comp`（AGENTS §3）。

## 三、区域小结

docs/ 上半整体质量高于一般仓库文档：分层架构、错误处理宏族、铁律 #11/#12/#13 的表述与代码高度一致，`03-write-a-custom-layer.md`、`08-rapt-algorithm.md`（设计意图/实测三分纪律）、`10-kvrecord-format-spec.md`、两份最新基准与全部 release-notes 均逐行干净，且全区域无一处声称支持 CUDA、无 throw/new/裸指针示例。最重的问题集中在**同一条时间线上**：2026-11-08 P3/D4 删除构建期 AOT 注册表/`scan_exprs` 后，约半数"现行"文档（intro 01/02/04、dev 02/04/05、usage 03/06/07 等 10+ 处）仍以"AOT 注册表为主、JIT 兜底/需构建期注册"为现行机制叙事，其中 `02-cpp-api-manual.md:385-386` 与 `usage/06:328-329` 直接教调用者执行已删除的注册/收集步骤，`usage/07:55` 的线程安全结论更建立在已失效的"运行期只读"前提上——建议一次专项清理（机制名统一为"运行期 JIT + `.nnk`"，并按 v1.18.0 补"typed JIT 直通"现状）。次重问题：教程级 C++ 示例（usage 01/02）未检查即解引用 `Result`，与项目 `Result`/宏族纪律相悖；`transA/transB 进 key` 两处写反、`usage/03:680` 否认形状推导重载，会误导扩展者。值得推广的优点：`documentation-standard.md` 的"事实三分 + 状态词 + 历史禁令"在 rapt/ergonomics/kvrecord 等篇执行到位，基准报告的"同窗对照/漂移披露/不复现项处理"可作为对外报告范本。
