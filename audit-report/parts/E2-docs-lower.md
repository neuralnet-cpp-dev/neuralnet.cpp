# 分片 E2：docs/ 下半（internal · contributors · history）+ 根级文档

- 覆盖声明：应审 **37 个文件 / 18,504 行**（逐文件 `[System.IO.File]::ReadAllLines` 实测求和；简报自述"44 个"，按清单逐项点数为 37——internal 27 + contributors 6 + history 1 + 根级 3，无隐藏条目，按 37 个全数审毕）；实审 **37 个文件 / 18,504 行**；全部逐行通读（长文件分段读完整；`history.md` 6,546 行按简报对"历史性记载"豁免记载形式的口径审查——文首纪律、目录与全部 300+ 条目标题/类型标注逐条过目，五段全文跨度（约 1,600 行：DSL/融合、ZiPT 移除、生命周期 v3/模块化、2026-11 裁定与尾部性能条目）细读，全文 `throw/try/catch/new/delete` 模式扫描 0 命中，只审其指导性内容）。
- 文件清单核对：应审 37，实审 37，遗漏 0。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| docs/internal/README.md | 74 | 有发现 | 0/0/1/0 |
| docs/internal/00-code-review-remediation.md | 649 | 有发现 | 0/0/1/1 |
| docs/internal/02-operator-fusion.md | 381 | 有发现 | 0/0/2/0 |
| docs/internal/03-ir-optimization.md | 224 | 有发现 | 0/0/2/0 |
| docs/internal/04-memory-optimization.md | 203 | 有发现 | 0/0/1/0 |
| docs/internal/12-compute-engine-inventory.md | 324 | 有发现 | 0/0/2/0 |
| docs/internal/14-f16-stable-gpu-loss-frozen.md | 169 | 有发现 | 0/0/2/0 |
| docs/internal/17-unified-tensor-engine.md | 312 | 有发现 | 0/0/1/0 |
| docs/internal/18-roadmap.md | 504 | 有发现 | 0/2/3/0 |
| docs/internal/19-unified-dataset.md | 432 | 有发现 | 0/0/1/0 |
| docs/internal/21-quantized-weights.md | 1277 | 有发现 | 0/0/3/0 |
| docs/internal/22-bitnet-2b4t-architecture.md | 463 | 有发现 | 0/0/1/0 |
| docs/internal/23-library-design-cleanup-and-model-file-roles.md | 367 | 有发现 | 0/0/2/0 |
| docs/internal/24-f16-training-defects.md | 370 | 有发现 | 0/0/1/0 |
| docs/internal/26-f16-speedup-plan.md | 990 | 有发现 | 0/0/1/1 |
| docs/internal/27-execution-plan.md | 119 | 有发现 | 0/0/1/0 |
| docs/internal/28-lifecycle-v3.md | 172 | 有发现 | 0/0/1/0 |
| docs/internal/29-session-architecture.md | 266 | 有发现 | 0/0/1/0 |
| docs/internal/30-training-session-step.md | 222 | 有发现 | 0/0/1/0 |
| docs/internal/31-rl-training-primitives.md | 522 | 有发现 | 0/0/2/0 |
| docs/internal/32-trainer-skeleton-and-openspec.md | 465 | 有发现 | 0/0/2/0 |
| docs/internal/33-kernel-cache-and-engine-decouple.md | 228 | 有发现 | 0/0/2/0 |
| docs/internal/34-engine-link-abi-boundary.md | 191 | 有发现 | 0/0/2/0 |
| docs/internal/35-modules-migration-implementation.md | 311 | 有发现 | 0/0/2/0 |
| docs/internal/36-compromise-ledger.md | 44 | 有发现 | 0/0/1/0 |
| docs/internal/37-review-remaining-items.md | 20 | 有发现 | 0/0/1/0 |
| docs/internal/38-model-level-fusion.md | 100 | 逐行审查通过 | 0/0/0/1 |
| docs/contributors/README.md | 39 | 逐行审查通过 | 0/0/0/0 |
| docs/contributors/cpp-standards.md | 893 | 有发现 | 0/3/1/1 |
| docs/contributors/documentation-standard.md | 169 | 逐行审查通过 | 0/0/0/0 |
| docs/contributors/pitfalls.md | 433 | 有发现 | 0/0/2/0 |
| docs/contributors/release-policy.md | 81 | 逐行审查通过 | 0/0/0/0 |
| docs/contributors/release-requirements.md | 422 | 逐行审查通过 | 0/0/0/1 |
| docs/history/history.md | 6546 | 逐行审查通过（历史性记载按简报豁免形式） | 0/0/0/1 |
| README.md | 149 | 有发现 | 0/1/2/0 |
| CONTRIBUTING.md | 293 | 有发现 | 0/0/1/0 |
| CODE_OF_CONDUCT.md | 80 | 有发现 | 0/0/1/0 |

合计（按上表文件行计）：P0 = 0；P1 = 6；P2 = 47；豁免 = 6。其中两条为批量/聚合发现分摊计入多行：「头部历史归档链接显示名偏差」1 条分摊在 10 个文件行、「29/30/31/32 头部模板要素缺失」1 条分摊在 4 个文件行；独立 P2 发现实为 35 条。

## 二、发现明细

### [P1] docs/contributors/cpp-standards.md:269（§4.1 层级表注）— "层级仅供参考，不强制限制调用方向"与《通用规范》一.1 及 AGENTS §4 直接冲突
原文："层级仅供参考，不强制限制调用方向。**唯一硬约束：Matrix 不得包含任何神经网络算法**"。《通用规范》一.1："单向依赖……**绝对禁止下层依赖上层**、禁止同层跨模块直接依赖"；AGENTS §4："L0→L5，**严格单向依赖**，上层只依赖下层公有接口"。cpp-standards 同为项目规范但把分层依赖方向降级为"仅供参考"，会引导贡献者写下向依赖/跨层调用（通用规范明令禁止且项目架构图即单向箭头）。项目侧 AGENTS §4 已强制更严口径（故不升 P0），但本文表述必须与之对齐。建议修法：改为"依赖方向必须单向（上层只依赖下层公有接口，AGENTS §4）；唯一额外硬约束：Matrix 不含算法"。

### [P1] docs/contributors/cpp-standards.md:549、:564、:747、:871（§6.2.1 / §6.2.2 / §9.1 / §10.2 示例）— 教 L2 层用 `Matrix` 成员与 `Matrix` 型 I/O，违反项目铁律 #12（L2+ 禁 Matrix）
§6.2.1 示例 `class Linear : public Layer { Matrix product_buf_; … multiply_to(product_buf_, weights_); }`（:549-554）；§6.2.2 `CrossEntropyLoss::compute(const Matrix& predicted, const Matrix& target)`（:564）；§9.1 函数签名约定 `Result<Matrix> forward(const Matrix& input)`（:747）；§10.2 Doxygen 示例同款（:871）。AGENTS 铁律 #12 与 17 号 M4 已确立"L2+（Layer/Loss/Optimizer/Model）不得出现 `Matrix`/`MatrixT` 类型，也不得调用 Matrix 型 I/O 动词"，且 `bench/doc_inventory.ps1` 第 [4] 节以 `L2-VIOLATIONS: 0` 为门禁——照抄这些示例会直接产出被门禁拦截（或应被拦截）的代码。这些是 M4（2026-09-30）前的旧示例未随迁移更新。建议修法：示例改用 `Tensor` + `dsl::compute`/`engine` 语义 API（同文 §4.3.2 的 ReLU 示例已是现行写法，可作模板）。

### [P1] docs/contributors/cpp-standards.md:809、:821（§9.2 策略 3 / §9.3）— 引导用 `assert()` 处理前置条件，与项目铁律 #1 冲突（正是 00 号 RV-01 整改掉的 Release-UB 模式）
§9.2 策略 3："assert（仅用于编程错误，debug 模式捕获）……`assert(false && "matrix multiplication dimension mismatch")`"；§9.3："使用 assert 检查编程错误（debug 模式有效，release 模式编译掉）`assert(rows_ == other.rows() && …)`"。AGENTS 铁律 #1：**凡断言后仍会使用被校验对象的点位，一律用 `NN_ASSERT_ALWAYS` / `NN_FATAL`**（NDEBUG 下同样打印 file:line 并终止）；`NN_ASSERT` 语义是可选诊断且"生产代码已无 `NN_ASSERT(...)` 调用点"。00 号 RV-01 的立项对象恰是这类"断言在 Release 展开为空 → 断言后继续按错误形状计算 = UB"的点位，已全仓清零并以 `assert_always_test` 负例锁定。本文教的是被整改否定的模式，且与项目宏族（`NN_*`）不一致。建议修法：策略 3 改为"`NN_ASSERT_ALWAYS` / `NN_FATAL`（无条件终止）"，§9.3 示例同改。

### [P1] README.md:105（依赖表）— "任意 C++26 编译器（Clang / GCC / MSVC 均可）"与 AGENTS §2/CONTRIBUTING §1 的现行构建口径矛盾
AGENTS §2："**构建只支持 GNU 驱动 Clang**——`src/` 全量模块化后模块构建无条件（`nn_add_module` 走 `--precompile` + `-fmodule-file`），GCC / cl.exe / clang-cl 不具备这两个能力，**构建直接失败**"；CONTRIBUTING §1 同口径。README 是新用户第一入口，声称 GCC/MSVC 可构建会让用户在 configure/build 期直接失败且无处可查（该约束只写在 CONTRIBUTING/AGENTS）。建议修法：依赖表改为"GNU 驱动 Clang（C++26；构建含无条件 C++ 模块，GCC/cl.exe/clang-cl 不支持，见 CONTRIBUTING §1）"。

### [P1] docs/internal/18-roadmap.md:394-395（§8.1 现有基线表）— 门禁节自带过期计数（ctest 64 / virtual 52 / host_bridge 39），违反本文 §8.2 自立的"计数写当前值"规则
§8.1「现有基线（当前值 / 复现）」写 `ctest 实测 64（51 目标 + 13 变体…）`（:394）、`L2 分层审计（实测：virtual 52 / host_bridge 39）`（:395）；同一文件 §2 现状画像（2026-11-08 实测）为 **81 个 ctest 注册、59 virtual、宿主桥 40**；§8.2 第 2 条又明文规定"开发文档不得出现 ctest 计数的旧写法：统一写实测当前值（真源 = §2 ctest 行）"。门禁/验收节是审计锚点，旧数字与真源直接矛盾且违反本文件自己的口径规则。建议修法：§8.1/§8.2 改为引用 §2 真源（或同步 81/59/40）。

### [P1] docs/internal/18-roadmap.md:110-111（§3.1 C1/C2 行）— 缺口总表两条已修/已处置缺陷仍以"未修"现状行文
C1（GPU `stable=f16` loss 冻结）与 C2（`optimizer=f16` 必崩/无提示）在 `24-f16-training-defects.md` §5（F1/F3 ✅ 2026-10-13）与 `14` 号（✅ 已修）中均已闭环，本文 C1/C2 行却仍写"无对应 ctest 用例""用户可组合出必崩配置，且无任何启动期提示"，且无 ✅ 状态标记（同表 C3/C6/C8/C9/C10 均有）。18 号自我声明"只写事实与决定"，缺口表是"当前缺口"语义，保留未修表述属过期信息，会让读者重复立项。建议修法：补 ✅ 标注并把影响面改为当前事实（回归 = `test_ce_loss_stable_f16_no_overflow` / `cli_precision_warning`）。

### [P2] README.md:71-72、:117 — 执行机制与目录结构过期："AOT kernel 融合 + 运行期 JIT 兜底""AOT 融合单 kernel（未命中 JIT）"、`shaders/`（AOT 融合产物）
AGENTS §7 与 12 号 §5/33 号已确立：构建期 AOT 收集链（`scan_exprs`/`fused_registry.hpp`/glslc 构建步）**全部删除**，运行期 JIT 是**唯一**路径（首次执行现编 → `.nnk` 缓存；`model_warmup()` 预热），不存在"AOT 为主 + JIT 兜底"；且 AGENTS §3/18 §2 明确"shaders/ 26 个 .comp **全部在 engine 子仓**，主仓 `shaders/` 已不存在"。README（:71"表达式 DSL、AOT kernel 融合 + 运行期 JIT 兜底"、:72"表达式录制 → AOT 融合单 kernel（未命中走运行期 JIT 现编）"、:117 项目结构列 `shaders/ ← GPU compute shader（AOT 融合产物 + 手写原语）`）三处均按被删除的旧机制描述。另 :44 注释"GPU: `nn::GpuBackend::shared()`"给出的创建入口与 AGENTS §8 范式（`GpuEngine::create` / `create_gpu_engine` 工厂）不符。建议修法：改为"运行期 JIT（`.nnk` 缓存 + `model_warmup` 预热）"、shaders 行改为 engine 子仓路径或删除、注释改工厂入口。

### [P2] README.md:46-48 — 示例忽略 `add<T>` 的 `Result<void>` 返回值
注释自陈"add<T>(args...) 返回 Result<void>"，但三行 `model.add<...>` 均未检查返回值，`auto pred = model.forward(input);` 亦未展示错误分支。《通用规范》二.5"显式与安全的错误处理"与 cpp-standards §9.4 检查清单"调用方是否检查了 Result 返回值？"均要求示例做出表率；文档规范 §3.2 亦要求示例可编译角色清晰。建议示例改为 `if (!model.add<nn::Linear>(784, 128)) …` 或标注 `// snippet：省略错误检查，完整写法见 API 手册`。

### [P2] docs/contributors/cpp-standards.md:67 与 :172（§2.5 vs §3.2.4/§4.3.1）— 对 `Matrix::span()` 的定性自相矛盾
§2.5 把 `matrix.span()` 列为"违反隔离：泄露了内部 std::span 视图"的反例（:67）；§3.2.4 又写"推荐：使用 span() 访问矩阵数据……不要找 data_ptr()——接口只有 span()"（:172-173），§4.3.1 也把 `span()` 列为 Matrix 应暴露的公开接口。同一文档对同一接口给出相反的合规定性（(e) 相互矛盾）。建议修法：统一口径（如"span() 是 Matrix 的公开只读视图 API，供引擎内核/DSL 叶子使用；上层算法代码不得用它绕过语义 API"）。

### [P2] docs/contributors/pitfalls.md:398（§7 添加新 Layer 清单）— "新内联表达式：进 `scan_exprs` 对应 dry-run（漏登记 = GPU 注册表 miss）"指向已删除工具
`scan_exprs`/dry-run/构建期注册表已随 P3/D4 删除（AGENTS §7："新增调用点无需改动其他文件……运行期 JIT 现编"）。防坑清单是贡献者新增层时照做的现行指导，指向不存在的工具会造成无效工作与困惑（虽括号注明 miss 有 JIT 兜底、不致错值）。同文 §4.13"防复发①②"（`dsl::scan_reject`/dry-run 显式检查）同属已删机制残留。建议按 26 号"机制勘误"横幅范式补一句或改写为 JIT 口径。

### [P2] docs/contributors/pitfalls.md:14（§1 分级总览表）— "灾难级 5"与正文 6 条（§2.1–§2.6）不符
§2 灾难级现列 2.1–2.6 共 6 条（2.6 为 2026-11 新增的融合内联持久输出坑），表首"灾难级 | 5"未同步（高危行按"3.5 历史条目不计"口径为 6，自洽；灾难级计数则漏更新）。(e) 计数不一致。P2。

### [P2] docs/contributors/CONTRIBUTING.md:73（§2）— "CI 目前只做「构建 + 打包可执行文件」，**不跑 ctest**——那是 18 号 P0-1 的待办"与同文 §6 及现状矛盾
§6 明写 CI"`-DNN_ENABLE_TESTS=ON` 构建并**真跑 `ctest`**"；18 号 P0-1 已于 2026-10-12 ✅ 完成。§2 的旧陈述（成文于 P0-1 落地前）未更新，会让贡献者误判"测试全靠自己、CI 不兜底"。建议修法：§2 改为"CI 已真跑 ctest（§6）；本地提交前仍须自跑"。

### [P2] docs/internal/18-roadmap.md:75 与 :210 — `text_train` 模块化后行数两处不一致（469 vs 396）
§2 现状画像写"P1-1 模块化后 1830 → **469** 行"（:75），§4.2 P1-1 行写"1830 → **396** 行"（:210）。两处必有一处过期（AGENTS §3 写 396）。(e)。

### [P2] docs/internal/18-roadmap.md（§4.1/§4.2 多行）— 已完成行内大量过程叙事超出"状态标记"许可
如 P0-5/P1-1/P1-2 各行含完整实施过程、验收细节与旧数字对比。文档规范 §3.4 允许台账"✅ 已实施（日期）"式状态标记，叙事段落应进 `history/`。18 号 §8.4 自己也写"状态只写现在式：做完一项就把该项……移到 history"。建议压缩为状态 + 指针（指向 history 同名条目）。

### [P2] docs/internal/02-operator-fusion.md:316（"仍然适用的实施教训"）— "注册表 miss 硬报错（JIT 未接线，不降级）"与同文"运行期 JIT（唯一路径）"矛盾
该教训条目按 AOT 闭合世界口径写"含归约的表达式若结构未被生成器覆盖 → eval_expr 注册表 miss 硬报错（**JIT 未接线**，不降级）"，而同文 §运行期 JIT 节与 AGENTS §7 均已确立 miss → kernelgen 现编、无注册表。教训文本未随机制演进更新（(e)），改融合代码者按此会误判错误语义。

### [P2] docs/internal/02-operator-fusion.md:3 — 头部历史归档链接显示名 `../history.md` 与目标 `../history/history.md` 不符（模板偏差，批量条目）
documentation-standard §2 模板要求显示名 = `../history/history.md`。**同款偏差批量存在于 10 个文件第 3 行**：02/03/04/12/14/17/19/21/22/23（grep 实测）。P2 统一修。

### [P2] docs/internal/03-ir-optimization.md:29（§背景与动机）— 生成流水线图仍以已删除的 AOT 链为"当前"
四段流水线"…→ glslc → SPIR-V → fused_registry.hpp；运行时：… find_fused(key) → dispatch（注册表命中）"描述的是构建期 AOT 形态；同文 §5.3 又写"构建期 `NN_EXPR_SCAN` 收集器已删除"，前后矛盾（(e)）。作为动机保留需标"历史形态"。

### [P2] docs/internal/03-ir-optimization.md:177（§6 emitter 抽象）— "`scan_exprs --list-backends` 可列出"引用已删除可执行体
按文档规范 §3.3，提及已删对象须同句写"已删除"。P2。

### [P2] docs/internal/04-memory-optimization.md:38 — "（2026-11-15）"式变更日期叙事（模板偏差 :3 并入批量条目）
"空闲龄期——只归还上次 release 以来未被子分配过的全闲块……（2026-11-15）"属带日期的变更叙事，按 §3.4 应压缩为当前行为、过程进 history。P2。

### [P2] docs/internal/12-compute-engine-inventory.md:63-85（§2.1）— 清单实列 40 个名字与标题"38 个"不一致，统计口径未闭合
代码块清单逐项 40（含 `get`/`weak_from_this`/`device`/`zero` 等），标题与正文均称 38；口径段只排除了 `engine_.reset(...)` 一类（:10、:38、:63 多处写"38 个"）。数字权威是 `bench/doc_inventory.ps1`，但清单与数字对不上使读者无法自校。P2：补口径说明或修数。

### [P2] docs/internal/12-compute-engine-inventory.md:3 — 模板偏差（批量条目）；头部引言含"58→49 / 直调 35→23 的过程""M4 后 23→21…21→22"变迁叙事
按 §3.4 演进叙事应归 history（正文只留当前 38 的口径）。P2 合并。

### [P2] docs/internal/14-f16-stable-gpu-loss-frozen.md:1 — 标题"loss 回读冻结"与已订正根因（非回读链）不一致
订正（:7-12 引块）已明确"不是 loss 回读链问题，而是 CE 的 (1,1) 归约按 stable=f16 落盘溢出"，24 号 §3.1 同步；但标题与 §0 表首行仍以错误定位命名，检索/引用时极易把被否定的结论当现状。建议标题改为"GPU `stable=f16` loss 打印冻结（CE 归约 f16 溢出，已修）"。P2。

### [P2] docs/internal/14-f16-stable-gpu-loss-frozen.md:3 — 模板偏差（批量条目）

### [P2] docs/internal/17-unified-tensor-engine.md:3 — 模板偏差（批量条目）。其余逐行通过（裁定表/分期/未决点与 AGENTS 铁律 #11/#12 一致；设计体现接口先行与分层；示例无 throw/new）。

### [P2] docs/internal/19-unified-dataset.md:3 — 模板偏差（批量条目）。其余逐行通过（组件职责表体现 SRP 与分层；`Dataset` 只读接口先行；裁决记录属台账状态标记）。

### [P2] docs/internal/21-quantized-weights.md:364（§4.4）、:1095（§6 风险）、:1215（§8.2 图）— `scan_exprs`/AOT 注册表按现行机制行文
§4.4 forward 注"AOT 锚点自动登记；库内还需在 `tools/scan_exprs.cpp` 的 per-layer dry-run 里补一个 BitLinear"、§6 风险"新层的表达式若没进 `scan_exprs` 的 dry-run，GPU 会以注册表 miss 暴露"、§8.2 mermaid 含"AOT 注册表（fused_registry.hpp）"子图——AOT 链已删，新层表达式现在零登记、JIT 现编（AGENTS §7）。26 号有"机制勘误"横幅先例，21 号缺同款；§6/§8.2 最误导（教读者去改不存在的工具/机制）。P2。

### [P2] docs/internal/21-quantized-weights.md:656（§4.12 ④）— "未接的后端/设备自动退回 f16 稠密缓冲"与 AGENTS §4.2/23 号清理后现状矛盾
AGENTS §4.2：打包是唯一权重缓冲形态，"不查引擎能力（不支持的引擎在 `trit_pack`/`matmul_q` 处 fail-fast）；`set_ternary_pack_enabled()` 仅作 A/B 与回退的强制开关"；23 号已删 `supports_ternary_gemm()`。该句的"自动退回"降级语义已不存在。P2。

### [P2] docs/internal/21-quantized-weights.md:3 — 模板偏差（批量条目）。其余质量高（裁定/实测/诚实边界/否决记录齐全）。

### [P2] docs/internal/22-bitnet-2b4t-architecture.md:3 — 模板偏差（批量条目）。其余逐行通过（分层/接口先行；GQA 索引走 `upload_span` 宿主桥 = 铁律 #12 允许面）。

### [P2] docs/internal/23-library-design-cleanup-and-model-file-roles.md:245（§2.3 示例）— 代码示例引用不存在的符号 `EngineInfo_()`
示例 `[[nodiscard]] EngineInfo EngineInfo_() const;`，落地接口为 `ComputeEngine::describe()`（同文 §3/§4 已裁定改名）。文档规范 §3.2：片段内 API 符号必须存在。P2（d 类）。同文 :3 模板偏差（批量条目）。

### [P2] docs/internal/24-f16-training-defects.md:337（§5 F2 行）— 链接显示文本 `[25]` 为旧编号残留（目标 `contributors/release-requirements.md` 正确）
文档规范 §3.5"用代码里的名字、不自造别名"。P2。

### [P2] docs/internal/26-f16-speedup-plan.md:412（§7 证据索引）— 证据表仍列 `build/<cfg>/generated/fused_registry.hpp`
该生成文件已随 AOT 链删除（§4 已有"机制勘误"横幅，§7 表未同步）。P2。**[豁免] 其余逐行通过**：§4 顶部机制勘误横幅 + §8.B.5 旧结论处置表是本次所见最好的过期结论处理范式；外部文献按"结论/证据/重跑/边界"四段式并做 A/B/C 证据分级，未验证材料（LuminaV）明示"不作为证据"——完全符合文档规范 §3.1 事实三分。

### [P2] docs/internal/27-execution-plan.md:71（§5 表 P1-2 行）— 已完成项未按 §8.4 清理且 P1-2 状态过期
§8.4 明文"完成后不留'已完成'行"，但 §5 保留 P1-8/Session/P3/P1-7 等 ✅ 行；且 **P1-2 行无完成标记**，而 18 号 §4.2 已记"P1-2 ✅ 四刀全部落地（2026-10-16）"——执行表与裁定表不一致（(e)）。建议删行或补状态并整体执行 §8.4。

### [P2] docs/internal/28-lifecycle-v3.md:8-9、:29、:171-172 — "本文取代 `07-engine-ownership.md` 与 `07-engine-ownership.md`"同一链接重复两次
D3 证据栏与 §8 尾部均把同一文件当作"两份文档"（原文语义是两份都写了"优化器晚于 Model 存活"的假承诺）。编辑期链接替换事故，"第二份"无从定位。P2。

### [P2] docs/internal/29-session-architecture.md:2、30-training-session-step.md:2、31-rl-training-primitives.md:2-3、32-trainer-skeleton-and-openspec.md:2-3 — 头部缺文档规范 §2 模板要素"一句话结论"（30/31/32 另缺"本分册定位见 README"）
documentation-standard §2 首屏三要素 = 读者（含分册定位）/ 一句话结论 / 状态。29 有定位无结论句；30/31/32 两者皆缺（31 的"需求来源/用户裁定"行、32 的"关系"行不能替代结论要素）。E 类头部模板不齐（d）。P2 聚合一条。

### [P2] docs/internal/31-rl-training-primitives.md:414（§6 RL-1 验收第 10 条）、:517（§11.1）— `scan_exprs` 作为门禁/结果引用未标"已删除"
验收清单"`scan_exprs` 覆盖所有运行期表达式结构"与实施结果"`scan_exprs`：库内 158 条……进入注册表（预热）"指向已删工具（现行 = `model_warmup()` + `.nnk`）。§11.1 属带日期实施记录可豁免形式，§6 是验收口径文本。P2。

### [P2] docs/internal/32-trainer-skeleton-and-openspec.md:350、:365（§6.2 代码示例）与 :457（§10 拍板 3）— `ModelSpecBase::build` 是否进基类前后矛盾
§6.2 草案含 `virtual Result<Model> build(...) = 0`（:350，示例子类 :365），§10 拍板 3 明确"**`ModelSpecBase::build` 不进基类**——build 是域层职责（`build_*_from_spec` 自由函数）"（:457）。草案未随拍板更新（(e)）。另 :438 起 §8 验收标准全部为未勾选 `[ ]`，与头部"RFC 已实施……均已落地"矛盾。P2。

### [P2] docs/internal/33-kernel-cache-and-engine-decouple.md:140-143（§6 分阶段表）— Phase 1/2/3 状态（⏳ 进行中/待做）与 §7 的 ✅ 完成记录直接矛盾
§7 已记 Phase 1 ✅、Phase 2 ✅、Phase 3 A/B/C 随 T9 完成；§6 表未更新（(e)）。P2。

### [P2] docs/internal/33-kernel-cache-and-engine-decouple.md:166（§8 风险表）— "严格模式保留为 opt-in"与 :134"严格模式开关不存在（不保留旧行为兼容）"矛盾
35 号 D6 裁定"该开关不存在"；§8 应改为"无严格模式开关；不降级由'JIT 现编 + 不可用时硬报错'保证"。P2。

### [P2] docs/internal/34-engine-link-abi-boundary.md:20-38（§2/§3）— 被 §10.4 推翻的"句柄 + 序列化 C ABI"边界协议仍以现行口吻成文
§10.4 明确"E2/E3 被推翻——抽象层改 C++ 直出（无句柄映射、无序列化、无 dlopen）"，但 §1–§9 的边界协议、`nnn_*` 清单、"STL 永不跨 .so"等仍标"状态：现行"且无"已作废"横幅，从头读会被整节误导（(e)）。建议在 §1 前加 supersession 横幅。P2。

### [P2] docs/internal/34-engine-link-abi-boundary.md:181（§10.4）— "`libnn-gpu.so` = … + AOT 融合注册表（scan_exprs 构建期生成 fused_registry，158 结构）"为已删除机制的现在时描述
AOT 注册表链已删（AGENTS §7）。该句是实施记录的一部分但以现在时写 `.so` 内容，与现状不符；建议补注"（当时形态；AOT 注册表随后删除，现为纯 JIT）"。P2。

### [P2] docs/internal/35-modules-migration-implementation.md:3 — 状态词"方案已评审，待执行"不在文档规范 §2.1 封闭状态词表内
规范要求状态词 ∈ {现行/冻结/TODO/转发页/已归档}，E 类机器审查口径应判不合规（该文件虽标"只读，用户提供"，§2.2 豁免清单不含它）；且 P0–P6 实际已执行完毕（36 号 C1–C6 全消灭、AGENTS 已记 modules 迁移完成），"待执行"亦过期。建议改 `冻结`/`已归档` 并补一行指向 36 号。P2。

### [P2] docs/internal/35-modules-migration-implementation.md:181（§5 P3 第 5 步）— "上抛（`9672023`）"残留不明编号
正文夹带裸编号（疑为 commit hash 片段），§3.4 非 history 文档不应出现 commit 引用且无释义。P2。

### [P2] docs/internal/36-compromise-ledger.md:21-30（C1-调查行 + 行内 `f4c42ef`）— 大段排查叙事与 commit 引用超出"状态标记"许可
36 号规则自述"每消灭一条在状态列记『✅ 已消灭：<commit>』"（该形态可视为台账状态标记）；但 C1-调查行的 ①–⑦ 过程复盘（复现/排除/谜题/平台标注补正/根因定案全程）是完整历史叙事，按 §3.4 + §4 归档义务应压缩为"根因定案 + 修法 + 状态"、过程移 history；行内 `commit f4c42ef`（:26、:30）属 H 类门禁对象。P2（内容有价值故不升级）。

### [P2] docs/internal/37-review-remaining-items.md:4 — "原文见 git `0cef8d8` / `048bd75`"的 commit 引用
同 §3.4/H 类。建议改为"原文已从仓库移除（见 history 归档）"。P2。

### [P2] docs/internal/README.md:37 与 :57 — `31-rl-training-primitives.md` 在两个索引表重复登记
登记义务只要求入索引；重复条目会造成维护期两处漂移（两行描述措辞已现差异）。P2。

### [P2] CODE_OF_CONDUCT.md:3、:47 — "执行与举报"联系方式为占位符 `<请填写联系邮箱>`（文首已自标"维护者待补"）
行为准则的举报渠道不可用 = 治理文档功能缺口。文件自我声明 TODO，发布前需替换。P2。

### [豁免] docs/internal/38-model-level-fusion.md — 状态 `TODO` 且全文以"设计意图（未实施）"标注，符合文档规范 §2.1/§3.1
设计稿先于编码（通用规范三"先设计后编码"）；结构障碍解法/分期/验收口径完整，复用现有抽象（录制 API/计划缓存），未教唆穿透分层。逐行审查通过。

### [豁免] docs/internal/29 / 30 — 所有权与分层设计与通用规范同向
两文以"Session 拥有 Model+Optimizer 同生共死"结构性消除 UAF（优于裸指针约定，对应通用规范二.6 测试友好 + 一.2）、职责表明确"刻意不做的事"防 god object、错误一律 `Result`、API 草案 + 验收矩阵体现接口先行；示例无 throw/new/全局变量（除头部模板一条 P2 外）。

### [豁免] docs/internal/00-code-review-remediation.md — 复核文化与验收证据链
对上游审查报告逐条复核（3 处纠正审查方错误）、每 RV 独立"验收证据"段、"不立项/正面结论"防重复处理——契合通用规范三"审查技术债务"与二.7；错误处理全面走 `Result`/`NN_*` 宏族与无条件 fail-fast（RV-01/02 即补齐 abort/Result 语义），严于通用规范一.5。除 P2（§0 基线含 `scan_exprs`/`EngineId` 过期机制）外逐行通过。

### [豁免] docs/contributors/cpp-standards.md — 与《通用规范》的同向部分
§2.1 零手动内存管理（禁 new/delete/裸指针所有权，严于通用规范一.2）、§2.5/§2.6 模块隔离与分层职责（同通用规范一.1/一.2）、§9.1 全项目禁 throw/try/catch + `std::expected`（严于通用规范二.5，属项目铁律 #1 覆盖）——均与通用规范同向或更严，记 [豁免]。上述 3 条 P1 是与 AGENTS 铁律冲突的过期/反向表述，非通用规范豁免范围。

### [豁免] docs/contributors/release-requirements.md — 实跑记录节
§4–§10 的发布实跑记录（含 EngineId、scan_exprs 等当时机制描述）属文档规范 §3.4 明列豁免的"实跑记录节"（时点记录按采集时冻结）；§1–§3 的清单正文现行有效、与 release-policy/CONTRIBUTING 口径一致。逐行通过。

### [豁免] docs/history/history.md — 历史归档按规范豁免记载形式，指导性内容审查通过
文首纪律（"唯一归档处；注释只写当前契约；新增历史追加到对应分组、不回流代码注释"）与 documentation-standard §3.4 完全一致；条目统一"类型/原状/改动/证据/边界"模板且显式标注被推翻的旧结论（如「整仓 clang-format 重排被否决」条附推翻交叉引用）；全文 `throw/try/catch/new/delete` 模式扫描 0 命中；指导性教训（不加 retry 掩盖回归、内存预算、录制生命周期、恒等元对拍、计时口径先于性能结论）与《通用规范》二.5/二.7 同向。**本次审查的正面标杆**。

### [豁免] docs/contributors/documentation-standard.md / release-policy.md / README.md（contributors）— 逐行审查通过
documentation-standard 本身符合自立模板（含 `<!-- doc-audit: allow H -->` 规范引用豁免标记，使用位置正确）；release-policy 三条红线与 CONTRIBUTING/AGENTS 引用一致（真源表消除了多处漂移）；contributors/README 索引与分册内文件一一对应。

### [豁免] 项目规范覆盖（适用于全部 internal 文档）：`Result<T>`/`NN_*` 宏族替代异常、`unique_ptr`/`span` 替代裸指针所有权、L2+ 禁 Matrix 型 I/O 的宿主桥（`upload_span` 等）——均为项目铁律 #1/#2/#12 强制且严于《通用规范》一.5/二.5；文档示例遵循该形态的均记 [豁免]，不计违规。

## 三、区域小结

整体符合度高：internal 台账体系（裁定/验收/证据四段式）与 contributors 规范体系（错误处理宏族、发布三红线、文档八类机器审查）在架构原则上与《通用规范》同向且多处更严（禁异常、禁 new/delete、分层审计门禁），本次 **P0 为零**。最重的问题集中在两点：① **cpp-standards.md 三处与 AGENTS 铁律冲突的旧指导**（分层"仅供参考"、L2 用 Matrix 的示例、assert 前置条件）——它是贡献者第一入口的规范文本，教的恰是项目已用门禁/整改清零的模式；② **"AOT 注册表/scan_exprs 已删"后的机制表述漂移**（README、pitfalls 清单、21/31/33/34 等 10 余处），其中 README 与 pitfalls 防坑清单是现行指导、最误导。值得推广的优点：26 号"机制勘误横幅 + 旧结论处置表"与 history.md 的"类型/原状/改动/证据/边界"归档模板是处理"结论随机制演进过期"的成熟范式，建议给 21/31/33/34 等批量补同款横幅。
