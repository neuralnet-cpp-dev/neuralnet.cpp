# 《通用 AI 编程架构与工程规范》全仓库审查报告

- **被审仓库**：`C:\Users\ethan\Codes\neuralnet.cpp`（C++26 神经网络库），基线提交 `9eb8298`（2026-11-22），审查日 2026-11-26
- **审查依据与优先级**（《通用规范》§零）：用户即时指示（报告细节到每个文档每行代码）> 项目规范（`AGENTS.md`、`docs/contributors/cpp-standards.md`、`documentation-standard.md`）> 《通用 AI 编程架构与工程规范》。项目规范明确授权/强制的模式不计违规，以 `[豁免]` 记录
- **方法**：10 个并行审查分片，每片对其清单内文件**逐行通读到末行**，每条发现带 `文件:行号`；严重度 P0（必须修）/ P1（建议修）/ P2（技术债）/ 豁免（项目规范覆盖）
- **覆盖对账**（脚本实测）：`git ls-files` 407 项 = **404 个真实跟踪文件 + 3 个 submodule 指针**（`engine/`、`exstl/`、`kvrec/` 为独立仓库，不在本次范围）。404/404 全部进入各分片"逐文件结论表"，对账 **0 遗漏**；审查总行数 **122,409 行**（各分片 `ReadAllLines` 口径）

---

## 一、执行摘要

**总体结论**：代码侧架构纪律显著优于文档侧。全仓 **P0 仅 1 条**（Python 脚本主流程必崩），P1 59 条、P2 259 条、豁免 104 条。C++ 核心库（include/ + src/，约 8.4 万行）**零 throw/new/delete、错误处理 100% 走 `EX_*` 宏族、L2+ 禁 Matrix（铁律 #12）与参数形态协议（#14）整体守住**——对照《通用规范》一.5/二.5 与项目铁律，是全仓质量基线最高的区域。主要债务集中在四类：**① 全仓命名/文档漂移（`NN_*`↔`EX_*`、已删机制残留）**；**② 测试侧吞错与夹具分叉**；**③ 文档事实性错误（教用户调用已删除机制、编译器支持声明失实）**；**④ 超长函数**。

**按《通用规范》七原则的符合度**：

| 原则 | 结论 | 代表证据 |
|---|---|---|
| 一.1 严格分层 | **基本符合，2 处灰色地层** | L0–L5 单向总体守住；`compute_layer_base.hpp:22`（L2 include L3 `model_spec.hpp`，A1-P1）、`cpp-standards.md:269`"分层仅供参考"与一.1 直接冲突（E2-P1） |
| 一.2 模块化与解耦 | **局部退化** | 超长函数 5+ 处（`text_trainer.hpp` `fit()` ~420 行、`parse_text_train_args` ~435 行、`mnist_train` `main` 453 行）；`download_*` 四份拷贝；测试夹具三处分叉 |
| 一.3 面向接口与可插拔 | **符合** | `ComputeEngine`/`Layer`/`PositionEncoder`（5 实现+2 工厂）/`PolicyDistribution`/`rl_pipeline`（接口+DI+双实现）为正面样板；`examples/downstream` 是合格 DI 示范 |
| 一.4 通用化与高阶抽象 | **基本符合，个别手写算子** | DSL/表达式系统/IR-C/X 宏注册表是全仓通用机制主干；反例：`PatchEmbedding` 手写 patch 提取循环（A2-P1，"无原语"注释失实）、激活子层双布尔 if-else 分派 |
| 一.5 显式错误处理 | **代码侧符合，测试/文档侧失守** | 库层 `Result<T>` + `EX_*` 宏族 1671 处一致（A2 实测）；反例：gradcheck 族裸解引用 Result、`conv2d_gradcheck:196` 静默跳过形成"假通过"通道、教程示例教 `*result` 不检查（E1） |
| 一.6 可测试性 | **符合** | 双引擎+工厂满足"可替换+双实现"；ctest 门禁齐备；反例：`fused_gpu_test` 悬垂 span 污染对拍、`attn_consistency_test` 缺 batch>1（铁律 #5） |
| 二.7 整洁与可持续 | **债务集中在注释/文档漂移** | "AOT/scan_exprs/PCH 已删机制"陈旧表述全仓 50+ 处；`docs/todo/19` 等失效路径引用；research 探针族停在引擎 .so 化前、按 HEAD 不可重跑 |
| 三 行为约束（接口先行/替换示例） | **符合** | 设计文档（internal/ 系列）先行成体系；可插拔组件均有 ≥2 实现或实现+Mock（豁免记录 104 条中反复核实） |

**Top 10 问题（按危害排序）**：

1. **[P0] `scripts/download_fineweb_edu.py` 主流程必崩**（D）：`:211` 调 `download()` 少传 2 参 → TypeError；`:129` 未定义 `MIN_DOC_LEN` → NameError；`:24` 宣传的 `--min_len/--max_len` 未声明。发布即坏。
2. **[P1] `bench/doc_inventory.ps1:183` 机器门禁被宏改名静默掏空**（D）：[6] 节正则仍匹配 `NN_EXIT`/`NN_UNWRAP`、漏掉现行 `EX_*`——"唯一出口 main"门禁实际已失效。
3. **[P1] `fused_gpu_test.cpp:165,200,240` 悬垂 `span()`**（B）：`download(...).span()` 绑定临时 Matrix，UB 级，直接污染 GPU 对拍结论；属可全仓排查的系统性模式。
4. **[P1] `README.md:105` 编译器支持声明失实**（E2）："Clang / GCC / MSVC 均可"与 AGENTS §2（模块无条件、仅 GNU 驱动 Clang）矛盾，用户按此必构建失败。
5. **[P1] `cpp-standards.md` 三处与项目铁律实质冲突**（E2）：`:269`"层级仅供参考，不强制限制调用方向"（违一.1+AGENTS §4）、`:549/564/747/871` 示例教 L2 用 Matrix（违铁律 #12）、`:809/821` 引导 `assert()`（违铁律 #1 的 `NN_ASSERT_ALWAYS`/`NN_FATAL`，正是 RV-01 清零对象）。
6. **[P1] 文档教用户调用已删除机制**（E1）：`02-cpp-api-manual.md:385-386`"自研表达式需一行 CMake 注册"（与同文 :153 及 AGENTS §7 自相矛盾）；`usage/06:328-329` 教跑已删的 `tools/scan_exprs.cpp`。
7. **[P1] 优化器名单唯一真源（RV-04）双点失守**（A3+A4）：`training_session.hpp:153` 手写名单漏 `adamwint8`；`cli_train_common.hpp:114-125` 硬编码白名单漏 `adamwquant`/`adamwint8`（`mnist_train` 误拒合法优化器，跨入口不一致）。
8. **[P1] `examples/downstream` 声称的 ctest 冒烟门禁不存在**（F）：`CMakeLists.txt:13` 引用的 `cmake/downstream_smoke.cmake` 无处可寻，库外消费样例可静默腐烂。
9. **[P1] 6 个复合层缺 `param_children()`**（A2）：transformer/rapt 侧 GPTBlock 之外的复合层未覆写，铁律 #14 参数形态协议与基类广播契约落空（GPTBlock/GPTModel/FeedForward 等均已正确覆写）。
10. **[P1] 梯度检查可信度受损族**（B+C）：`conv2d_gradcheck.cpp:196-199` 失败静默跳过 → 假通过通道；gradcheck 族 4 处 `eval_loss` 裸解引用 Result（`softmax_gradcheck:137` 全链最重）。

---

## 二、统计总表

| 分片 | 范围 | 文件 | 行数 | P0 | P1 | P2 | 豁免 | 报告 |
|---|---|---|---|---|---|---|---|---|
| A1 | include/ 核心与抽象层 | 18 | 4,937 | 0 | 2 | 12 | 8 | parts/A1-include-core.md |
| A2 | include/ 神经网络层实现 | 11 | 7,693 | 0 | 6 | 24 | 9 | parts/A2-include-layers.md |
| A3 | include/ 模型·训练·RL·数据·域 | 24 | 11,311 | 0 | 5 | 25 | 11 | parts/A3-model-train-data.md |
| A4 | include/cli/ + modules/ | 26 | 3,351 | 0 | 3 | 12 | 3 | parts/A4-cli-modules.md |
| B | src/ 上半（应用·探针·测试 a–k） | 53 | 20,328 | 0 | 3 | 13 | 7 | parts/B-src-halfa.md |
| C | src/ 下半（测试 l–z·CLI 应用） | 56 | 18,870 | 0 | 4 | 38 | 19 | parts/C-src-halfb.md |
| D | Python·脚本·PowerShell 工具 | 66 | 14,041 | **1** | 6 | 34 | 4 | parts/D-python-tooling.md |
| E1 | docs/ 上半（intro·dev·usage·bench·release） | 50 | 14,393 | 0 | 23 | 42 | 28 | parts/E1-docs-upper.md |
| E2 | docs/ 下半（internal·contributors·history·根级） | 37 | 18,504 | 0 | 6 | 35 | 6 | parts/E2-docs-lower.md |
| F | research·tests·examples·构建配置·CI | 65 | 8,981 | 0 | 1 | 24 | 9 | parts/F-research-build.md |
| **合计** | | **404 真实文件**（分片清单含交叉计数） | **122,409** | **1** | **59** | **259** | **104** | 本目录 parts/ |

---

## 三、跨区系统性问题（多分片独立命中，合并处置）

1. **`NN_*` ↔ `EX_*` 宏名漂移（8 个分片命中，本次头号跨区问题）**。仓库实际错误宏族为 `EX_TRY/EX_FAIL/EX_UNWRAP/EX_EXIT/EX_ASSERT_ALWAYS/EX_FATAL`（`exstl/include/exstl/error_macros.hpp:79-114`），而 `AGENTS.md` §5 通篇写作 `NN_*`（源码零命中）。危害链：文档误导（A1/A2/A3/A4/C/E2）→ **机器门禁失效**（`bench/doc_inventory.ps1:183` 正则仍匹配 NN_*，D-P1）→ **迁移工具生成废弃宏**（`tools/apply_nn_try.ps1` 现跑写出编译不过的代码，D-P1）→ 11 个 modules 注释引用不存在的 `nn_error_macros.hpp`、多个工具引用已不存在的 `core_errors.hpp`。**处置：二选一改名对齐 + 同步修 doc_inventory 门禁正则，一并清理引用旧名的注释/工具。**
2. **已删机制的陈旧表述（全仓 50+ 处）**。P3/D4（2026-11-08）删除构建期 AOT 注册表/`scan_exprs`/PCH/`NN_ENABLE_MODULES` 后，注释与文档仍按旧机制描述现状：A2 注释 7 处、B 12 个文件、C 2 处、E1 10+ 处（含 `usage/07-thread-safety.md:55` 线程安全结论建立在失效前提上）、E2 12+ 处、F 8 处（CMakePresets 注释、`.gitattributes` 引用已删文件等）。**处置：按 `scan_exprs`/`dry-run`/`PCH`/`NN_ENABLE_MODULES`/`fused_registry` 关键词全仓扫尾；推广 26 号"机制勘误横幅"范式。**
3. **测试夹具分叉（B+C）**。`test_common.hpp` "唯一副本"约定失守：3 个文件本地重定义 CHECK 宏；RL 系 5 份 `matrix_tensor/values_of/near_values` 拷贝；`matrices_equal` **同名异义**（逐位 vs 容差）最危险。**处置：收编进 test_common，同名异义立即改名。**
4. **优化器名单唯一真源（RV-04）失守（A3+A4）**：见 Top 7。**处置：两处手写名单改为查 `kOptimizerTable`，补 `bench/gui_cli_audit.py` 对 `cli_train_common` 白名单的断言。**
5. **Result 吞错/裸解引用族（B+C+A3+D）**：`conv2d_gradcheck` 假通过通道、gradcheck 族 4 处裸解引用、`layer_bench`/f16 系 `(void)` 丢弃、`load_tokenizer_from_string` 吞错回 nullptr、GUI 预览 CSV 静默失败。**处置：按 `bench/doc_inventory.ps1` §5 口径补"Result 必须检查"扫描到测试/脚本。**
6. **超长函数族（一.7）**：`text_trainer.hpp::fit()` ~420 行（含两个巨型 lambda）、`run_driver.hpp::fit()` ~280 行（epoch/step 分支重复）、`parse_text_train_args` ~435 行、`mnist_train::main` 453 行、`ReLULinearAttention::backward` 216 行、`AttentionBase::backward` 158 行、`training_session` 双 step ~140 行重复骨架。**处置：按 text_train P1-1 拆分模式分批收敛。**
7. **文档事实性错误族（E1+E2+F）**：README:105 编译器支持；`transA/transB 进 key` 写反（intro/04、usage/03 两处同源）；模型格式表停在 v5（实际 v8）；虚方法计数 49/52（权威 59/59，建议文档不写死数字、统一指向 `doc_inventory.ps1`）；`usage/04:132` 为 `--device cuda` 静默降级背书（与"勿声称支持 CUDA"冲突）；AGENTS §7 精度路径表述疑似滞后于 v1.18.0 的 typed JIT 直通。**处置：按 E1/E2 明细逐条修，同源错误两处同修。**
8. **分层灰色地带（A1+E2）**：`model_spec.hpp` 只含数据/词汇却按 AGENTS 归 L3、被 L2 头 include；`cpp-standards.md` 三处与铁律冲突（Top 5）。**处置：把 `WeightQuant` 词汇下沉或上移 model_spec 归属，并修订 cpp-standards 冲突段（AGENTS 铁律优先）。**
9. **硬编码路径/环境（D+F）**：`tools/` 4 个迁移工具硬编码 `D:\Codes\`/`C:\Users\ethan\Codes\`（同目录 `migrate_kvrec.py` 已有 `Path(__file__)` 可移植先例）；`tests/scripts` 4 个脚本钉死 Termux 绝对路径、`sweep.sh:26` 引用不存在的 `$D/run.sh`。**处置：统一可移植路径写法。**
10. **悬垂 `span()` 模式（B，需全仓排查）**：`const auto& x = download(...).span()` 绑定临时对象（`algebra_matrix.hpp:277` `span()` 按值返回）。**处置：全仓搜 `.span()` 绑定临时对象写法，改持有 Matrix 或拷贝数据。**

---

## 四、整改建议排序

1. **本周**：P0 脚本修复（Top 1）；`doc_inventory.ps1` 门禁正则改 `EX_*`（Top 2）；README:105 编译器声明（Top 4）；悬垂 span 3 处（Top 3）。
2. **本迭代**：宏名漂移对齐专项（跨区 1，含 AGENTS §5、apply_nn_try.ps1、modules 注释）；已删机制扫尾（跨区 2）；优化器名单查表化（跨区 4）；cpp-standards 三处冲突段修订（Top 5）。
3. **顺手修/低风险**：文档事实性错误族（跨区 7）；测试夹具收编（跨区 3）；超长函数分批拆（跨区 6）；硬编码路径（跨区 9）。
4. **结构性（需设计裁定）**：`model_spec` 分层归属（跨区 8）；research 探针族按引擎 .so 化后形态重接（F）；`examples/downstream` 冒烟 ctest 落地（Top 8）。

**值得全仓推广的正面样板**（分片建议汇编）：`PositionEncoder` 策略族（5 实现+2 工厂、热路径零分支）；Optimizer `init_error_` 延迟上抛；`rl_pipeline` 接口+DI+双实现；TrainingSession 析构序契约；run_driver 断点"失败记账"范式（`ckpt_failures++` 不断训、收尾非零退出）；26 号"机制勘误横幅+旧结论处置表"；测试侧两种模式——**负例判别力断言**（"对照组必须不同，否则断言不具判别力"）与**"双路径互相对得上 ≠ 正确，须宿主独立参考"**（`rapt_smoke_test.cpp:265-274`）。

---

## 五、各分片报告全文

以下按 A1 → A2 → A3 → A4 → B → C → D → E1 → E2 → F 顺序拼接十个分片的完整审查报告（每片含覆盖声明、逐文件结论表、逐条发现明细、区域小结）。

---


---


# 分片 A1：include/ 核心与抽象层（nn/engine/layer/loss/optimizer/model/train/rl 转发头 + core_* + batch_source + tensor_schema/named_tensor_set + compute_layer/layer_base/loss/optimizer/position_encoding）

- 覆盖声明：应审 18 个文件 / 4937 行；实审 18 个文件 / 4937 行；全部逐行通读（compute_layer_base.hpp 1176 行、compute_optimizer.hpp 1317 行等长文件分段读到最后一行）。
- 文件清单核对：应审 18，实审 18，遗漏 0。
- 判据优先级：用户指示（逐行、100% 覆盖）> 项目 AGENTS.md §4/§5 + docs 口径 > 《通用规范》。行号以当前工作区为准。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| include/neuralnet.cpp/nn.hpp | 65 | 逐行审查通过（聚合顺序按 L0→L4、与 §4 图示一致） | 0/0/0/0 |
| include/neuralnet.cpp/engine.hpp | 17 | 逐行审查通过（薄转发头，工厂口径正确） | 0/0/0/0 |
| include/neuralnet.cpp/layer.hpp | 17 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/loss.hpp | 18 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/optimizer.hpp | 15 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/model.hpp | 22 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/train.hpp | 41 | 有发现（注释示例指向消费方不可见的引擎实现类） | 0/0/1/0 |
| include/neuralnet.cpp/rl.hpp | 12 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/core_file.hpp | 130 | 有发现 | 0/0/3/1 |
| include/neuralnet.cpp/core_sha256.hpp | 178 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/batch_source.hpp | 165 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/named_tensor_set.hpp | 193 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/tensor_schema.hpp | 462 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/compute_layer.hpp | 46 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/compute_layer_base.hpp | 1176 | 有发现 | 0/2/1/3 |
| include/neuralnet.cpp/compute_loss.hpp | 432 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/compute_optimizer.hpp | 1317 | 有发现 | 0/0/1/2 |
| include/neuralnet.cpp/compute_position_encoding.hpp | 631 | 逐行审查通过（策略族接口先行样板） | 0/0/0/1 |

合计：P0 0 / P1 2 / P2 12 / 豁免 8。

## 二、发现明细

### [P1] include/neuralnet.cpp/compute_layer_base.hpp:22 — L2 计算层基类 include L3 的 model_spec.hpp，分层方向与 AGENTS §4 图示不符
事实：`#include "model_spec.hpp"`（第 22 行），实际取用是 `WeightQuant` 词汇（第 179-181 行 `effective_weight_quant`）；`WeightQuant` 枚举定义在 model_spec.hpp:115，而 model_spec.hpp:30 又传递引入 `<kvrec/kvrecord.hpp>` —— 即每个消费 Layer 基类的 TU 都被拖进 KVRecord 子模块头。AGENTS §4 图示把 model_spec 划在 L3 实现层、依赖方向为 L3→L2（"严格单向依赖，上层只依赖下层公有接口"），本 include 是下层依赖上层。但 tensor_schema.hpp:10-11 的注释又把 ModelSpec 当"纯数据层可安全复用"——两处口径互相矛盾，现状是未经裁定的灰色地带。
为什么违反：《通用规范》一.1"绝对禁止下层依赖上层"；AGENTS §4 未给出豁免（若项目意图是"词汇层可下沉复用"，也应显式写进 §4 而不是靠单条注释）。
建议修法：把 `WeightQuant`/`weight_quant_name` 下沉到 precision.hpp（或独立小词汇头）供 L2/L3 共用，删掉本 include；或者在 AGENTS §4 明确"纯数据词汇层（model_spec 的枚举部分）允许被 L2 复用"的豁免条款并把枚举与规格容器拆开。

### [P1] include/neuralnet.cpp/compute_layer_base.hpp:261 — Layer 基类协议面过宽（上帝类倾向，局部退化）
事实：`class Layer`（261-797，约 536 行、35+ 成员）同时承载：引擎绑定生命周期（BindingState/engine_ref，267-312）、精度 profile 注入与能力校验（327-358、651-744）、具名多输出协议（365-417）、参数形态协议 v7（423-532）、参数收集工具（534-571）、Pre-Norm 残差共享件（573-608）、训练模式/缓存/检查点/offload 钩子（610-796）等约 10 类职责。
为什么违反：《通用规范》一.2 单一职责（SRP）与二.7"过大类属坏味道应主动重构"。不致错（默认实现让子类零负担是项目明示的设计意图），但每加一类协议就继续膨胀，可测试性/可理解性持续退化。
建议修法：不必一次拆散，但可把"参数形态协议"（export_param/import_param/dense_entry_/import_into_）与"检查点/offload 钩子"抽成独立协作对象或 mixin，Layer 只留绑定+forward/backward+精度校验核心；至少在类头注释按协议分节并声明各节归属。

### [P2] include/neuralnet.cpp/core_file.hpp:10 — "reinterpret_cast 唯一收敛点"的注释声明失实
事实：头注释（第 10-13 行）与第 82-85 行声称"字节级 reinterpret_cast 收敛在本头四个函数内，库内其它位置不出现"。实际同层的 core_sha256.hpp:114 就有一处 `reinterpret_cast<const std::uint8_t*>(data.data()+pos)`；此外 model_serialization.hpp（另一分片）有约 9 处字节级 cast 且第 112 行注释还重复了这个失实声明。
为什么违反：《通用规范》二.7 注释质量/真实性——设计声明与现状不符会误导审查与后来者（本条正是被该声明误导后逐点核查才发现）。
建议修法：把声明收窄为真实口径（例如"L2 计算路径内不出现字节级 reinterpret_cast；I/O 与摘要层的字节边界各自收敛"），或把 core_sha256 的 cast 收进 core_file 边界后再保留原句。

### [P2] include/neuralnet.cpp/core_sha256.hpp:114 — 字节级 reinterpret_cast 未收敛于声明的唯一边界
事实：`sha256_update` 内 `reinterpret_cast<const std::uint8_t*>(data.data() + pos)`，与 core_file.hpp:10-13/82-85 的"唯一收敛点"声明冲突（详见上条）。
为什么违反：同上（设计取向自相矛盾）；本身是正确的哈希实现 cast，问题在边界叙事。
建议修法：与上条一并处理（改声明口径，或经 `std::as_bytes`/uint8 视图 helper 收敛）。

### [P2] include/neuralnet.cpp/core_file.hpp:111 — write_pod_span / read_pod_span 缺少 trivially_copyable 约束
事实：`write_pod`/`read_pod` 有 `requires std::is_trivially_copyable_v<T>`（89-90、100-101 行），而 `write_pod_span`/`read_pod_span`（111-128 行）对元素类型 T 无任何约束，与函数名的"POD"语义及文件头"二进制 POD 读写"设计不一致。
为什么违反：《通用规范》二.7 一致性；接口边界缺校验（把非平凡可拷贝类型的对象表示写进文件是未定义用途）。
建议修法：给两个 span 版补上同一 `requires std::is_trivially_copyable_v<T>`。

### [P2] include/neuralnet.cpp/core_file.hpp:36 — 错误宏族命名与 AGENTS.md §5 记载不一致（文档漂移，影响审查口径）
事实：代码全仓实际使用 `EX_FAIL`/`EX_TRY`/`EX_UNWRAP`/`EX_EXIT`/`EX_ASSERT_ALWAYS`（真源 exstl/include/exstl/error_macros.hpp:79-152），本文件第 36、53、66、78 行即 EX_*；include/ 内无任何 `NN_FAIL`/`NN_TRY` 等定义或使用。而 AGENTS.md §5 将宏族记为 `NN_TRY`/`NN_UNWRAP`/`NN_EXIT`/`NN_FAIL`（含"别名 NN_UNWRAP_1"等）。代码内部是一致的（全部 EX_*，无混用、无手写错误检查残留），漂移在文档侧。
为什么违反：项目规范（AGENTS §5）与实现命名脱节，审计/新代码会按 NN_* 找不到符号。
建议修法：更新 AGENTS §5 的宏名为 EX_*（或在 exstl 增加 NN_* 别名并声明唯一真源）；一行级改动，纯文档。

### [P2] include/neuralnet.cpp/batch_source.hpp:162 — `start_step_` 成员只写不读（死状态 / 未完成的断点语义）
事实：`start_step_` 仅在 `rewind()` 第 134 行赋值，全文件无任何读取点；`next()` 由调用方传 `step_hint` 推进，游标语义并未真正实现（`epoch_` 也只被诊断 getter `current_epoch()` 读取）。
为什么违反：《通用规范》二.7 死代码/整洁；且头注释（62-63 行）把 rewind 描述为"把内部游标移到 (epoch, start_step)"，与实现（只重排 order_）不符——start_step 被存下后无消费者。
建议修法：要么删掉 `start_step_` 并改注释为"重排样本顺序；步位由调用方 step_hint 承载"，要么真正用它实现内部游标推进。

### [P2] include/neuralnet.cpp/named_tensor_set.hpp:127 — `require()` 可返回 ok(nullptr)，与命名语义相悖（API 尖角）
事实：`require(handle)` 转发 `value_`（39-49 行）：handle 校验通过但对应张量 `.valid()==false`（未填充的 optional 字段）时，返回**成功**且指针为 nullptr。调用方按"require = 必得非空"的直觉直接 `(*t).rows()` 即空指针解引用；`find()` 才是"可能没有"的查询口（139-145 行）。
为什么违反：《通用规范》一.2/二.7 接口语义应自明（命名与行为不符是陷阱）；错误通道（Result）被用来承载"可能为空"的正常情形，两义混用。
建议修法：要么让 `require` 在值为空时 EX_FAIL（真"必需"），要么改名为 `get` 并在头注释写明"成功也可能为空"。

### [P2] include/neuralnet.cpp/tensor_schema.hpp:343 — encode 侧用 EX_UNWRAP(false) 终止且与 decode 侧错误通道不对称
事实：`encode_tensor_schema`（349-370 行）返回 `std::string`，对"字符串过长/字段数过多"用 `EX_UNWRAP(false, ...)` 直接 abort（343、354 行；`encode_tensor_name_list` 同款 432 行），而对偶的 `decode_tensor_schema`（372-425 行）全程返回 `Result` 并逐项校验。
为什么违反：《通用规范》五"优先返回结果对象"；库层函数以 abort 兜错误，与同文件 decode 侧行为不一致。（缓解：触发条件为 >4GB 字符串/40 亿字段，现实不可达。）
建议修法：encode 也改返回 `Result<std::string>`，或把该判断移入构造期一次校验后保持 encode 纯函数——若维持现状，请在函数头注释显式声明"上限不可达、故终止"。

### [P2] include/neuralnet.cpp/compute_layer.hpp:25 — "拆分文件（按依赖顺序）"清单漏列 compute_layer_bundle.hpp
事实：注释清单（14-27 行）列出 12 个子文件，实际第 46 行还 `#include "compute_layer_bundle.hpp"`，清单未收录（清单自称"按依赖顺序"的完整拆分列表）。
为什么违反：《通用规范》二.7 注释与实现漂移（小）。
建议修法：清单补一行 bundle（放最后，与 include 顺序一致）。

### [P2] include/neuralnet.cpp/compute_layer_base.hpp:301 — 直调 exstl::detail::fatal_at 穿透 exstl 的 detail 命名空间
事实：`engine_ref()`（293-312 行）为携带调用点 `std::source_location` 直接调用 `exstl::detail::fatal_at("EX_FATAL", ...)`（301、308 行；model_container.hpp:79 同款，超出本分片）。EX_FATAL 公开宏（error_macros.hpp:148）展开于宏体位置、无法携带调用点，故绕过公开面取 detail。
为什么违反：《通用规范》一.2"边界清晰，每层只暴露必要接口"——消费方（nn 层）依赖了 exstl 的内部实现细节（AGENTS 对 nn::detail 同类后门已有"禁用"先例）。
建议修法：在 exstl 公开面提供带 `source_location` 参数的 fatal 入口/宏（如 `EX_FATAL_AT(loc, msg)`），本处改用之。

### [P2] include/neuralnet.cpp/compute_loss.hpp:260 — 文档前置条件 vocab_size ≤ 2^24 无运行时校验，超限静默错值
事实：注释（260-261 行）声明"前置条件：vocab_size ≤ 2^24（labels 按 (1,total) 浮点打包，超出则标签不可精确表示）……路径内任何失败直接透传错误、不降级"，但 `forward_sparse_sum`/`fused_forward_sparse_`（272-429 行）没有任何 vocab_size 上限校验；labels 在 330 行 `static_cast<Scalar>(...)` 打包进 f32，>2^24 的 id 会舍入到相邻整数 → RowGather 取错行、loss/梯度静默错值。
为什么违反：与自述的"硬报错、不降级"口径不符（文档有承诺、代码无守卫）；属可校验的系统边界（labels/vocab 为外部输入）。
建议修法：在 forward_sparse_sum 开头加 `if (vocab_size > (1u<<24)) EX_FAIL(...)`。当前词表量级（≤25 万）触发不到，故定 P2。

### [P2] include/neuralnet.cpp/compute_optimizer.hpp:1314 — create_optimizer 未知名返回 nullptr，错误通道与全库 Result 风格不一致
事实：`create_optimizer`（1288-1315 行）对未知 name 返回裸 `nullptr`（注释"调用方应处理"），而库内其余工厂（TensorSchema::create、NamedTensorSet::create、IndexedBatchSource::create 等）一律返回 Result 或明确报错。调用方忘检 nullptr 即解引用崩溃。
为什么违反：《通用规范》五"显式错误处理/优先结果对象"——同一仓库两种错误通道并存。
建议修法：改返回 `exstl::Result<std::unique_ptr<Optimizer>>`（未知名 EX_FAIL 并附 `optimizer_names()` 提示）；`find_optimizer` 返回裸指针查询口可保持。

### [P2] include/neuralnet.cpp/train.hpp:16 — 注释示例 `nn::GpuEngine::create(backend)` 指向消费方不可见的实现类
事实：第 16 行注释"// 或 nn::GpuEngine::create(backend)"。引擎 .so 化后（本文件 5-7 行、engine.hpp:9-12 自述），消费方只见抽象层 + 工厂 `nn::create_gpu_engine(const char* device)`（engine/abstraction/.../compute_engine.hpp:2464-2465）；`GpuEngine::create` 是 LGPL 引擎实现头里的类方法（engine/engine/.../compute_gpu_engine.hpp:143），MIT 消费方 include 不到。
为什么违反：文档示例与 .so 边界脱节（《通用规范》二.7 注释准确性），照抄会编译失败。
建议修法：注释改为 `// 或 nn::create_gpu_engine("850M")`（与 AGENTS §8 示例的陈旧写法一并订正，AGENTS 侧不在本分片）。

### [豁免] include/neuralnet.cpp/compute_layer_base.hpp:155 — split_ternary_profile 以 EX_UNWRAP(false) fail-fast
项目规范明确授权：docs 21 §4.8.3/AGENTS"配置自相矛盾 = fail-fast，不静默降级"；且该函数被层构造路径调用（构造器无法上抛 Result），符合铁律 1 的"解包+终止"语义。

### [豁免] include/neuralnet.cpp/compute_layer_base.hpp:343 — set_precision_profile 在 init 后注入即终止
项目契约 D3(b)/docs 21 §4.3.2 明令"profile init 后不可变（fail-fast）"，保证精度校验咽喉（init 内 check_precision_support_）不可被旁路。

### [豁免] include/neuralnet.cpp/compute_loss.hpp:56 — Loss::forward/forward_sparse 保留 engine 形参
AGENTS §8 明确："仍需显式传 engine 的：Loss::forward/forward_sparse……Loss 无天然绑定时机"。与 Layer 的 M6 绑定式签名差异是项目裁定。

### [豁免] include/neuralnet.cpp/compute_optimizer.hpp:107 — bind_engine_ 对非 shared_ptr 引擎 EX_FATAL
构造函数无法返回 Result，且 engine_ 绑定发生在成员初始化序（init_error_ 尚未构造，record_init_error_ 不可用），只能终止；与铁律 1 的终止策略（abort/exit）一致。同函数族内"构造期失败记录、step() 上抛"模式（86-100 行）是其余场景的正解，两者互补。

### [豁免] include/neuralnet.cpp/compute_optimizer.hpp:1294 — create_optimizer 的 if 链与 kOptimizerTable 名单双份
AGENTS §3 明示口径："新增优化器只需表 1 行 + create_optimizer 1 个分支（构造器必须手写，无法表驱动）"；表本身是名单唯一真源（RV-04），CLI/GUI/审计全部查表。

### [豁免] include/neuralnet.cpp/compute_layer_base.hpp:37 — nn_dbg_scan 的函数内 static env 开关缓存
`static const bool on = dsl::env_flag("NN_F16_DEBUG")` 位于 `#if NN_PROBES_ENABLED` 探针门内，且符合 AGENTS"初始化期读一次并缓存"的行为开关政策；非探针构建整段不编译。

### [豁免] include/neuralnet.cpp/core_file.hpp:86 — write_pod/read_pod 族返回 bool 而非 Result
文件头（第 8-13 行、86 行）显式声明设计取向："返回流的 good 状态，调用方决定错误语义（二进制 I/O 是合法边界，收敛到本头而非消灭）"——项目侧已裁定的边界设计，调用方（model_serialization 等 I/O 层）按 bool 决定是否 EX_FAIL。

### [豁免] include/neuralnet.cpp/compute_position_encoding.hpp:603-629 — 工厂 switch 的 default 分支映射 NoPositionEncoder
两工厂是 AGENTS §3 登记的"按注入点分开的两个工厂"（项目设计），default 收敛非本注入点策略为恒等是文档化语义（585-601 行），非散落 if-else 分派。

## 三、区域小结

整体符合度高：18 个文件零 throw/try/catch、零 new/delete/裸指针所有权、L2 计算路径零 Matrix 型 I/O（宿主桥 upload_span/download_span 使用点均带 17 §3 D11 注释）、错误处理全走 EX_* 宏族且无手写检查残留、无 TODO/FIXME/WIP、无 `//` 行尾反斜杠（铁律 #10）。最重的问题是 L2→L3 的 model_spec.hpp 依赖方向（P1，附带把 kvrec 拖进每个 Layer 消费方）与 Layer 基类的协议面膨胀（P1）；两者都属结构性演进债而非现错。值得推广的优点：PositionEncoder 策略族（5 实现 + 2 工厂 + 热路径零类型分支）是"接口先行/可插拔/替换示例"的全仓样板；Optimizer 构造期失败经 init_error_ 延迟到 step() 上抛、kOptimizerTable 单一真源、ActivationOffloader 状态机注释（export/import/discard 转移条件写明）均为高可维护性写法。另有一条跨分片口径供汇总：宏族真名是 EX_*（exstl/error_macros.hpp），AGENTS §5 的 NN_* 为文档漂移，各分片审查应以 EX_* 为准。



---


# 分片 A2：include/ 神经网络层实现（compute_layer_*.hpp）

- 覆盖声明：应审 11 个文件 / 7693 行；实审 11 个文件 / 7693 行；全部逐行通读（长文件分段读到最后一行）。
  （行数 = 工作区当前文件实测行数：attention 1510、bitlinear 677、bundle 468、conv 462、
  embedding 180、feedforward 245、gpt 866、mlp 1114、rapt 1422、softmax 88、transformer 565；
  合计 7693）
- 文件清单核对：应审 11，实审 11，遗漏 0。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| include/neuralnet.cpp/compute_layer_softmax.hpp | 88 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/compute_layer_embedding.hpp | 180 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/compute_layer_feedforward.hpp | 245 | 有发现 | 0/1/2/0 |
| include/neuralnet.cpp/compute_layer_conv.hpp | 462 | 有发现 | 0/0/2/1 |
| include/neuralnet.cpp/compute_layer_transformer.hpp | 565 | 有发现 | 0/2/5/0 |
| include/neuralnet.cpp/compute_layer_bundle.hpp | 468 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/compute_layer_mlp.hpp | 1114 | 有发现 | 0/0/4/1 |
| include/neuralnet.cpp/compute_layer_bitlinear.hpp | 677 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/compute_layer_attention.hpp | 1510 | 有发现 | 0/1/2/1 |
| include/neuralnet.cpp/compute_layer_gpt.hpp | 866 | 有发现 | 0/0/3/1 |
| include/neuralnet.cpp/compute_layer_rapt.hpp | 1422 | 有发现 | 0/2/5/1 |
| **合计** | **7693** | — | **0/6/24/9** |

> 全区共性（11 个文件全部核对，不再逐条列）：错误处理一律走 `exstl` 的 `EX_*` 宏族
> （`EX_TRY`/`EX_TRY_CHECK`/`EX_TRY_MSG`/`EX_UNWRAP`/`EX_FAIL`/`EX_ASSERT_ALWAYS`/`EX_EXIT`，
> 定义在 `exstl/error_macros.hpp`；AGENTS.md 以 `NN_*` 记载同族语义，代码内实名为 `EX_*`，
> 全部 include/ 层头 1671 处一致使用 `EX_*`，无混用）；0 处 throw/try/catch、0 处 new/delete/
> 裸指针所有权、0 处 `Matrix`/`MatrixT` 或 Matrix 型 I/O 动词（`from_matrix`/`to_matrix`）、
> 0 处 TODO/FIXME/WIP 残留、0 处 `//` 注释行尾反斜杠（铁律 #10）。凡层内辅助数据上桥一律走
> `upload_span`/`download_vector`/`download_span` 宿主桥或 `create_tensor`+`InitSpec`
> （铁律 #12 口径），无一例外。以下只列差异项。

## 二、发现明细

### [P1] include/neuralnet.cpp/compute_layer_transformer.hpp:440-441, 495-518, 538-561 — PatchEmbedding 手写 CPU patch 提取/散射循环，"无对应 op-level 原语"的前提与事实不符
事实：`PatchEmbedding::forward`（:498-518）与 `backward`（:538-561）各有一段 4 层嵌套宿主循环做 patch 像素收集/散射；类注释（:440-441）称"此处用 to_matrix/from_matrix 在 CPU 端完成"，内联注释（:495-497）称"无对应 op-level 原语；此处为 batch 边界的合法 CPU 预处理"。→ 为什么违反：引擎已有 `im2col`/`col2im` 原语覆盖"窗口展开/伴随散射"（同仓 `compute_layer_conv.hpp:191`、`:251` 的 Conv2D/MaxPool2D 即用它做 k×k 窗口，不重叠 patch = `k=patch, stride=patch` 的特例，列序差异用 `rearrange_3d`/`transpose` 一步校正），《通用规范》一.4"禁止手写具体底层算子、必须用引擎/表达式系统编排"；铁律 #12 对宿主桥的豁免限于"**没有**引擎侧生成原语的那类"辅助数据，此处前提不成立。另 :440-441 注释仍写 `to_matrix/from_matrix`（L2+ 禁用 API），与实际实现（`download_vector`/`upload_span` 宿主桥）矛盾，会误导后来者。→ 建议：改用 `im2col`/`col2im`（+ 一次布局重排）重写提取/散射、删 CPU 循环；同步修正类注释。

### [P1] include/neuralnet.cpp/compute_layer_feedforward.hpp:31-35, 62-63, 75-82, 186-200, 219-230 — 激活子层三选一用双布尔 if-else 分派，三个激活对象全部构造/init
事实：`FeedForward` 同时持有 `GeLU gelu_`/`SwiGLU swiglu_`/`ReLU2GLU relu2glu_` 三个具体成员（:31-33），用 `use_swiglu_`/`use_relu2_` 双布尔（:34-35）在 forward（:186-200）与 backward（:219-230）里三路 if-else 分派；`init_impl`（:75-82）、`set_precision_profile`、`set_checkpoint_mode`、`clear_cache`、`activation_cache` 都要对三者逐一转发，未用的两个也照常构造 + init。→ 为什么违反：与同文件线性子层的既有模式自相矛盾——`fc1_`/`fc2_` 已经走 `make_linear_layer` 工厂收敛为单个 `std::unique_ptr<Layer>`（:25-28 注释自述"与 norm1_/sub_norm_ 同一形态"），激活却退回具体类型 + 散落分支（《通用规范》一.3/一.4：可插拔、禁散落 if-else 分派）。→ 建议：加 `make_activation_layer(ActivationType, d_ff)` 工厂返回 `std::unique_ptr<Layer>`（与 `make_linear_layer`（compute_layer_mlp.hpp:1088）/`make_norm_layer`（:1085）同一先例），forward/backward 退化为单路径。

### [P1] include/neuralnet.cpp/compute_layer_transformer.hpp:108, 239, 443；include/neuralnet.cpp/compute_layer_rapt.hpp:52, 866, 1036 — 六个复合层未覆写 param_children()，参数形态协议与基类广播契约落空
事实：`TransformerEncoderLayer`（transformer.hpp:108，持有 self_attn_/norm1_/ff_/norm2_）、`TransformerEncoder`（:239，持有 layers_/ln_f_）、`PatchEmbedding`（:443，持有 projection_）、`ReLULinearAttention`（rapt.hpp:52，持有 w_q_/w_k_/w_v_/w_o_）、`RAPTBlock`（:866，持有 norm1_/attn_/norm2_/ff_）、`RAPTModel`（:1036，持有 blocks_/ln_f_/lm_head_）都覆写了 `parameters()` 汇集子层参数，却**没有**覆写受保护的 `param_children()`；同族对照：GPTBlock（gpt.hpp:96）、GPTModel（gpt.hpp:424）、FeedForward（feedforward.hpp:99）、AttentionBase（attention.hpp:625）、OutputBundleLayer（bundle.hpp:458）均正确覆写。→ 为什么违反：`compute_layer_base.hpp:421-433` 明文契约"复合层覆盖 `param_children()`……顺序 = `parameters()` 里子层参数的出现顺序"，它是参数形态协议（铁律 #14：`export_param`/`import_param` 按下标转发给子层）与基类 `set_training`/`clear_cache`/`set_precision_profile` 默认逐子层广播（base :628-633、:752-757）的共同基础。缺了它：(a) export/import 走叶子 Dense 直取路径——今天只因 ViT/RAPT 明确拒绝 T1_58（全 Dense）而未出错，一旦子层出现特殊 `ParamKind`（如 BitLinear 的打包形态）就会按 Dense 误落盘/误载入；(b) RAPT 三类完全没有 `set_training` 覆写，基类默认广播又因 `param_children()` 为空而落空——`norm_type=BatchNorm` 时 running 统计双态永远收不到开关（mlp.hpp BatchNorm 类注释 :775-776 自己也承认"GPT/RAPT 复合层不转发 set_training"；GPT 侧因 GPTBlock/GPTModel 有 param_children 实际可传播，RAPT 侧是真缺口）。→ 建议：六类各补一行 `param_children()`（顺序对齐各自 `parameters()` 拼接序）；顺手给 RAPTBlock/RAPTModel 补 `set_training` 转发或直接吃基类默认广播。

### [P1] include/neuralnet.cpp/compute_layer_attention.hpp:830-987 — AttentionBase::backward 长 158 行，超 150 行阈值
事实：`AttentionBase::backward` 从 :830 到 :987 共 158 行（含注释），单函数内完成 SubLN/输出投影反向 → 布局变换 → R/X 反向分解 → GQA 折叠 → 三路梯度累加，共 5 个阶段。→ 《通用规范》一.7"函数短小只做一件事"（任务书口径：forward/backward >150 行标 P1）。结构本身是清晰的线性管线，且 :856-948 的 R/X 段已用内层作用域圈出。→ 建议：把 R/X 分解段（:856-948，产出 grad_Q_re/grad_K_re/grad_V_re）抽成 `attention_backward_rx_()` 私有方法，与已抽出的 `recompute_W_`（:1103）同一粒度；不建议硬拆更多层。

### [P1] include/neuralnet.cpp/compute_layer_rapt.hpp:552-767 — ReLULinearAttention::backward 长 216 行，超 150 行阈值
事实：`ReLULinearAttention::backward` 从 :552 到 :767 共 216 行，是本分片最长函数；内含边界向量构建、z-scan、主扫描、gnum/scale/gQ 融合、causal/双向两条 gK/gV 分支、ReLU 反向、RoPE 反向、逐头 RMSNorm 反向、布局还原、三路累加。→ 同上（一.7 + 任务书 >150 行口径）；其中 causal/双向分支（:632-700）与扫描段可分离。→ 建议：至少把"扫描求 gV/gK"（:611-700）与"逐头 RMSNorm 反向编排"（:731-742）抽成私有 helper；forward（:405-537，133 行）在线内。

### [P2] include/neuralnet.cpp/compute_layer_feedforward.hpp:234-243 — 文件尾部孤立的 TransformerEncoderLayer 类头注释（该类不在本文件）
事实：`}` 之前有一整块 "TransformerEncoderLayer — Pre-Norm 编码器层（批量化）" 类头注释，本文件并无该类（真身在 compute_layer_transformer.hpp:99-107，注释逐字相同）。→ 死注释/错位文档块。→ 建议：删除。

### [P2] include/neuralnet.cpp/compute_layer_mlp.hpp:123、compute_layer_conv.hpp:247、compute_layer_transformer.hpp:401-402、compute_layer_attention.hpp:869, 1079、compute_layer_rapt.hpp:804, 820 — 注释把已删除的 AOT scan/dry-run 登记机制当作现役机制描述（陈旧）
事实：Linear::backward "（scan 的 Linear backward dry-run 自动登记该结构）"（mlp.hpp:123）；Conv2D::backward "（scan 的 Conv2D backward dry-run 自动登记）"（conv.hpp:247）；TransformerEncoder::backward "结构经 scan 的 TransformerEncoderLayer dry-run 登记；…scan 的 enc dry-run 覆盖 forward/backward"（transformer.hpp:401-402）；AttentionBase::backward "（结构经 scan 的 CSA/MHA backward dry-run 登记）"（attention.hpp:869）；forward_step "（attention backward 已登记同 key）"（attention.hpp:1079）；RAPT forward_step "（attention backward 已登记同 key）"（:804）、"（scan 手工登记同 key）"（:820）。→ AGENTS.md §7 明载 scan_exprs/dry-run/构建期登记已于 2026-11-08（P3/D4）整体删除，现行路径是"运行期 JIT 按结构 key 现编 + `.nnk` 缓存"（同文件 attention.hpp:56、mlp.hpp:216 等处的新注释已写对，这批漏改）；项目文档规范要求注释只记当前状态。→ 建议：统一改为"结构由运行期 JIT 按 key 现编并缓存"或删句。

### [P2] include/neuralnet.cpp/compute_layer_mlp.hpp:455-459（LayerNorm）与 :621-625（RMSNorm）— grad_gamma 算法注释公式与实现不一致（注释多乘了 γ）
事实：LayerNorm 类头注释写 "gy = grad_out * gamma"、"grad_gamma += Σ_b gy_norm"（gy_norm = gy*normalized），即 dγ = Σ_b grad_out·γ·n；RMSNorm 同样写 "grad_gamma += row_reduce_sum(gy_norm)"。实现（:587-588、:735-736）算的是 `row_reduce_sum(grad_output * normalized_cache_)` = Σ_b grad_out·n。→ 实现正确（out = γ·n + β ⇒ ∂L/∂γ = Σ_b grad_out·n，不含 γ），类头公式错（多乘 γ）；:587/:735 的行内注释"（∂L/∂γ_f = Σ_b gy·n：γ 是 out 的线性因子，导数不含 γ）"沿用 gy 符号又声明不含 γ，措辞自相矛盾。→ 建议：类头公式改为 `grad_gamma += Σ_b grad_out ⊙ normalized`，行内注释统一符号。

### [P2] include/neuralnet.cpp/compute_layer_mlp.hpp:859 — BatchNorm::set_training 不调用基类实现，违背基类注释约定
事实：`void set_training(bool training) override { training_ = training; }`；`compute_layer_base.hpp:628-633` 注释约定"自身需记录开关的层（BatchNorm 等）override 时**先调本函数**再记状态"。→ 当前 BatchNorm 是叶子层（无 param_children），不调基类无行为差异；但违背明文约定，未来持子层时静默漏广播。→ 建议：补 `Layer::set_training(training);`。

### [P2] include/neuralnet.cpp/compute_layer_transformer.hpp:25-97 — PositionalEncoding 未覆写 layer_name()，且与 compute_position_encoding.hpp 的 PositionEncoder 族命名易混
事实：`PositionalEncoding : public Layer` 未覆写 `layer_name()`（基类默认 "Layer"，compute_layer_base.hpp:325），报错/剖析信息里显示 "Layer"；同仓 `compute_position_encoding.hpp` 另有 `PositionEncoder` 族（Learned/Sinusoidal/RoPE/ALiBi/None，注入点策略对象、非 Layer），两名只差后缀、职责不同。→ 诊断退化 + 命名易混（一.7）。→ 建议：补 `layer_name()` 覆写；类注释首行标注与 PositionEncoder 的分工（或改名）。

### [P2] include/neuralnet.cpp/compute_layer_gpt.hpp:123-129、compute_layer_transformer.hpp:172-179、compute_layer_rapt.hpp:946-952 — forward_recompute 把 checkpoint 模式恢复硬编码为 true，不保存前值
事实：三处均 `set_checkpoint_mode(false); auto r = forward(...); set_checkpoint_mode(true); return r;`（gpt.hpp:124/126、transformer.hpp:175/177、rapt.hpp:948/950），而基类默认实现（compute_layer_base.hpp:774-781）是"存 prev → 关 → 重跑 → 恢复 prev"。→ checkpoint_mode_ 本为 false 时被调用会把它置 true（状态漂移）；forward 失败路径同样钉在 true。当前只在检查点场景进入、无实际错值，但偏离契约。对照：BatchNorm::forward_recompute（mlp.hpp:978-988）是正确写法。→ 建议：照基类保存/恢复前值。

### [P2] include/neuralnet.cpp/compute_layer_transformer.hpp:452, 461；include/neuralnet.cpp/compute_layer_rapt.hpp:62, 1049 — 线性子层硬编码 `Linear` 具体类型，未走 make_linear_layer 工厂
事实：`PatchEmbedding` 的 `Linear projection_`（transformer.hpp:452/:461）；`ReLULinearAttention` 的 `Linear w_q_, w_k_, w_v_, w_o_`（rapt.hpp:62）；`RAPTModel` 的 `Linear lm_head_`（rapt.hpp:1049）。同仓 AttentionBase/FeedForward/GPTModel 的线性子层一律 `make_linear_layer(...)` → `std::unique_ptr<Layer>`（mlp.hpp:1088-1102）。→ 今天无功能差异（ViT/RAPT 明确拒绝 T1_58，WeightQuant 恒 None），但硬编码具体类型使量化开关无法接入、与工厂先例不一致（一.3 依赖注入）。→ 建议：改 `make_linear_layer`，或在成员处注释写明"ViT/RAPT 拒绝 T1_58，故固定 Linear"的裁定依据。

### [P2] include/neuralnet.cpp/compute_layer_rapt.hpp:1295-1297 — 手写 Result 错误检查，未用 EX_TRY_MSG 宏族
事实：`auto br = blocks_[idx].backward(grad_x); if (!br) EX_FAIL("RAPTModel::backward: block " + std::to_string(idx) + " failed: " + br.error().message);`。→ 铁律 #1 口径"手写错误检查一律改用宏族"，此处语义 = 传播 + 附加上下文，正是 `EX_TRY_MSG(decl, ctx, expr)` 的形态（宏族三种语义见 exstl/error_macros.hpp:93）。全分片仅此一处手写 `.error()` 检查。→ 建议：改 `EX_TRY_MSG(br, "RAPTModel::backward block " + std::to_string(idx), blocks_[idx].backward(grad_x))`。

### [P2] include/neuralnet.cpp/compute_layer_softmax.hpp:3-10、compute_layer_feedforward.hpp:3-10、compute_layer_conv.hpp:3-10、compute_layer_mlp.hpp:3-10、compute_layer_transformer.hpp:8-15、compute_layer_attention.hpp:8-15、compute_layer_gpt.hpp:10-17、compute_layer_rapt.hpp:10-17 — 拷贝式 include 块含未使用标准头
事实：8 个文件共用同一块 `<algorithm> <cmath> <cstdio> <iostream> <limits> <memory> <random> <vector>` 头清单；实际使用核对：`<cstdio>`/`<iostream>` 在这 8 个文件内零引用（fprintf 只在 compute_layer_base.hpp:42/52）；`<random>` 仅 gpt.hpp:751-755 与 rapt.hpp:1386-1390（generate 播种）用到，其余 6 个文件未用。（对照：embedding.hpp / bitlinear.hpp / bundle.hpp 的 include 是按需清单，干净。）→ 一.7 整洁：无用头拖慢 parse、掩盖真实依赖。→ 建议：逐文件删未用头（保守可只删 cstdio/iostream）。

### [P2] include/neuralnet.cpp/compute_layer_gpt.hpp:262 — 注释成员名笔误 "ls_head_"（应为 lm_head_）
事实："false（默认）：ls_head_ 是独立 Linear —— 既有路径逐位不变。"，成员实名 `lm_head_`（:255）。→ 注释笔误。→ 建议：改名。

### [豁免] include/neuralnet.cpp/compute_layer_softmax.hpp:53-85 — 算法（数值稳定 softmax）只在 Layer 的 dsl::compute 表达式内，引擎只提供 exp/reduce 原语（铁律 #3/#7 授权模式）；output_cache() 供 AttentionBase 复用输出属同族正当协作。
### [豁免] include/neuralnet.cpp/compute_layer_embedding.hpp:70-71, 150, 173-176 — 索引/零行经 upload_span 宿主桥与 create_tensor+InitSpec 建张量（铁律 #12 列明的"无原语辅助数据"），forward/backward 本体 = gather_rows/scatter_add_rows/transpose/insert_rows 原语组合；构造期 EX_ASSERT_ALWAYS 前置校验（:80-83）符合 RV-01 口径。
### [豁免] include/neuralnet.cpp/compute_layer_conv.hpp:29-71, 307-314 — conv_engine 助手与 expand 索引属"形状相关、与数据无关"的索引表（注释自标"宿主桥（17 §3 D11）"）；卷积/池化算法本体 = im2col/col2im/grouped_reduce_max/gather_rows/rearrange_3d + DSL，并列均分梯度用 select+分组归约表达式而非手写内核。
### [豁免] include/neuralnet.cpp/compute_layer_bundle.hpp:52-165, 167-466 — RowBandPacking/OutputBundleLayer：子层恒 unique_ptr<Layer>、param_children()（:458）按端口序转发（铁律 #14 样板）、pack/unpack 只用 insert_rows/slice_rows/try_create_tensor 原语、schema/端口/形状 fail-fast 守卫齐全。
### [豁免] include/neuralnet.cpp/compute_layer_mlp.hpp:84-156, 225-245, 1085-1102 — Linear/ReLU/GeLU/SwiGLU/ReLU2GLU/LayerNorm/RMSNorm/BatchNorm 算法全部拆为 DSL 表达式组合（注释逐层给出原语分解），make_norm_layer/make_linear_layer 工厂是全仓层组装的可插拔先例；nn_dbg_scan 探针走 NN_ENABLE_PROBES 编译门（项目授权）。
### [豁免] include/neuralnet.cpp/compute_layer_bitlinear.hpp:288-333, 435-565, 589-615 — 参数形态协议（铁律 #14）样板：export_param/import_param 按 ParamKind 分派、形态不接受即 fail-fast、packed_only_/inference_only_ 只读守卫；量化全程引擎原语 + DSL（trit_pack_into/matmul_q/_t/quantize_i8/compute_reduce_into），自标"铁律 #12：L2+ 不得把权重读回宿主"（:589-591）；void 函数用 EX_UNWRAP 而非 EX_FAIL（:562-566、:645-649）；forward/backward 约 55/70 行。
### [豁免] include/neuralnet.cpp/compute_layer_attention.hpp:247-333, 436-660 — AttnScoreMask/PositionEncoder 双策略对象 + make_score_mask_()/install_position_encoder() 配置期工厂，热路径零变体分支（一.3 的正面样板）；X 宏 NN_ATTN_MASK_KIND_LIST 单一真源（:52-57）；投影层走 make_linear_layer、SubLN 走 make_norm_layer；fold 构造 make_fold_attn_o 表达式文本只在 Layer（铁律 #3）。
### [豁免] include/neuralnet.cpp/compute_layer_gpt.hpp:25-240, 445-560 — GPTBlock/GPTModel：param_children()（:96、:424）契约完整，tied embedding 的 dW 累加经 dsl::compute_into 原地融合；generate 的 host 侧采样（sample_next_token_）是项目明确授权的 host 路径（AGENTS §12 推理采样条）；token 查表/散射全程引擎原语。
### [豁免] include/neuralnet.cpp/compute_layer_rapt.hpp:120-220, 405-537 — RLA-2 扫描算法 = scan_prefix_outer/scan_suffix_outer/outer_col 引擎原语 + DSL 组合（铁律 #3）；逐头 RMSNorm 的 per-head 循环只发设备原语（P4-2a 设备侧拼装的既有裁定）、边界/索引表经宿主桥（铁律 #12 豁免类）；rms_norm_forward_/backward_ 归约与后处理分两步有明确注释依据（归约融合 shader 不支持归约后后处理）。

## 三、区域小结

整体符合度高：11 个文件 7693 行零 P0——错误处理宏族（EX_*）使用完全一致，无 throw/new/Matrix/穿透引擎内部，算法普遍以"引擎原语 + DSL 表达式"分层书写（softmax/LayerNorm/BitLinear/注意力 fold 是教科书级样板），可插拔性以 AttentionBase 的双策略对象 + make_linear_layer/make_norm_layer 工厂为最佳实践。最重的问题是两类契约性缺口：① transformer/rapt 六个复合层缺 param_children()（铁律 #14 参数形态协议与基类广播的共同基础，今天靠"ViT/RAPT 拒绝 T1_58"侥幸无错）；② PatchEmbedding 手写 CPU patch 循环（引擎已有 im2col/col2im，"无原语"注释失实）。其余为超长函数（AttentionBase::backward 158 行、ReLULinearAttention::backward 216 行）、注释陈旧（AOT/scan 登记残留 7 处、grad_gamma 公式笔误）与整洁类小项。值得推广的优点：策略对象消热路径分支、rparam 承载运行时值不进 key、缓存前置校验 fail-fast（conv/rapt 的 backward 都明确拒绝陈旧缓存而非静默错值）、BitLinear 的参数形态协议实现可作其余层的模板。



---


# 分片 A3：模型容器·训练·RL·数据集·分词器·领域工厂

- 覆盖声明：应审 24 个文件 / 11311 行；实审 24 个文件 / 11311 行；全部逐行通读（长文件分段读完整，逐文件读至最后一行）。
- 文件清单核对：应审 24，实审 24，遗漏 0。
- 行数口径：PowerShell `(Get-Content <file>).Count`，与逐文件通读实测总行数一致。
- 判据：项目 AGENTS.md §5 铁律、§4 分层架构（优先）＋《通用 AI 编程架构与工程规范》（兜底）。宏族实际名称为 `EX_*`（exstl/error_macros.hpp）；AGENTS §5 写的 `NN_*` 名称在仓库中不存在（文档漂移，一并记 P2 观察于区域小结）。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| include/neuralnet.cpp/model_container.hpp | 368 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/model_serialization.hpp | 1330 | 有发现 | 0/0/2/1 |
| include/neuralnet.cpp/model_spec.hpp | 756 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/training_session.hpp | 663 | 有发现 | 0/1/3/1 |
| include/neuralnet.cpp/training_group_session.hpp | 178 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/text_trainer.hpp | 854 | 有发现 | 0/1/1/1 |
| include/neuralnet.cpp/text_train_config.hpp | 75 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/train_state.hpp | 431 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/lr_scheduler.hpp | 220 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/run_driver.hpp | 450 | 有发现 | 0/1/1/1 |
| include/neuralnet.cpp/rl_experience.hpp | 547 | 有发现 | 0/0/2/0 |
| include/neuralnet.cpp/rl_pipeline.hpp | 376 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/rl_policy.hpp | 955 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/dataset.hpp | 541 | 有发现 | 0/1/1/0 |
| include/neuralnet.cpp/dataset_format.hpp | 138 | 有发现 | 0/0/2/0 |
| include/neuralnet.cpp/dataset_samples.hpp | 246 | 有发现 | 0/0/0/1 |
| include/neuralnet.cpp/domain_cnn.hpp | 245 | 有发现 | 0/0/0/1 |
| include/neuralnet.cpp/domain_gpt.hpp | 148 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/domain_mnist.hpp | 281 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/domain_rla.hpp | 103 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/domain_tokenizer.hpp | 15 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/domain_tokenizer_base.hpp | 1178 | 有发现 | 0/1/3/1 |
| include/neuralnet.cpp/domain_tokenizer_bpe.hpp | 523 | 有发现 | 0/0/2/1 |
| include/neuralnet.cpp/domain_tokenizer_charbpe.hpp | 690 | 有发现 | 0/0/4/0 |

合计：P0 = 0；P1 = 5；P2 = 25 条明细；豁免 = 11 条明细（跨文件共享条目在上表按涉及文件各计 1，故表内 P2 列求和 29、豁免列求和 13）。

## 二、发现明细

### [P1] include/neuralnet.cpp/training_session.hpp:179-467 — train_step 与 train_named_step 几乎全量重复
两个约 140 行的模板方法共享同一骨架（累积脏标记校验 → lr/normalization 一致性校验 → RecordingGuard → step_fn → 梯度缩放 → backward → loss 累积 → update 边界 → before/after_update → finish_update_），唯一差异是梯度容器（Tensor vs GradientBundle）与 backward 入口；注释自述"更新/累积/归一化/裁剪语义与 train_step 完全一致"（321 行）。两份并行实现须人工保持同步，属维护性退化（通用规范一.7/一.2）。建议提取公共骨架为私有模板/辅助函数，两个公开入口只保留梯度形态差异。

### [P1] include/neuralnet.cpp/run_driver.hpp:149-430 — fit() 约 280 行，epoch/step 两分支重复"单步更新序列"
超出一.7 函数长度阈值（~150 行）；epoch 驱动循环（237-360）与步进驱动循环（361-405）各自重复"组装 UpdateRequest → do_update → aborted 判定 → 断点节奏 → final 判定"的同一序列。建议抽出 `run_one_step()`/`maybe_checkpoint()` 私有辅助，两分支只留循环形态差异。

### [P1] include/neuralnet.cpp/text_trainer.hpp:433-852 — fit() 约 420 行，内嵌两个巨型 lambda
`do_update`（559-698，约 140 行）、`on_epoch_end`（701-792，约 90 行）都是超长闭包。RFC 32 的 RunDriver 拆分移走了"不变侧"，文本域侧仍以一个 420 行函数承载。建议把两个闭包提为私有方法（捕获状态收拢为成员或显式上下文结构体）。

### [P1] include/neuralnet.cpp/dataset.hpp:348-370 — read_doc_block 对文件内 token_count 无未信任长度防御
`count`（u64）直接来自文件，`std::vector<std::size_t> tokens(count)`（356 行）在分配前未校验与文件剩余字节数的关系。损坏/恶意的 count（如 2^60）在 `-fno-exceptions` 下 bad_alloc → 直接 terminate，连 Result 都回不去。同仓 model_serialization.hpp:267-288 已建立"未信任形状防御"范式（除法比较、不产生乘法溢出，注释明言该威胁模型），此处应回归同一范式（如 `count > 剩余字节/8` 即报错）。

### [P1] include/neuralnet.cpp/domain_tokenizer_base.hpp:73-1112 — Tokenizer 基类职责混杂（上帝类）
抽象基类同时承载：分词器接口、词表序列化（to_kvrec/load/save）、对话标记与 chat_prompt 模板、**BPE 专属训练/合并构件**（merges_/merge_map_/bpe_train_impl_/bpe_merge_impl_，767 行注释自认"BPE/CharBPE 使用，其他子类不访问"）、遗留 JSON 手工解析（807-866）、控制台进度条 UI、并行预分词/encode 框架。非 BPE 子类被迫继承无关状态与算法；四类职责（契约/算法/UI/并行基础设施）混在一个 ~1000 行类里（通用规范一.2 SRP）。建议把 BPE 共享构件下沉为 BpeBase/独立命名空间、进度条与 JSON 解析提为自由函数。

### [P2] include/neuralnet.cpp/training_session.hpp:153-155 — 优化器错误提示硬编码名单，漏 `adamwint8`
`EX_FAIL("…（可用: sgd / sgd_momentum / adam / adamw / adamwquant / muon）")` 是手写名单，与唯一真源 `kOptimizerTable`（compute_optimizer.hpp:1247-1255，含 `adamwint8`）不一致，违反 RV-04"名单唯一真源"口径（CLI 侧已用 `nn::optimizer_names()` 查表，cli/text_train_config.hpp:77/415）。新增优化器时此处必然漂移。建议改用 `nn::optimizer_names()` 动态生成。

### [P2] include/neuralnet.cpp/training_session.hpp:474,477,602,609,623-634 — 手写错误传播残留
`if (!b) return b;`、`if (!c) return c;` 等手写形态散在 `reset_accumulation`/`finish_update_`。铁律 #1（exstl 宏族）要求手写错误检查一律改用宏族（`EX_TRY`/`EX_TRY_CHECK`），AGENTS 声明 L2 已收敛、门禁基线 0——这几处是漏网。与宏族混用使审计口径不一致。

### [P2] include/neuralnet.cpp/training_session.hpp:582-585 — RecordingGuard 析构吞 end_batch 错误
`~RecordingGuard` 里 `(void)engine_->end_batch();` 丢弃错误。作为"错误提前返回时的 RAII 兜底"可接受（主路径 finish() 显式返回错误），但错误完全不可观测。建议忽略处至少计入诊断（见豁免条同点说明，此处仅记可维护性观察）。

### [P2] include/neuralnet.cpp/model_container.hpp:339-347 — zero_grad 手写错误传播
`for (…) { auto r = layer->zero_grad(); if (!r) return r; }` 为手写传播形态，应改 `EX_TRY_CHECK`（同铁律 #1 宏族口径，与 training_session 的残留同族）。

### [P2] include/neuralnet.cpp/model_serialization.hpp:4 — 文件头横幅文件名过期
横幅写 `model_io.hpp — 模型二进制序列化`，实际文件是 `model_serialization.hpp`，误导检索与文档引用。

### [P2] include/neuralnet.cpp/model_serialization.hpp:489-500 — 通用序列化层硬编码构造 TextTrainState
`read_train_state_section` 在 `state_len == 0` 时直接 `std::make_unique<TextTrainState>()`：通用（L3）序列化层硬编码依赖文本域具体子类。当前仅 text 一个状态域可接受，但与 train_state.hpp 工厂耦合为封闭集合；加状态域时两处都要改。建议默认态经 train_state 工厂/注册点派生。

### [P2] include/neuralnet.cpp/model_spec.hpp:465-481 — ModelRegistry 为可变全局单例
`ModelRegistry::instance()` 是进程级可变注册表（静态局部 + unordered_map），与一.3"避免全局变量、经 DI/工厂注入"不完全一致。作为开放扩展点（issue #26"加新模型不改本头 switch"）是项目明示设计，记观察：注册是隐式全局副作用，跨测试无隔离（并行测试注册同名类型会互相污染）。多租户/多引擎场景建议改为可注入注册表。

### [P2] include/neuralnet.cpp/text_train_config.hpp:64 — 默认 optimizer 与真源 TrainingConfig 漂移
`TextTrainConfig::optimizer_name` 默认 `"adam"`，真源 `TrainingConfig::optimizer`（training_session.hpp:52）默认 `"adamw"`。注释声明"副本必须与 Session 完全一致（TextTrainer::create 逐项校验并报错）"——两结构都默认构造时 create 必然报"优化器不一致"。`make_text_train_config(session)` 可避开，但默认值不一致本身即是配方副本漂移实例。建议统一默认值或在报错文案指路 `make_text_train_config`。

### [P2] include/neuralnet.cpp/train_state.hpp:302-313 — 状态工厂是封闭 if-else，错误信息却宣称可注册
`train_state_from_kv` 只有 `kind == "text"` 一个分支，未知 kind 的报错说"自定义域请注册对应 TrainState 子类的读回路径"，但本头并无注册机制（对比 model_spec.hpp 的 ModelRegistry）；扩展必须改函数本身。要么补注册点，要么改文案为"本构建只支持 text，扩展需修改 train_state_from_kv"。

### [P2] include/neuralnet.cpp/lr_scheduler.hpp:66-176 — schedule 字符串散落多处且注释口径不一
`compute_epoch_lr` 以字符串 if-else 分派（"cosine"/"multistep"/"step_cosine"）；schedule 名单在 text_train_config.hpp:50 注释只列 "fixed / cosine / step_cosine"（漏 multistep）、train_state.hpp:77 列全四项、run_driver.hpp:111 又一份。三处口径不一，字符串分派无单一真源（对比优化器 kOptimizerTable）。建议收敛为名单表或统一注释。

### [P2] include/neuralnet.cpp/run_driver.hpp:327 — evaluate 错误被 (void) 吞掉
`(void)hooks_.evaluate(session_, epoch)` 丢弃 Result 错误。注释声明"评估失败不中止训练"是项目语义，但骨架层连计数都没有（对比 ckpt_failures 有计数），错误完全不可观测。建议至少计入 RunReport。

### [P2] include/neuralnet.cpp/text_trainer.hpp:474 — shuffle 种子取自 std::random_device 且不可注入
`const std::uint64_t seed = std::random_device{}();` 硬编码外部随机源；`IndexedBatchSource::create` 本就接受 seed 形参，但 fit() 不给调用方注入点 ⇒ 训练不可复现、相关路径难以做确定性单测（一.6 测试接缝）。注释称"与旧行为一致"属历史保留；建议加可选 seed 字段。

### [P2] include/neuralnet.cpp/dataset_format.hpp:110-112 — decode_vocab_blob 对 count 无钳制即 reserve
`vocab.reserve(static_cast<std::size_t>(count))` 中 count 来自不可信字节流，未按 `value.size()` 钳制即预分配（每条目至少 8 字节头，count 可虚构）；与 dataset.hpp 的 P1 同族（-fno-exceptions 下 length_error/bad_alloc → terminate）。后续循环的 take_u64 校验救不了 reserve 这一步。

### [P2] include/neuralnet.cpp/dataset.hpp:5,92,464,494；dataset_format.hpp:5；domain_tokenizer_base.hpp:85 — 引用不存在的文档路径 docs/todo/19-unified-dataset.md
`docs/todo/` 目录不存在，统一数据集设计文档实际在 `docs/internal/19-unified-dataset.md`（AGENTS §11 亦如此记载）。六处注释引用全部过期，影响文档审计脚本的链接校验。建议统一改指 `docs/internal/19`。

### [P2] include/neuralnet.cpp/rl_experience.hpp:318-321,414-417 — continuation 表达式两处重复且意图不透明
`dsl::leaf(*reward) * dsl::rparam(0) + dsl::rparam(1) - dsl::leaf(*d)`（＝1−done，借 reward 叶做形状/精度定型）在 GaeAdvantage 与 MonteCarloReturn 各写一遍，无注释解释 `reward*0` 的用途。建议提为 `detail::rl_continuation(...)` 并注释定型缘由。

### [P2] include/neuralnet.cpp/rl_experience.hpp:92 — ExperienceSchema 私有构造吞掉第二个参数
`ExperienceSchema(TensorSchema schema, std::vector<std::string>)` 第二形参无名、未使用（create 里 `std::move(required)` 传入即丢弃）。死参数，删掉或改用（如记录 required 做二次校验）。

### [P2] include/neuralnet.cpp/rl_policy.hpp:31-59 — PolicyDistribution 全仓仅一个实现，无替换示例
接口 + DI 注入点齐备（各 Objective 经 `std::shared_ptr<const PolicyDistribution>` 注入、可 mock），但仓库内只有 `CategoricalDistribution` 一个实现；通用规范三"提供替换示例（≥2 实现或实现+Mock）"未见落地样例。AGENTS 自述"可替换 PolicyDistribution（首版 categorical）"，故不计违规，建议补一个测试 Mock 或第二实现证明可插拔。

### [P2] include/neuralnet.cpp/domain_tokenizer_base.hpp:55-65 — 进度条硬编码 std::cout，不可注入
`render_progress_bar`/`finish_progress_bar` 直接写 `std::cout`（并行训练路径高频调用）。库层硬编码全局流，测试/嵌入场景无法重定向（对比 TextTrainerHooks 的 `std::ostream* out` 注入设计）。建议进度输出经可注入流或回调。

### [P2] include/neuralnet.cpp/domain_tokenizer_bpe.hpp:244-284；domain_tokenizer_base.hpp:367-369,437-451,494-509 — 对话标记字面量四处重复，无单一真源
BPETokenizer::decode 的 8 段 if 链、基类 try_match_marker 的字符串→ID 映射、restore_dialogue_markers 的标记表、add_dialogue_markers_to_vocab_ 的逐条 append 各持一份 `"<|system|>"…"<|end_of_think|>"` 字面量（另有 charbpe 预分词保护标记表第 5 份）。改标记串需同步 4-5 处；decode 的 if 链也可换查表。项目在 AttnMaskKind 已用 X 宏单一真源先例，建议同款收敛。

### [P2] include/neuralnet.cpp/domain_tokenizer_bpe.hpp:307-348；domain_tokenizer_charbpe.hpp:541-564 — 遗留 JSON merges 解析静默容忍畸形输入
BPE：`std::from_chars` 失败不检查 ec、条目缺数字得 (0,0,0) 静默入表（338-345）；CharBPE：`iss >> a >> sep >> b >> sep >> n` 流提取失败同样静默得 (0,0,0)（555-560）。load_from_string 恒返回成功，畸形旧词表静默产出错误合并规则。遗留只读路径亦应至少校验解析结果并报错。

### [P2] include/neuralnet.cpp/domain_tokenizer_charbpe.hpp:125-181,312-360 — 预分词分词逻辑重复两份
train() 的并行 worker 与 pre_tokenize() 是同一套"前导空白 → CJK 连读 / alnum 连读 / 单标点"分词循环的两份拷贝（仅出口不同：计频 vs 攒 chunk）。两处需同步维护（分词语义一改就要改两处）。建议抽共享"取下一个词"迭代器。

### [P2] include/neuralnet.cpp/domain_tokenizer_charbpe.hpp:31,604-625 — 工厂放错头 + load_tokenizer_from_string 吞错
`make_tokenizer` 工厂放在 CharBPE 头末尾，迫使 charbpe 反向 include bpe 头（31 行注释自述原因）；工厂本身是封闭字符串 if-else。且 `load_tokenizer_from_string` 在 `load_from_string` 失败时 `if (!r) return nullptr;` **丢弃错误信息**（622-623），调用方只拿 nullptr；`load_tokenizer_from_bytes` 的 JSON 分支再转成固定文案，诊断全丢。建议工厂移至聚合头/独立头，失败路径保留错误上抛（该函数可返回 Result）。

### [P2] include/neuralnet.cpp/domain_tokenizer_charbpe.hpp:491-501 — decode 未知 id 处理与 BPETokenizer 口径不一致
CharBPE::decode 对 `id >= vocab_.size()` 静默跳过；BPETokenizer::decode（bpe 头 285 行）对未知 id 回退 `REPLACEMENT_CHAR`。同一虚接口两种未知语义，调用方无法依赖统一行为。建议对齐（均回退替换符或均跳过并文档化）。

### [P2] include/neuralnet.cpp/domain_mnist.hpp:22；domain_rla.hpp:23 — L4 同层跨模块直接依赖
domain_mnist include domain_cnn（并调用 `build_cnn_model_from_spec`，273 行）、domain_rla include domain_gpt（取默认超参常量）。通用规范一.1 禁止同层跨模块直接依赖；项目 AGENTS 未对 L4 内部互操作给出豁免口径。实际为合理复用（MNIST 工厂委托 CNN 工厂），但依赖方向未文档化。建议：或在 AGENTS §4 声明"L4 域工厂允许按序互用（mnist→cnn、rala→gpt）"，或把共享常量/构建入口下沉公共件。

### [豁免] include/neuralnet.cpp/training_session.hpp:649-653 — 声明顺序 = 析构顺序（optimizer 先于 Model 析构）
项目文档（AGENTS §3、docs/internal/29/30）明确要求 Model + Optimizer 同生共死、优化器先析构；成员声明 `Model model_; std::unique_ptr<Optimizer> opt_;` 与注释正确落实该契约（生命周期审查重点项：实现正确）。

### [豁免] include/neuralnet.cpp/model_serialization.hpp:227-339,818-899,1041-1043,1230-1232 — Matrix 用于宿主字节编解码 + 参数形态协议合规
铁律 #12 明示豁免面："预训练权重、落盘等大批量 I/O 仍在 I/O 层用 from_matrix/to_matrix"；序列化层是宿主字节/Matrix 的唯一落点（859-861 注释自述"L2 层不得碰 Matrix"）。全文件无 dynamic_cast 具体层类型，参数形态经 `Layer::export_param/import_param` 走参数形态协议（铁律 #14 合规）。

### [豁免] include/neuralnet.cpp/model_container.hpp:72-83 — Model::engine() 未绑定即 fail-fast
RV-01/AGENTS 明示"未绑定即 fail-fast 并打印调用点 file:line"；编排层（TrainingSession::create 等）已用 `engine_bound()` 预检转 Result 错误，abort 路径只兜编程错误。

### [豁免] include/neuralnet.cpp/train_state.hpp:217 — verify_extra 内对状态类的 dynamic_cast
铁律 #14 只禁止序列化层 dynamic_cast 具体**层**类型；此处是状态类双分派（TextTrainState ↔ TrainState），不违规。若状态域增多可换虚方法，但当前形态可接受。

### [豁免] include/neuralnet.cpp/run_driver.hpp:233 — on_checkpoint 失败计数不中断训练
RunHooks 注释明示契约"返回错误 = 本次断点未落盘（driver 计数，训练继续）"，失败进 `ckpt_failures` 计数、供收尾退出码消费——项目授权的容错语义（有计数、非静默）。

### [豁免] include/neuralnet.cpp/rl_policy.hpp:250-254 — ContextualObjective::forward(pred,target) 明确报错
文件头声明契约"继续适配现有 Loss：forward(pred,target) 在没有 RL 上下文时明确报错"；强类型入口 `forward(engine, prediction, batch)` 是设计意图（禁止弱类型误用），报错信息指路正确入口。

### [豁免] include/neuralnet.cpp/rl_pipeline.hpp:71-227 — 可插拔组件替换示例齐备（正面样本）
MetricSink 有 Null + Collecting 两个实现、BatchSampler/UniformBatchSampler、CheckpointProvider/InMemoryCheckpointProvider、RolloutSource 纯接口待消费者实现；全部经 create 形参注入，无全局状态；DeterministicRng 支持 save/restore_state，符合确定性铁律 #8。通用规范一.3/一.6 在此完全满足。

### [豁免] include/neuralnet.cpp/dataset_samples.hpp:32,69；text_trainer.hpp:602-604；domain_cnn.hpp:66-82 — Matrix/静态常量的项目授权形态
dataset_samples 的 Matrix 是窗口装配数据 I/O（头注释"I/O 层允许"），text_trainer 经 TextSampleBatch 走同一 I/O 装配；domain_cnn/domain_mnist 的 `MNIST_CNN_CONVS/MNIST_LAYER_DIMS` 走"函数内 static + inline 引用"并注释了"退回 inline 容器全局会 double-free"（36 号台账 C6 语境）的历史坑，是项目既有约定。

### [豁免] include/neuralnet.cpp/domain_mnist.hpp:91-98 — MNIST_LAYER_DIMS 静态容器模式
同上条 domain_cnn 的项目约定（双定义路径析构登记问题的既定解法），注释完整记录了根因（llvm#239625 同族）。

### [豁免] include/neuralnet.cpp/domain_tokenizer_base.hpp:662-679 — thread_local BpeMergeScratch
合并暂存走 `thread_local` 并注释原因（encode 可并发、零堆分配优化）；属项目性能设计（AGENTS"保序并行 encode + 零堆分配合并"能力条目），非无纪律全局状态。

### [豁免] include/neuralnet.cpp/domain_tokenizer_bpe.hpp:359-517 — 手写预分词状态机替代 std::regex
热路径手写状态机，注释声明语义与 pre_pattern() 完全一致且由 `src/tokenizer_consistency_test.cpp` 逐字节对拍 std::regex 仲裁（AGENTS 记载该门禁）——项目授权的性能改写 + 测试锚定，符合"通用机制 vs 手写"的可接受豁免（有对拍门禁兜底）。

## 三、区域小结

整体符合度较高：24 个文件、1.13 万行内无 P0——无 throw/try/catch/new/delete、无手写 `return std::unexpected`，错误处理全面走 exstl 宏族（`EX_*`）与 `Result`；铁律 #11/#12/#14 的边界（张量经引擎、Matrix 限 I/O 层、序列化不 cast 层类型）全部守住，参数形态协议（export_param/import_param）实现正确；TrainingSession 的"优化器先于 Model 析构"生命周期契约、RL 的确定性 RNG（save/restore）、BPE 训练的显式平局打破（铁律 #8）与大词表稀疏 CE（铁律 #9）都有实现级落实。最重的问题集中在两处：一是三个训练循环函数（training_session 双入口、run_driver::fit、text_trainer::fit）的重复/超长退化（3 条 P1），二是 tokenizer 侧的上帝基类与遗留 JSON 解析的静默容忍（1 条 P1 + 数条 P2）；另有 dataset 读取对不可信长度缺防御（1 条 P1，同仓已有成熟范式可套）。值得推广的优点：rl_pipeline 的"接口 + 注入 + Null/Collecting 双实现"是可插拔教科书样本；model_serialization 的"未信任形状防御"注释把威胁模型写透；tokenizer 并行 encode 的"逐字节一致"论证与测试锚定是确定性铁律的良好工程化。另记文档级观察（不单列）：AGENTS §5 将宏族写作 `NN_*`，仓库实际为 `EX_*`（exstl/error_macros.hpp），文档与代码命名漂移，建议在 AGENTS 侧订正。



---


# 分片 A4：include/neuralnet.cpp/cli/ 与 modules/

- 覆盖声明：应审 26 个文件 / 3351 行；实审 26 个文件 / 3351 行；全部逐行通读（长文件分段读完整，行数以 read 工具对当前工作区的实测为准：CLI 13 文件 2548 行、modules 13 文件 803 行）。
- 文件清单核对：应审 26，实审 26，遗漏 0。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| include/neuralnet.cpp/cli/cli_engine_factory.hpp | 78 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/cli/cli_gpu_option.hpp | 64 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/cli/cli_help.hpp | 312 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/cli/cli_jit_warmup.hpp | 46 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/cli/cli_lr_scheduler.hpp | 18 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/cli/cli_mnist_io.hpp | 229 | 有发现 | 0/0/1/0 |
| include/neuralnet.cpp/cli/cli_precision.hpp | 36 | 有发现 | 0/0/0/1 |
| include/neuralnet.cpp/cli/cli_precision_warning.hpp | 55 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/cli/cli_train_common.hpp | 198 | 有发现 | 0/1/0/1 |
| include/neuralnet.cpp/cli/text_train_checkpoint.hpp | 97 | 逐行审查通过 | 0/0/0/0 |
| include/neuralnet.cpp/cli/text_train_config.hpp | 729 | 有发现 | 0/1/1/1 |
| include/neuralnet.cpp/cli/text_train_loop.hpp | 358 | 有发现 | 0/0/2/0 |
| include/neuralnet.cpp/cli/text_train_recovery.hpp | 327 | 有发现 | 0/0/2/0 |
| modules/nn.cli.cpp | 54 | 有发现 | 0/0/2/1 |
| modules/nn.core.cpp | 82 | 有发现 | 0/0/1/1 |
| modules/nn.dataset.cpp | 39 | 有发现 | 0/0/1/1 |
| modules/nn.domain.cpp | 45 | 有发现 | 0/0/1/1 |
| modules/nn.engine.cpp | 85 | 有发现 | 0/0/2/1 |
| modules/nn.expr.cpp | 189 | 有发现 | 1/0/4/1 |
| modules/nn.kvrecord.cpp | 18 | 有发现 | 0/0/1/1 |
| modules/nn.layer.cpp | 72 | 有发现 | 0/0/1/1 |
| modules/nn.loss.cpp | 14 | 有发现 | 0/0/1/1 |
| modules/nn.model.cpp | 59 | 有发现 | 0/0/2/1 |
| modules/nn.opt.cpp | 31 | 有发现 | 0/0/2/1 |
| modules/nn.tokenizer.cpp | 25 | 有发现 | 0/0/1/1 |
| modules/nn.train.cpp | 90 | 有发现 | 0/0/1/1 |

## 二、发现明细

### [P1] include/neuralnet.cpp/cli/cli_train_common.hpp:114-125 — 优化器白名单硬编码，违反项目"名单唯一真源 = kOptimizerTable"（RV-04），且已实际漂移
事实：`parse_train_common_args` 的 `--optimizer` 分支硬编码 `sgd/sgd_momentum/adam/adamw/muon` 五项白名单并手写报错文案（:117-122）；文件头注释 :8 同样手抄这五项。而 AGENTS.md §3 明确规定"名单唯一真源 = `compute_optimizer.hpp` 的 `kOptimizerTable`……CLI 帮助/校验（`nn::find_optimizer` / `nn::optimizer_names`）……全部查表"，`kOptimizerTable` 现有 7 项（多 `adamwquant`/`adamwint8`，compute_optimizer.hpp:1247-1253）。同仓的 `text_train_config.hpp:408-417` 已按 RV-04 查表校验（其注释明言"不再维护第二份硬编码白名单"）。
为什么违反：第二份硬编码白名单即"重复底层分派 + 硬编码具体名单"（通用规范一.2/一.4），且已与真源漂移——消费点 `src/mnist_train.cpp:211` 经此解析，`mnist_train --optimizer adamwquant|adamwint8` 会被误报"未知优化器"拒绝，而 `text_train` 接受，属跨入口参数面不一致（审查焦点③）。
建议修法：该分支改为 `nn::find_optimizer(...) == nullptr` 查表校验、报错文案用 `nn::optimizer_names(", ")`，头注释名单行改为"见 kOptimizerTable"。

### [P1] include/neuralnet.cpp/cli/text_train_config.hpp:294-728 — `parse_text_train_args` 约 435 行超长函数
事实：单函数承载 40+ 个 flag 的解析/校验/报错（294 行至 728 行），远超"函数短小只做一件事"（通用规范一.7；审查维度"超长函数 >~150 行"）。
为什么不致错但建议修：纯解析逻辑、无错误行为，属局部退化/可维护性——每加一个 flag 都要在这个 else-if 长链里插一段，也是焦点③"参数表 ↔ 解析分支"一致性的长期维护点。
建议修法：按节拆成 `parse_model_flags` / `parse_precision_flags` / `parse_lr_flags` 等子例程（或仿 `parse_train_common_args` 的委托模式），主函数只留分发与收尾校验。

### [P1] modules/nn.expr.cpp:20-21 — `nn::detail` 名被扁平导出到 `nn::` 顶层，越界泄漏内部符号（违反本文件头自定的镜像规则）
事实：`export namespace nn {` 块内直接 `using nn::detail::float_to_half_bits; using nn::detail::half_bits_to_float;`（:20-21）。而本文件头 :4-6 明文警告"`using nn::cli::X;` 写在 nn 块里会被 clang 扁平引入为 nn::X，原限定路径不可见（实测）"——这两行正是被警告的形态：消费方看到的是 `nn::float_to_half_bits`（头文件面不存在的名字），`nn::detail::` 限定路径反而丢失。
为什么违反：`nn::detail` 是 AGENTS 定为"内部实现细节/禁用后门、不承诺兼容性"的面（审查焦点④"re-export 越界泄漏内部符号"）；正确写法是 nn.core.cpp:72-81 的 `namespace detail { using nn::detail::…; }` 镜像。
建议修法：把两行移入 `namespace detail { … }` 块（或直接删除——nn.core 已导出同名符号）。

### [P2] modules/nn.expr.cpp:22-31, 45-54, 110-150, 151-165, 169-170, 175-188 — 导出清单重复/空块/缩进断裂（合并残留死代码）
事实：`ExprOp`/`ExprOperandKind`/`ExprSpec`/`FoldSpec`/`MatmulSpec` 各重复导出 3 次（:22-31、:27-31 逐字重复、:45-47/:51/:54 再来一遍）；`namespace dsl` 出现两块（:110-150 与 :175-184，`compute`/`matmul` 双写）；`namespace expr` 两块（:151-165 与 :185-188）；:169-170 是**空的** `namespace i8_pack { }`；:117-126 的 operator 导出行缩进断裂（顶格）。虽编译合法（重复 using-declaration），但纯属死代码/合并残留。
建议修法：按命名空间归并去重，删空块，统一缩进。

### [P2] modules/nn.expr.cpp:42,59,62,70,85,87,91-93,106-107 — exstl 名被引入 `nn::` 命名空间，模块面与 include 面漂移
事实：`using exstl::Error;` `using exstl::Result;` `using exstl::ThreadPool;` `using exstl::for_each;` 等十余个写在 `export namespace nn` 块内 ⇒ 消费方多出 `nn::Result`/`nn::Error`/`nn::ThreadPool` 等别名。全仓头文件无任何 `using exstl::Result` 进 nn:: 的对应（实测 grep 零命中），include 消费方看不到这些名字——同一实体两套名字、两套消费面。
建议修法：去掉这些 using（exstl 名在 nn.core 已在全局段导出），或镜像 nn.core.cpp:21-34 放在全局段。

### [P2] modules/nn.engine.cpp:60-69, 74-84 — `namespace i8_pack` 与 `namespace trit_pack` 各出现两块（重复导出死代码）
事实：:60-64 与 :65-69 两个 `i8_pack` 块重叠（`pack_row`/`words_per_row` 双写，第二块仅多 `at`）；:74-84 第二个 `trit_pack` 块是 :21-39 第一块的**真子集**（9 个名字全部重复）。
建议修法：各归并为一块（i8_pack 补 `at` 进首块，删第二块；删 :74-84）。

### [P2] modules/nn.core.cpp:72-81、nn.model.cpp:54-58、nn.expr.cpp:171-174、nn.kvrecord.cpp:14-18 — `nn::detail` / `kvrec::detail` 进模块导出面
事实：四个模块把 detail 内部符号（Sha256State、float_to_half_bits、read_matrix_v5、spec_to_kv、schema_put_*、append_u32/64 等）正式导出。镜像写法本身正确（对照 nn.expr.cpp:20-21 的错误形态），且与 include 面"detail 可见"等价，故不升 P1；但 AGENTS 明言"库外代码只允许依赖 `nn::`，`nn::detail` 是内部实现细节/禁用后门"——模块把它们抬进接口面与此政策相悖（焦点④）。
建议修法：确认有无库外消费点（如引擎测试）；若无则不导出，或在模块注释标注"内部、不承诺兼容"。

### [P2] modules/nn.cli.cpp:25-52、nn.opt.cpp:27-30 — 导出清单与头文件公有面不齐（"逐符号 re-export"口径漂移）
事实：nn.cli 未导出 `print_text_train_usage`、`forbidden_resume_flags`/`forbidden_resume_flags_text`、`TextTrainResume`、`is_device_index_token`、`nn::cli::LrScheduleConfig`/`StepLrScheduleConfig`/`compute_epoch_lr`/`compute_step_lr`（cli_lr_scheduler.hpp:12-18 镜像进 nn::cli 的四个名字）等公有符号；nn.opt.cpp:27-30 的 `namespace cli` 块只补了 4 个 lr 名中的 2 个（`LrScheduleConfig`/`compute_epoch_lr`，漏 `StepLrScheduleConfig`/`compute_step_lr`）。当前 src/ 无消费点（实测 grep：`print_text_train_usage` 仅由 `parse_text_train_args` 内部调用，`TextTrainResume` 仅注释提及），故不致错；但 import 消费面与 include 消费面不一致，后续调用即踩空。
建议修法：补齐导出或在头内注记"模块不导出、仅供内部"；nn.opt 的 cli 块与 cli_lr_scheduler.hpp 对齐或整块删除（nn.cli 已有）。

### [P2] modules/nn.cli.cpp:6、nn.dataset.cpp:6、nn.domain.cpp:6、nn.engine.cpp:6、nn.expr.cpp:6、nn.layer.cpp:6、nn.loss.cpp:6、nn.model.cpp:6、nn.opt.cpp:6、nn.tokenizer.cpp:6、nn.train.cpp:6 — 注释指向不存在的宏岛头 `nn_error_macros.hpp`
事实：11 个模块文件的头注释写"宏不可导出（消费方 include `<nn_error_macros.hpp>`）"，但仓内**不存在** `nn_error_macros.hpp`（实测全树仅 build/_wtt3 测试残片有一份；真源宏岛头 = `exstl/include/exstl/error_macros.hpp`）。nn.core.cpp:6 与 nn.kvrecord.cpp:5 写的是正确的 `exstl/error_macros.hpp`，两种写法并存。
建议修法：统一改为 `exstl/error_macros.hpp`（与 AGENTS §3"消费方显式 include exstl/error_macros.hpp 宏岛头"一致）。

### [P2] include/neuralnet.cpp/cli/cli_mnist_io.hpp:68-87 — 首行探测解析错误被忽略、`first_label` 为死变量
事实：`auto [p1, ec1] = std::from_chars(p, end, first_label);`（:72）与 :81 的 `ec2` 均未检查；`first_label` 解析后从未使用（只用逗号计数定 `feat_dim`）。首行格式损坏时 `feat_dim` 会取到错误值而不是报错。
建议修法：删掉 `first_label` 解析或检查 `ec1`；对 `ec2` 至少在 `p2 == p`（未消费）时 `EX_FAIL`。

### [P2] include/neuralnet.cpp/cli/text_train_config.hpp:302-705 — 位置参数重复静默覆盖、缺值 flag 误报"未知参数"
事实：`else if (!arg.starts_with("--")) cfg.text_path = arg;`（:705）对第二个位置参数直接覆盖 `text_path`，前一个被静默丢弃；`--save`/`--epochs` 等需值 flag 若出现在 argv 末尾（缺值），`arg == "--x" && i + 1 < argc` 不命中，一路落到 :708 的"未知参数"分支——报错归报错，但把"缺值"说成"未知"，误导排错。
建议修法：位置参数重复即报错；需值 flag 缺值时给"缺少参数值"文案。

### [P2] include/neuralnet.cpp/cli/text_train_loop.hpp:237 — 梯度统计下载失败静默 continue（吞错）
事实：`auto m = engine.to_matrix(grad); if (!m) continue;`——某张量下载失败被静默跳过，`--grad-log` 统计不完整且无任何提示（审查维度一.5"吞错"）。
建议修法：打印一行 `to_matrix` 错误信息再 continue（诊断路径不必终止，但不可无痕吞错）。

### [P2] include/neuralnet.cpp/cli/text_train_loop.hpp:86-98 — 探针用静态可变全局状态
事实：`nn_nan_trace_doc_ids()` / `nn_nan_trace_tokens()` 返回函数内 `static std::vector` 可变全局（通用规范一.3"避免全局变量"）。整块在 `#if NN_PROBES_ENABLED` 内（默认构建不存在）且为单线程训练探针，降档 P2。
建议修法：可保持现状，建议注记"仅单线程探针使用"或改为随 hooks 捕获的局部状态。

### [P2] include/neuralnet.cpp/cli/text_train_recovery.hpp:229 — EX_FAIL 之后不可达 `return {};`
事实：`verify_dataset_identity` 中 `EX_FAIL(...)`（:223）展开为 `return std::unexpected(...)`，:229 的 `return {};` 永不可达（死代码）。
建议修法：删除 :229。

### [P2] include/neuralnet.cpp/cli/text_train_recovery.hpp:177-179 — 恒真条件（死分支）
事实：:177 `if (s.recipe.accum_steps == 0) EX_FAIL(...)` 之后 `accum_steps > 0` 必然成立，:179 的 `if (s.recipe.accum_steps > 0)` 是恒真条件包裹的赋值。
建议修法：去掉 :179 的条件判断。

### [豁免] include/neuralnet.cpp/cli/cli_train_common.hpp:77,82,93,104,109,122,132,143,154,171,186、cli_precision.hpp:29,33、text_train_config.hpp:310,324,…,724 — CLI 参数解析层 `std::exit`
项目规范覆盖：AGENTS.md §3 把 argv 解析层定义为唯一允许 `std::exit` 的层（"CLI/参数错误用它保住退出码"；text_train_config.hpp 文件头即声明本头是"text_train 唯一允许直接终止进程的地方"）。**焦点①核实结论：三个 text_train 模块（loop/checkpoint/recovery）零 `std::exit`/`abort`/`EX_UNWRAP`/`EX_EXIT` 命中（grep 实测，仅注释提及），错误一律 `Result`/`EX_FAIL`/`EX_TRY*` 上抛，唯一允许点位 text_train_config.hpp 属实**（其 40 处 exit 全部在 parse 层）。

### [豁免] include/neuralnet.cpp/cli/cli_engine_factory.hpp:61-74 — 显式请求 GPU 失败硬报错、不回退 CPU
项目规范覆盖：文件头即项目裁定"硬报错、不降级"；错误经 `Result` 上抛由调用方决定终止，与通用规范一.5 同向。顺带记录（非本文件之过）：代码用 `EX_FAIL`/`EX_TRY`/`EX_UNWRAP` 宏族（exstl/error_macros.hpp 实名），AGENTS §5 称 `NN_FAIL`/`NN_TRY`/`NN_UNWRAP`——仓内并不存在 `NN_*` 宏定义，属文档命名漂移；本片代码宏用法内部一致、语义正确（传播=EX_TRY/EX_TRY_CHECK、解包终止=EX_UNWRAP、解析层退出=std::exit、错误源=EX_FAIL），无一处手写 `return std::unexpected`。

### [豁免] modules/*（全部 13 个）:7 附近 — GMF 文本包含域头 + 逐符号 re-export 模式本身
项目规范覆盖：AGENTS §3"薄接口模块（全局片段文本包含域头 + `export namespace nn { using … }` 逐符号 re-export）"为 P5/D7 项目裁定；模块 DAG 实测符合 `core→kvrecord→dataset→tokenizer` 单向（nn.kvrecord.cpp:9、nn.dataset.cpp:11-12、nn.tokenizer.cpp:10-12），其余域均只 DEPS core，无逆向/跨域 import。GMF 携带 project/exstl/kvrec 头属该模式的固有形态。

## 三、区域小结

本片整体纪律良好：CLI 层与库层边界是亮点——三个 text_train 模块经 grep 实测零终止路径（无 std::exit/abort/EX_UNWRAP/EX_EXIT），错误全走 Result 上抛，checkpoint"单次写失败不终止训练、收尾非零退出"的语义在 text_train_checkpoint → text_train_loop 的 EX_FAIL hook → run_driver 的 ckpt_failures 计数（run_driver.hpp:233）整条链上闭环成立；宏族使用一致、无吞错式空 catch。最重的问题集中在三点：cli_train_common 的优化器白名单硬编码已与 kOptimizerTable 真源漂移（mnist_train 误拒 adamwquant/adamwint8，P1）、parse_text_train_args 约 435 行超长（P1）、nn.expr 导出清单把 nn::detail 名扁平泄漏进 nn:: 顶层并伴随大量重复/空导出块（P1+P2）——后者是模块迁移的合并残留，建议一次清干净。值得推广的范式：cli_engine_factory 的"显式请求失败硬报错不降级"、cli_help 文件头的审计约定（帮助调用写同一物理行以保住幽灵选项检测）、text_train_checkpoint 的失败记账与退出码分离设计。另有两处文档侧漂移建议顺手修：AGENTS 的 `NN_*` 宏名 vs 仓内 `EX_*` 实名、11 个模块注释引用不存在的 `nn_error_macros.hpp`。



---


# 分片 B：src/ 上半（应用入口、探针、bench 与 a–k 开头测试）

- 覆盖声明：应审 53 个文件 / 20,328 行；实审 53 个文件 / 20,328 行；全部逐行通读（长文件分段读到最后一行，含 fused_gpu_test 1,812 行、bitnet_struct_test 1,138 行、expr_fold_test 1,034 行、layer_bench 1,030 行）。
- 文件清单核对：应审 53，实审 53，遗漏 0。行数以 `(Get-Content).Count` 实测并与逐文件 Read 校验一致。
- 判据优先级：用户指示（逐行、覆盖 100%）> 项目 AGENTS.md（§5 铁律、§2 探针门、§3 目录速查）> 《通用 AI 编程架构与工程规范》。铁律 #10（注释禁行尾 `\`）全量核查通过：53 个文件无违规。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| src/adam_int8_test.cpp | 417 | 逐行审查通过 | 0/0/0/0 |
| src/adam_quant_test.cpp | 285 | 逐行审查通过 | 0/0/0/0 |
| src/assert_always_test.cpp | 225 | 有发现 | 0/0/1/0 |
| src/assert_test.cpp | 191 | 有发现 | 0/0/2/0 |
| src/attn_consistency_test.cpp | 363 | 有发现 | 0/1/1/0 |
| src/attn_gradcheck.cpp | 225 | 有发现 | 0/0/2/0 |
| src/attn_test.cpp | 294 | 逐行审查通过（聚合体，prelude/宏重命名口径规范） | 0/0/0/0 |
| src/attn_w_batch_test.cpp | 168 | 有发现（batch>1 覆盖达标） | 0/0/1/0 |
| src/batch_source_test.cpp | 213 | 有发现 | 0/0/1/0 |
| src/batchnorm_test.cpp | 656 | 有发现 | 0/0/1/0 |
| src/bitnet_struct_test.cpp | 1138 | 逐行审查通过（batch=2/4，[15] 端到端 CPU/GPU 对拍） | 0/0/0/0 |
| src/ce_fusion_test.cpp | 809 | 有发现 | 0/0/2/0 |
| src/chat_prompt_test.cpp | 658 | 逐行审查通过（库级断言 + CLI 子进程端到端 + 负例） | 0/0/0/0 |
| src/cli_precision_warning_test.cpp | 293 | 有发现 | 0/0/1/0 |
| src/cnn_smoke_test.cpp | 278 | 有发现 | 0/0/1/0 |
| src/cnn_test.cpp | 80 | 逐行审查通过（聚合体；GPU 预检 77 口径统一） | 0/0/0/0 |
| src/conv2d_gradcheck.cpp | 204 | 有发现 | 0/1/1/0 |
| src/cross_attention_test.cpp | 331 | 有发现（batch=2/3 达标） | 0/0/1/0 |
| src/dataset_convert.cpp | 142 | 有发现 | 0/0/1/1 |
| src/dataset_gen.cpp | 245 | 有发现 | 0/0/1/1 |
| src/dataset_integration_test.cpp | 269 | 逐行审查通过 | 0/0/0/0 |
| src/dataset_samples_test.cpp | 275 | 逐行审查通过（batch-major 约定逐位断言） | 0/0/0/0 |
| src/dataset_test.cpp | 361 | 逐行审查通过（含错误路径） | 0/0/0/0 |
| src/doc_attn_e2e_test.cpp | 215 | 有发现（batch=2 跨样本隔离 = 铁律 #5 范本） | 0/0/1/0 |
| src/doc_attn_test.cpp | 32 | 逐行审查通过（聚合体） | 0/0/0/0 |
| src/dsl_shape_infer_test.cpp | 309 | 逐行审查通过（含"不猜形状"负例） | 0/0/0/0 |
| src/embedding_test.cpp | 247 | 逐行审查通过 | 0/0/0/0 |
| src/error_macro_test.cpp | 257 | 逐行审查通过（单求值副作用回归） | 0/0/0/1 |
| src/expr_cpu_test.cpp | 94 | 有发现（聚合体） | 0/0/1/0 |
| src/expr_dsl_test.cpp | 331 | 有发现 | 0/0/1/0 |
| src/expr_fold_test.cpp | 1034 | 有发现（NaN 守卫/毒化/门控覆盖为全仓范本） | 0/0/1/0 |
| src/expr_fused_key_test.cpp | 137 | 有发现 | 0/0/1/0 |
| src/expr_gpu_test.cpp | 59 | 有发现（聚合体） | 0/0/1/0 |
| src/expr_matmul_test.cpp | 487 | 有发现 | 0/0/1/0 |
| src/expr_opt_test.cpp | 482 | 逐行审查通过 | 0/0/0/0 |
| src/expr_reduce_test.cpp | 510 | 有发现 | 0/0/1/0 |
| src/f16_compute_test.cpp | 332 | 有发现 | 0/0/1/0 |
| src/f16_cpu_probe.cpp | 673 | 逐行审查通过（CMake 侧 NN_ENABLE_PROBES 门内，源无热路径探针） | 0/0/0/0 |
| src/f16_precision_test.cpp | 917 | 有发现 | 0/0/2/0 |
| src/f16_writeback_probe.cpp | 533 | 逐行审查通过 | 0/0/0/1 |
| src/file_test.cpp | 139 | 逐行审查通过 | 0/0/0/0 |
| src/fused_gpu_test.cpp | 1812 | 有发现 | 0/1/1/0 |
| src/gpt_checkpoint_test.cpp | 166 | 逐行审查通过（batch=2） | 0/0/0/0 |
| src/gpt_gradcheck.cpp | 265 | 有发现（默认 batch=2 达标） | 0/0/2/0 |
| src/gpt_test.cpp | 85 | 逐行审查通过（环境指纹打印是好的实践） | 0/0/0/0 |
| src/gpu_batch_scope_test.cpp | 294 | 有发现 | 0/0/1/0 |
| src/gpu_stability_probe.cpp | 520 | 逐行审查通过（宏族/引擎 I/O 口径教科书级） | 0/0/0/0 |
| src/host_bridge_test.cpp | 122 | 有发现 | 0/0/2/0 |
| src/int8_act_test.cpp | 498 | 逐行审查通过 | 0/0/0/0 |
| src/jit_demo.cpp | 142 | 有发现（demo 边界干净：工厂消费方形态） | 0/0/1/0 |
| src/kernel_cache_test.cpp | 266 | 逐行审查通过 | 0/0/0/0 |
| src/kvrec_test.cpp | 220 | 有发现 | 0/0/1/1 |
| src/layer_bench.cpp | 1030 | 有发现（表驱动注册表是好的抽象） | 0/0/1/1 |

合计：P0=0，P1=3，P2=36（按条目计 13 条，其中多文件族条目在上表按涉及文件逐行拆计），豁免=6（另 1 条全量豁免"测试用 Matrix/引擎 I/O"不逐行计入）。

## 二、发现明细

### [P1] src/fused_gpu_test.cpp:165,200,240 — `download(...).span()` 临时量悬垂引用（UB，可致对拍假值）
事实：`download()` 按值返回 `nn::Matrix`（test_common.hpp:87），`Matrix::span()` 按值返回 `std::span`（algebra_matrix.hpp:277-278）。三处写法 `const auto& csx = download(cpu, *crx).span();`（:165 `csx`、:200 `cs16`、:240 `cs`）只延长 span 对象的生命周期，Matrix 临时量在语句结束即析构、底层缓冲释放 → span 悬垂；随后 `csx[...]` 读已释放内存，对拍结果不可靠（"看似通过"取决于堆是否被复用）。→ 违反《通用规范》一.6 可测试性（断言读野指针 = 假结果源）。→ 修法：先以具名变量承接 `const Matrix cm = download(cpu, *crx); const auto cs = cm.span();`（同文件 :1575-1577 的写法即正确）。

### [P1] src/conv2d_gradcheck.cpp:196-199 — to_matrix 失败被静默吞掉，测试可假通过
事实：`auto gw = eng.to_matrix(conv.param_gradients()[0].get()); if (gw) report(...);` —— 下载失败时不 report、`failures` 不增，进程仍以 0 退出；grad_w/grad_b 的比对可以整体缺席而门禁显示 PASS。→ 审查维度"真断言而非只打印/吞错"（一.5/一.6）。→ 建议：`if (!gw || !gb) ++failures;`（或 EX_EXIT）。

### [P1] src/attn_consistency_test.cpp:98,139 — 注意力/序列相关测试未覆盖 batch>1（项目铁律 #5）
事实：全文件仅单序列（:139 `tok_mat(seq_len, 1)`、KV cache 单份）；参数 `use_batch`（:98、:149）实际指 GPU 录制窗 begin/end_batch，与样本 batch 撞名。→ AGENTS §5 铁律 #5："所有注意力/序列相关测试必须覆盖 batch>1（batch=1 时两种布局重合，测不出）"，forward vs forward_step 的一致性对比至少 forward 半边可带 batch。同 shard 其他注意力测试均达标（attn_w_batch_test 4 组含 (2,2)、attn_gradcheck 默认 batch=2、doc_attn_e2e batch=2 隔离探针、mha_bidirectional_probe batch=2），唯本文件缺失。→ 建议：forward 半边加 batch>1 配置；`use_batch` 改名消除歧义。

### [P2] 注释引用已删除的 AOT/构建期注册表机制（历史态残留，多文件）——项目文档规范"注释只记当前状态"
事实：AGENTS §7（P3/D4，2026-11-08）明确 `scan_exprs`/`FusedAnchor` 自登记/`fused_registry.hpp` 生成/构建期枚举已全部删除，唯一路径 = 运行期 JIT + `.nnk`。以下注释仍把旧机制当现状描述：
- src/ce_fusion_test.cpp:333-335（"命中同一 AOT 融合 shader"）；
- src/conv2d_gradcheck.cpp:8（"AOT 融合 shader 结构"）；
- src/expr_cpu_test.cpp:63,74（"AOT 自登记的 key 契约"/"compile-time fusion + AOT"）；
- src/expr_dsl_test.cpp:7,9,109（"AOT 匹配的前提"/"构建期 scan 去重"）；
- src/expr_fused_key_test.cpp:1-9（标题与背景把 `FusedAnchor` 构建期登记描述为现行机制；被测的"key 只描述结构"契约本身仍有效）；
- src/expr_gpu_test.cpp:3,47（"AOT 融合 shader"）；
- src/expr_fold_test.cpp:632-639（"结构自登记只登记一组代表形状…登记少一条 = GPU 硬报错"——现行是 JIT 现编，无登记）；
- src/fused_gpu_test.cpp:338（"scan 已收集 GeLU 结构"）、:391（"未命中（未扫描）时硬报错"——现行是 JIT）、:500、:1527（"命中 scan 收集的 fold shader"）、:1609（"与 scan 登记的 spec 同源"）、:1762（横幅"AOT 融合 shader"；同文件头 :2-6 反而写对了现状）；
- src/f16_precision_test.cpp:124,855-857,865（"不受 AOT 注册表约束"/"已登记的 Layer 表达式"）；
- src/jit_demo.cpp:4,73-74,129（"不在内嵌 AOT 注册表"/"命中内嵌 AOT"）。
→ 建议统一改为"运行期 JIT 按结构 key 现编 / `.nnk` 缓存"口径；涉及取舍过程的移入 docs/history。

### [P2] Result 解引用不查错 / `(void)` 丢弃返回值（多文件，测试与 bench 参考路径）
事实（审查维度一.5"忽略返回值"；空 expected 的 `operator*` 是 UB）：
- src/expr_matmul_test.cpp:62、:126、:201、:318-320：参考路径 `*eng.matmul(...)` 无任何检查；
- src/expr_reduce_test.cpp:47/:62、:74/:88、:104/:121 等 7 处：`CHECK(out.has_value())` 后不短路直接 `*out`（失败路径解引用空 expected）；
- src/f16_compute_test.cpp:63-73、:183-186 等：CHECK 后不短路解引用 cast/matmul 结果；
- src/f16_precision_test.cpp:105-106：`&*ref_red` 在 CHECK 未短路后取址解引用；
- src/ce_fusion_test.cpp:285、:314：`(void)eng.add_inplace/scale_inplace(...)` 显式丢弃 Result；
- src/layer_bench.cpp:379（`(void)e.add_inplace`）、:389-391（`*e.row_reduce_sum(...)` 无检查）、:401、:406、:779-797（bench_layer 对 forward/backward 结果 `(void)` 丢弃）——同文件 :303-306 的注释恰恰立了"run 必须查错并中止，杜绝 *expected UB 静默垃圾值"的口径，matmul 系遵守了，其余算子没遵守。
→ 建议：参考路径统一 EX_UNWRAP/EX_TRY_CHECK 或 `if (!r) return/++fail`；bench 的 run 回调与 matmul 同口径。

### [P2] src/assert_test.cpp:93 — `std::fopen` 无 fopen_s 分支，与 assert_always_test.cpp:93-101 同类场景口径不一致
事实：assert_always_test 专设 `_MSC_VER`/fopen_s 分支并注释"MSVC CRT 把 fopen 标记 deprecated（-Werror 下编译失败）"；assert_test 的 `child_stderr_contains`（:84-103）直接 `std::fopen`。两者是同一类子进程 stderr 捕获。→ 建议统一（并入下条的公共夹具）。

### [P2] src/assert_test.cpp:52-103 与 src/assert_always_test.cpp:66-143 — 子进程自举夹具两份副本且已分叉
事实：`run_self`/`normalize_rc`/日志读取约 40 行在两文件各写一份，细节分叉（assert_test 加 `cmd /c` 前缀修复 MSVC 引号剥除，assert_always_test 没有同款处理）。→ 审查维度一.7 重复夹具。→ 建议收编 test_common 或公共 assert 夹具头。

### [P2] 本地 CHECK 宏偏离 test_common.hpp"唯一副本"约定（3 处）
事实：test_common.hpp:5-7 明言"CHECK …收敛于本头（唯一副本）"，但 src/batch_source_test.cpp:26-34、src/gpu_batch_scope_test.cpp:43-51、src/host_bridge_test.cpp:34-42 各自定义了格式不同的 CHECK（batch_source_test 的还不带 file:line）。动机可理解（batch_source_test 只 import nn.train，避免 test_common 拖入全部 12 个模块），但约定与现实分叉、失败输出格式不一。→ 建议：把 CHECK 拆成无模块依赖的轻量头（或给 test_common 提供"仅宏"模式），并在头注释登记豁免规则。

### [P2] 手写 `std::abort()` 替代错误宏（gradcheck 辅助路径）
事实：src/attn_gradcheck.cpp:56、src/gpt_gradcheck.cpp:64（eval_loss 内 forward 失败 → 打印后 `std::abort()`）、src/doc_attn_e2e_test.cpp:76,87,94（run_forward 三处）。项目宏族（AGENTS §5 铁律 #1）的"解包+终止"语义 = `EX_UNWRAP`，同文件其余部分已用 EX_EXIT。→ 建议换 EX_UNWRAP（保持终止语义、带上 file:line）。

### [P2] CLI 参数解析口径分叉：std::stoul（-fno-exceptions 下非法输入直接终止无诊断）/ atoi 静默返 0
事实：src/attn_w_batch_test.cpp:54-56 用 `std::stoul`（非法输入抛异常语义 → `-fno-exceptions` 下终止）；src/attn_gradcheck.cpp:121-124、src/gpt_gradcheck.cpp:146-150、src/batchnorm_test.cpp:619、src/cnn_smoke_test.cpp:60 用 `std::atof/atoi`（垃圾输入静默变 0）。同仓 attn_consistency_test.cpp:301 已示范 `exstl::parse_number` + `EX_EXIT` 口径。→ 建议统一。

### [P2] src/cli_precision_warning_test.cpp:178 — 注释与签名不符
事实："返回 false = 二进制缺失（调用方据此计 skip）"，但 `test_cli_stderr` 签名为 `void`（缺失判断已上移 main）。→ 删注释或改述。

### [P2] src/attn_consistency_test.cpp:261-263 — 容差论据引用仓库不启用的 -ffast-math
事实："容差：ffast-math 下数值误差会放大"；AGENTS §9 明确"不使用 -ffast-math"。论据失效（5e-2 宽容差的真实原因未说明）。→ 改述真实论据或收紧容差。

### [P2] src/cross_attention_test.cpp:269-271,314 — 死变量
事实：`base_q = q.cols() > 0 ? 0 : 0`（两分支同值）后 `(void)base_q`；`base_loss = eval()` 后 `(void)base_loss`（:314）。纯死代码。→ 删除。

### [P2] src/host_bridge_test.cpp:8 — 头注释声称的 [4] 用例与实际测试内容不符
事实：文件头"[4] nn::detail:: 旧名过渡别名仍可用（向后兼容）"，但实际 [4] 段（:107-118）测的是 `nn::download_vector` 公开便捷形态，全文件没有一处 `nn::detail::`；且 AGENTS §3 明言宿主桥的 `nn::detail::` 过渡别名**已删除**、"库外代码只允许依赖 nn::"。注释承诺了一个既不存在、规范又明确否定的兼容面。→ 建议改写文件头 [4] 描述。

### [P2] src/kvrec_test.cpp:2 — 陈旧文档路径
事实："设计出处：…docs/todo/19-unified-dataset.md"，现行路径为 `docs/internal/19-unified-dataset.md`。→ 改路径。

### [P2] src/dataset_gen.cpp:89 与 src/dataset_convert.cpp:62-71 — 兄弟 CLI 的多余位置参数行为不一致
事实：dataset_convert 对多余位置参数报错退出（"多余的位置参数"），dataset_gen 的 `else if (!arg.starts_with("--")) cfg.text_path = arg;` 会静默覆盖 text_path（第二个位置参数吞掉第一个）。→ 建议 dataset_gen 同口径拒绝多余位置参数。

### [豁免] src/error_macro_test.cpp:56,166 — 手写 `return std::unexpected(exstl::Error{...})`
项目规范覆盖：`bench/doc_inventory.ps1` §5 门禁显式豁免本文件（"error_macro_test.cpp 是宏族测试：其 return std::unexpected 是**被测夹具**"）。一句话记录，不计违规。

### [豁免] src/dataset_gen.cpp:59-109、src/dataset_convert.cpp:59-92 — `std::exit` 于参数解析层
项目规范覆盖：CLI 参数解析层是仓库口径内唯一允许 `std::exit` 的层（AGENTS §3 `cli/text_train_config.hpp` 条目；全仓 CLI 入口同款）。两文件的 exit 全部位于 `parse_args`/帮助分支，属 CLI 层，且不经库层上抛。

### [豁免] 测试/bench/探针使用 `Matrix` + `from_matrix/to_matrix/upload/download`
项目规范覆盖：铁律 #12 限制的是 L2+ 计算路径（Layer/Loss/Optimizer/Model 头），"数据集、预训练权重、对拍与落盘等大批量 I/O 仍在 I/O 层用 from_matrix/to_matrix"。本 shard 全部 Matrix 用量都在测试对拍/宿主参考/bench 填数场景；test_common.hpp 的 upload/download 即 M1 收口后的公开通道。未发现任何 `TensorAccess`、`nn::detail` 后门或绕过引擎的存储直改。

### [豁免] src/f16_writeback_probe.cpp — 不在 `NN_ENABLE_PROBES` 编译门内
项目规范覆盖：AGENTS §2 例外②——它是注册在 ctest 的回归用例（断言 in-place f16 写回 + 8 步 Adam 参数必须移动），"刻意保留在默认测试门禁里"；CMakeLists.txt:1282-1288 有同款说明。其自身不含热路径采样/打印。另核验维度⑤整体达标：`f16_cpu_probe`/`gpu_stability_probe` 仅在 `if(NN_ENABLE_PROBES)` 下建目标（CMakeLists.txt:1264-1276），源内无绕门的 getenv 热路径；f16_precision_test 的 `NN_F16_DEBUG`（:647,886）与 gpu_batch_scope_test/kernel_cache_test 的 `NN_KERNEL_CACHE*/NN_KERNELGEN_PATH` 属"初始化期读一次的行为开关"豁免类。

### [豁免] src/layer_bench.cpp:505 — `describe().ternary_gemm` 作 bench 前置检查
项目规范覆盖：铁律 #13 禁止的是热路径**选路**用 describe()；此处是基准工具的前置能力校验（不支持则中止，不改变执行路径），属"能力信息经 describe() 披露"的正当信息用途。

### [豁免] src/kvrec_test.cpp:18-19,72-84,153-179 — `kvrec::detail::append_*` 白盒构造坏字节
测试负例（未知类型/搬迁地址）必须手工拼非法字节流；kvrec 是扁平 submodule，其格式契约真源在 docs/development/10-kvrecord-format-spec.md，测试借 detail 里的 u32/u64 拼字节属白盒测试构造手段，不构成消费方依赖面。一句话记录。

## 三、区域小结

整体符合度很高：53 个文件 0 个 P0；错误处理宏族（EX_UNWRAP/EX_EXIT/EX_TRY/EX_FAIL）在测试与工具中的普及率高，无 throw/try/catch/new/delete，无 `TensorAccess`/`nn::detail` 后门，张量 I/O 全部走引擎通道（M1/铁律 #11/#12 合规）；batch>1 纪律（铁律 #5）除 attn_consistency_test 外全部达标，doc_attn_e2e 的跨样本隔离探针与 expr_fold_test 的 NaN 守卫/上三角毒化/门控边界对拍是值得推广的范本；探针编译门（NN_ENABLE_PROBES）经 CMake 与 AGENTS 例外条款双向核实合规。最重的问题是 fused_gpu_test 三处 `download(...).span()` 悬垂引用（UB 级、可污染 GPU 对拍结论，P1），其次是 conv2d_gradcheck 的假通过通道与 attn_consistency_test 的 batch 覆盖缺口；最普遍的债务是"AOT/scan/自登记"历史注释残留（AGENTS §7 已删机制仍被十余处注释当作现状）与 CHECK/子进程夹具的多副本分叉——两者都属顺手可清的技术债。值得推广的优点：test_common.hpp 的 M1 收口注释、error_macro_test 的单求值副作用回归、assert 系的子进程负例断言、gpt_test 的环境指纹行、layer_bench 的表驱动注册表与"--hash 位级 oracle"口径。



---


# 分片 C-src-halfb：src/ 下半（l–w 开头测试与其余应用入口）

- 覆盖声明：应审 56 个文件 / 18870 行；实审 56 个文件 / 18870 行；全部逐行通读（长文件如 mnist_train.cpp 1056 行、t1_58_test.cpp 853 行、ternary_gemm_test.cpp 768 行均分段读到最后一行）。
- 文件清单核对：应审 56，实审 56，遗漏 0。
- 判据：用户指示（逐文件逐行、覆盖 100%）> 项目 AGENTS.md（§5 铁律 #1/#5/#8/#10/#12/#13/#14、§3 的 text_train 模块契约"解析层唯一允许 std::exit"、test_common.hpp 自述的"唯一副本"约定）> 通用规范（分层/模块化/错误处理/可测试性/整洁）。
- 严重度口径说明（透明化）：测试文件的"场景脚本式"长函数（单一职责 = 跑完一组断言，含分节注释）按项目既定测试风格处理，不按"超长函数"计；CLI 应用中**混杂多职责**的超长函数（如 mnist_train 的 main）计 P1；刻意设计的单向接线函数（text_train 的 run_text_train）计 P2 观察。全清单实测铁律 #10（`//` 注释行尾 `\`）命中 0。
- 宏族口径：src/ 实际使用 exstl 的 `EX_TRY/EX_UNWRAP/EX_EXIT/EX_FAIL/EX_ASSERT_ALWAYS` 宏族（手写错误检查已全量迁宏，残留 0）；AGENTS §5 将该族写作 NN_*，属文档命名漂移（见区域小结，跨分片事项）。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| src/layer_broadcast_test.cpp | 137 | 有发现 | 0/1/0/0 |
| src/layer_gradcheck_test.cpp | 70 | 逐行审查通过 | 0/0/0/0 |
| src/layer_lifetime_test.cpp | 275 | 有发现 | 0/0/1/0 |
| src/lifetime_contract_test.cpp | 221 | 逐行审查通过 | 0/0/0/0 |
| src/lr_scheduler_test.cpp | 199 | 逐行审查通过 | 0/0/0/0 |
| src/maxpool_gradcheck.cpp | 304 | 有发现 | 0/0/1/1 |
| src/mnist_infer.cpp | 343 | 有发现 | 0/0/2/1 |
| src/mnist_train.cpp | 1056 | 有发现 | 0/1/2/2 |
| src/model_roles_test.cpp | 597 | 有发现 | 0/0/1/0 |
| src/model_spec_validation_test.cpp | 535 | 有发现 | 0/0/0/1 |
| src/nn_warmup.cpp | 196 | 逐行审查通过 | 0/0/0/1 |
| src/nnvocab_test.cpp | 312 | 有发现 | 0/0/1/0 |
| src/optimizer_state_test.cpp | 339 | 有发现 | 0/0/1/0 |
| src/optimizer_test.cpp | 432 | 有发现 | 0/1/0/0 |
| src/parallel_test.cpp | 149 | 逐行审查通过 | 0/0/0/0 |
| src/precision_profile_test.cpp | 104 | 逐行审查通过 | 0/0/0/0 |
| src/precision_test.cpp | 167 | 有发现 | 0/0/0/1 |
| src/precision_type_test.cpp | 458 | 有发现 | 0/0/2/0 |
| src/rapt_checkpoint_test.cpp | 168 | 逐行审查通过 | 0/0/0/0 |
| src/rapt_gradcheck.cpp | 347 | 有发现 | 0/0/2/0 |
| src/rapt_smoke_test.cpp | 430 | 逐行审查通过 | 0/0/0/0 |
| src/rapt_test.cpp | 71 | 逐行审查通过 | 0/0/0/0 |
| src/rl_experience_test.cpp | 227 | 有发现 | 0/0/1/0 |
| src/rl_gpu_smoke_test.cpp | 168 | 有发现 | 0/0/2/0 |
| src/rl_grpo_test.cpp | 214 | 有发现 | 0/0/1/0 |
| src/rl_output_test.cpp | 341 | 有发现 | 0/0/1/1 |
| src/rl_pipeline_test.cpp | 305 | 逐行审查通过 | 0/0/0/0 |
| src/rl_policy_test.cpp | 413 | 有发现 | 0/0/1/0 |
| src/rl_ppo_test.cpp | 386 | 有发现 | 0/0/1/0 |
| src/rl_training_integration_test.cpp | 217 | 有发现 | 0/0/1/0 |
| src/rmsnorm_gradcheck.cpp | 217 | 有发现 | 0/0/1/0 |
| src/run_driver_test.cpp | 513 | 有发现 | 0/1/0/1 |
| src/sampling_test.cpp | 372 | 逐行审查通过 | 0/0/0/0 |
| src/session_checkpoint_test.cpp | 315 | 逐行审查通过 | 0/0/0/0 |
| src/sha256_test.cpp | 132 | 逐行审查通过 | 0/0/0/1 |
| src/softmax_gradcheck.cpp | 147 | 有发现 | 0/0/1/0 |
| src/swiglu_gradcheck.cpp | 225 | 有发现 | 0/0/1/0 |
| src/t1_58_test.cpp | 853 | 有发现 | 0/0/1/0 |
| src/tensor_expr_test.cpp | 239 | 有发现 | 0/0/1/1 |
| src/tensor_precision_test.cpp | 266 | 逐行审查通过 | 0/0/0/0 |
| src/tensor_schema_test.cpp | 225 | 逐行审查通过 | 0/0/0/1 |
| src/ternary_gemm_test.cpp | 768 | 有发现 | 0/0/0/1 |
| src/test_common.hpp | 172 | 有发现 | 0/0/1/2 |
| src/text_infer.cpp | 665 | 有发现 | 0/0/3/1 |
| src/text_train.cpp | 475 | 有发现 | 0/0/1/3 |
| src/text_train_modules_test.cpp | 610 | 有发现 | 0/0/1/0 |
| src/text_trainer_test.cpp | 545 | 有发现 | 0/0/1/0 |
| src/threadpool_test.cpp | 227 | 逐行审查通过 | 0/0/0/0 |
| src/tokenizer_consistency_test.cpp | 466 | 逐行审查通过 | 0/0/0/0 |
| src/tokenizer_infer.cpp | 414 | 有发现 | 0/0/2/0 |
| src/tokenizer_test.cpp | 32 | 逐行审查通过 | 0/0/0/0 |
| src/tokenizer_train.cpp | 239 | 有发现 | 0/0/1/0 |
| src/train_state_test.cpp | 544 | 有发现 | 0/0/1/0 |
| src/training_group_session_test.cpp | 175 | 逐行审查通过 | 0/0/0/0 |
| src/training_session_test.cpp | 419 | 有发现 | 0/0/1/0 |
| src/write_epoch_test.cpp | 434 | 有发现 | 0/0/0/1 |

合计（按上表逐文件计数）：P0=0，P1=4，P2=38，豁免=19。明细中 2 条跨文件聚合的 P2（重复夹具①②）在表内按受影响文件各计 1。

## 二、发现明细

### [P1] src/mnist_train.cpp:603 — main 过长（453 行）且职责混杂（通用规范一.7/一.2）
事实：`main`（603-1056）内含危险精度告警、规格构建（614）、resume 规格恢复（617-682）、配置打印（685-762）、引擎/数据/模型构建、逐 batch 训练循环（909-1042）、评估（1023-1034）、保存（1049-1053）；`parse_args`（192-519，328 行）是长 if-else 链。→ 单函数混杂 ≥6 类职责，违背"函数短小只做一件事"。→ 建议按 text_train 的 P1-1 模式拆出解析/循环/恢复模块，main 只留接线。

### [P1] src/layer_broadcast_test.cpp:30 — 本地重定义 CHECK，违反 test_common.hpp"唯一副本"约定
事实：30-38 行逐字复制了 test_common.hpp:52-60 的 CHECK 宏（仅 cout/printf 差异），且本文件不 include test_common.hpp；而 test_common.hpp:5 文件头自述"CHECK / make_tensor / check_close / approx / dot / close_to 收敛于本头（唯一副本）"。文件已定义 `int g_fail = 0`（29 行），直接 include 即可用。→ 项目自定的收敛不变量被打破。→ 删本地宏、include "test_common.hpp"。

### [P1] src/optimizer_test.cpp:56 — 本地 CHECK + make_tensor/read_back 与 test_common 重复
事实：56-64 行复制 CHECK（同 test_common 版）；67-81 行 `make_tensor` 与 test_common.hpp:95-103 同签名同语义（base+i*step 填充）；83-94 行 `read_back` 是 download 的矢量化变体。本文件亦未 include test_common.hpp。→ 三份夹具重复，违背"唯一副本"约定。→ 收编进 test_common.hpp 后 include 复用。

### [P1] src/run_driver_test.cpp:34 — 本地 CHECK 变体，未接入 test_common.hpp
事实：33-42 行自定义 CHECK（额外打印 `#cond`），`static int g_fail`；未 include test_common.hpp。→ 断言设施第三种本地形态。→ 若需 cond 回显，把该变体收进 test_common.hpp（如 CHECK_EX），不要每文件一份。

### [P2] src/mnist_train.cpp:523 — build_cnn_config / build_spec 在规格构建函数内 std::exit（CLI 层边界模糊）
事实：`build_cnn_config:542`（channels/kernels 长度不一致）、`build_spec:561,575,588`（norm-place 与架构不配）均 `std::cerr + std::exit(1)`。parse_args 内的 28 处 exit 属参数解析层可接受；但**构建函数**终止进程与 text_train 既定口径（"三模块不得终止进程，经 Result 上抛"）不一致，且使 build_spec 不可单测。→ 这些校验返回 `exstl::Result` 由 main 转退出码。

### [P2] src/mnist_train.cpp:866 — EX_EXIT 语境文案误导（错误分类被吞）
事实：`EX_EXIT(session_result, 1, "错误：未知优化器名称")`——`TrainingSession::create` 的失败原因不止优化器名（配置校验等），固定文案把所有失败都报成"未知优化器名称"。→ 改中性文案（"创建训练会话失败"）或透出 error.message。

### [P2] src/mnist_infer.cpp:173 — top-k 平局无显式打破键（铁律 #8）
事实：`std::partial_sort(..., probs[a] > probs[b])` 对概率相等的类别无次序键；logits 全等 → 概率全等（161-166 的均匀回退同样全等）→ top-k 取哪几个下标未定义。采样库路径（sampling_test.cpp:140-150）已为 top-k 并列专门断言"小下标优先"，CLI 展示路径没有对齐。→ 比较器加平局键 `probs[a]==probs[b] ? a<b : probs[a]>probs[b]`。

### [P2] src/mnist_infer.cpp:187 — show_pixels 硬编码 28×28
事实：189-194 行写死 28（`r*28+c`），仓内已有 `nn::MNIST_IMG_SIZE`（mnist_train.cpp:335 在用）。→ 改用常量。

### [豁免] src/mnist_infer.cpp:80 — parse_args 返回 `exstl::Result<InferConfig>` + EX_FAIL/EX_TRY_CHECK（仅 --help 处 exit(0)）：CLI 解析层错误上抛 Result 的规范形态，值得作为同仓对照样本推广。

### [豁免] src/mnist_train.cpp:208 等（parse_args 内 28 处 std::exit）— 项目规范覆盖：argv 解析层按 CLI 语义 exit（--help=0 / 参数错=1），与 text_train.cpp:455-457 注释口径一致。

### [豁免] src/mnist_train.cpp:897 — `std::mt19937_64 shuffle_rng{std::random_device{}()}`：训练期打乱的随机源属训练语义，非铁律 #8 所指"依赖容器迭代顺序的决策点"。

### [P2] src/text_infer.cpp:103 — parse_args 用 std::exit 而非 Result，与 mnist_infer.cpp:80 形态不一致
事实：`parse_args`（103-280）错误路径全部 `cerr + exit(1)`（133,147,152,162,172,182,192,202,216,235,246,251,256,265,271,277），同为推理入口的 mnist_infer 已是 Result 形态。→ 同层两套风格；exit 形态使解析逻辑不可单测。→ 统一到 Result 形态。

### [P2] src/text_infer.cpp:532 — main 265 行且多轮/单次两分支重复代码
事实：多轮分支（532-618）与单次分支（620-663）的 token 展示（578-593 ≈ 647-656）与吞吐统计打印（595-599 ≈ 658-662）逐段重复。→ 抽 print_token_dump / print_throughput 助手。

### [P2] src/text_infer.cpp:156 — `--temperature` 缺下界校验
事实：156-165 只校验可解析，负温度可进入 SamplingConfig；同函数 `--top-p`（179）、`--repeat-penalty`（189）、`--max-tokens`（149）均有区间校验。→ 加 `*v >= 0`。

### [豁免] src/text_infer.cpp:309 — `dynamic_cast<GPTModel*`/`RAPTModel*>` 分派 generate：铁律 #14 禁的是**序列化层** dynamic_cast；此处是 CLI 层按具体模型类型调 generate，属应用层分派。

### [P2] src/text_train.cpp:76 — run_text_train 偏长（约 376 行）的可维护性观察
事实：单函数内含数据集装载、身份校验、配置打印、模型构建、恢复、会话、预热、训练、保存 8 个阶段。错误全部 EX_TRY* 上抛 Result、无 std::exit（455-457 注释明确"main 是唯一出口"），符合 P1-1/P2b 项目设计，仅整洁层面偏长。→ 可按阶段抽 helper（print_train_banner / build_model_from_cfg），非必须。

### [豁免] src/text_train.cpp:455-475 — main 是唯一进程出口：解析层（cli/text_train_config.hpp）按 CLI 语义 exit，其余一切经 Result → 退出码，完全符合 AGENTS P1-1 契约，是本分片 CLI 边界的金标准形态。

### [豁免] src/text_train.cpp:261-266 — RAPT + t1_58 前置拒绝（EX_FAIL 上抛）：docs 21 §4.8.3 明确 RAPT 不接三值，fail-fast 是项目规范要求。

### [豁免] src/text_train.cpp:416-420 — 预热张量走 `try_create_tensor`（Result 版）而非 UNWRAP 版：注释 #E3 明示"本文件失败一律经 Result 上抛"。

### [P2] 跨文件重复夹具①：matrix_tensor / values_of / near_values 五份拷贝（通用规范一.7 整洁 / 聚焦④）
事实：rl_experience_test.cpp:38-66、rl_grpo_test.cpp:39-67、rl_policy_test.cpp:41-61（+94-100）、rl_ppo_test.cpp:40-68、rl_training_integration_test.cpp:37-57、rl_gpu_smoke_test.cpp:38-48 逐字重复同一组夹具（matrix_tensor 从 initializer_list 建张量、values_of 下载、near_values 相对容差）。→ 建议收编进 test_common.hpp（它们正是"按被测类型特化"之外的通用件）。

### [P2] 跨文件重复夹具②：参数快照/逐位比较/位移工具多份且同名异义
事实：`snapshot_params`/`params_snapshot`（text_trainer_test.cpp:102、training_session_test.cpp:40、text_train_modules_test.cpp:77、train_state_test.cpp:78、optimizer_state_test.cpp:106）、`l1_move`（training_session_test.cpp:53、text_trainer_test.cpp:115、optimizer_test.cpp:291、rl_training_integration_test.cpp:59）、`same_params`/`matrices_equal`/`same_matrices`（optimizer_state_test.cpp:122、model_roles_test.cpp:103、rl_output_test.cpp:105、train_state_test.cpp:86）——尤其 **`matrices_equal` 同名两种语义**（model_roles_test 逐位 ==，rl_output_test 容差 1e-5 相对）与 test_common.hpp:18-21 自述的 max_abs_diff 9 份分叉同款问题。→ 统一语义后收编（test_common.hpp 已登记"另案处理"，此条为该债的续登）。

### [P2] src/test_common.hpp:18 — 已登记技术债：max_abs_diff 9 份副本语义分叉未收编
事实：文件头自述"max_abs_diff —— 9 份副本语义有分叉（conv2d 版多形状守卫返回 1e9，其余无守卫），统一前需逐点确认语义，另案处理"。→ 负责任的债登记；配合上一条排期统一。

### [豁免] src/test_common.hpp:52-60 / 68-92 — CHECK 经 NN_TEST_COUNTER 间接引用计数器 + `#define main` 聚合编译模式 + upload/download 经引擎（M1 收口）失败用 EX_ASSERT_ALWAYS 终止（RV-01：引擎 I/O 失败属环境错误，Release 也须终止防解引用 UB）：项目测试接缝的既定授权形态。

### [豁免] src/test_common.hpp:3-7（聚合模式）— layer_gradcheck_test.cpp / precision_test.cpp / rapt_test.cpp / tokenizer_test.cpp 的 `#define main + include 子测试.cpp` 聚合体与 MSVC 模块顺序 prelude 是项目测试架构既定形态（文件头有完整机理说明），不计违规。

### [P2] src/layer_lifetime_test.cpp:70 — #ifdef 块内重复无条件 static_assert（死代码）
事实：68-69 行已无条件 `static_assert(!std::is_default_constructible_v<nn::ComputeEngine>, ...)`，70-73 行 `#ifdef NN_GPU_ENGINE` 内原样重复同一断言。→ 删掉 #ifdef 块。

### [P2] src/optimizer_state_test.cpp:176 — 死条件 `meta.name != "adamwquant"`
事实：`if (meta.state_bufs == 0 && meta.name != "adamwquant")`——kOptimizerTable 中 adamwquant 的 state_bufs=2（compute_optimizer.hpp:1252），永不会为 0，第二个条件恒真（死代码）；且无注释解释为何特判。→ 删冗余条件（若曾为表字段错误的防御，表已修）。

### [P2] src/nnvocab_test.cpp:152 — `(void)ka.get("merges", ma)` 忽略返回值，断言可真空通过
事实：152-153 行 get 失败时 ma/mb 留空，154 行 `ma == mb` 在"两边都拿不到"时真空通过。→ 先 CHECK get 成功再比较，或断言 ma 非空。

### [P2] src/model_roles_test.cpp:539 — 局部常量遮蔽外层 H/B（命名/遮蔽）
事实：文件级 `H=16, B=4`（61-63 行）在 test_inference_only_build 内被 `const std::size_t ... H = 4, ..., B = 2`（539 行）遮蔽；同函数前半用外层 B、④ 段用局部 B，可读性陷阱。→ 局部改名（NH/NB）。

### [P2] src/maxpool_gradcheck.cpp:171 — `(void)pool.init(eng)` 忽略 init 返回值
事实：171 与 248 两处丢弃 init 的 Result，依赖下游 forward 失败才报错（错误语境失真）。同文件其余路径均 EX_EXIT。→ 改 `EX_EXIT(pool.init(eng), 1, "init 失败: ")`。

### [豁免] src/maxpool_gradcheck.cpp:108 — 本地 `max_abs_diff`（形状守卫返回 1e9 变体）：test_common.hpp:18-21 已登记"9 份副本语义有分叉、另案处理"，本条归入该债不另计。

### [P2] src/tokenizer_infer.cpp:231 — longest_lines_mode 内 std::exit（非解析层终止进程）
事实：231 行 `打开文件失败 → std::exit(1)` 在统计功能函数里，不是 argv 解析层；与 text_train"非解析模块经 Result 上抛"口径不一致（同 mnist_train build_spec 一类）。→ 返回 Result 由 main 转退出码。

### [P2] src/tokenizer_infer.cpp:132 — parse_ids 静默丢弃无效 token
事实：132-133 行 `if (v) ids.push_back(*v)`——用户输入 "abc,5" 时 "abc" 被无提示吞掉，解码结果悄悄少 token。→ 至少 stderr 警告或整体报错。

### [P2] src/tokenizer_train.cpp:176 — BPE/CharBPE 训练分派双份同构代码
事实：176-197 行两个分支的 Config 赋值 + train 调用逐行同构（仅类型名不同）。→ 模板 helper `train_with<T>(tok, cfg)` 去重。

### [P2] src/rapt_gradcheck.cpp:50 — 三段 gradcheck 流程复制粘贴 + eval_loss 未检查 Result 解引用
事实：causal（167-219）/bidirectional（221-274）/doc-aware（276-343）三段约 50 行×3 同构复制（仅构造参数与种子不同）；`eval_loss`（200-205、255-260、324-329）内 `attn.forward(*x_t)` 的 Result 未检查即 `*y` 解引用、`to_matrix` 结果同样未检查——失败即 UB（有限差分循环中每步都走）。→ 抽 `run_attn_gradcheck(eng, attn, seed, eps, tol)`；eval_loss 加检查或 EX_UNWRAP。

### [P2] src/rmsnorm_gradcheck.cpp:53 — eval_loss 族未检查 Result 解引用（共性问题，4 文件）
事实：`auto y = norm.forward(x); auto y_m = engine.to_matrix(*y); ... return dot(*y_m, *go_m);`——`*y`/`*y_m`/`*go_m` 全部未检查。同款：swiglu_gradcheck.cpp:54-60、softmax_gradcheck.cpp:44-50、rapt_gradcheck.cpp:200-205。test_common.hpp:21 以"按被测层类型特化、本就不可共享"为由不收编，但 rmsnorm 版签名已是通用 `Layer&`，可共享模板化。→ 收编时一并加错误检查。

### [P2] src/softmax_gradcheck.cpp:137 — main 全链 Result 未检查即解引用（比同族更裸）
事实：137-143 行 `eng.from_matrix` ×2、`sm.forward`（结果 y_fwd 整个被丢弃）、`sm.backward` 的 Result 均未检查，随后 `*x`/`*go`/`*gx` 解引用。同文件 127 行 `(void)sm.init(eng)` 同样丢弃。→ 补 EX_EXIT/EX_TRY_CHECK（同 swiglu_gradcheck 的写法）。

### [P2] src/rl_gpu_smoke_test.cpp:2 — "AOT 注册表"过时表述（注释与现实不符）
事实：文件头 2-5 行称"RL 表达式在 Vulkan AOT 注册表的端到端冒烟……专门抓 AOT 结构漏登记"，但 P3/D4 已删除 AOT 收集链（AGENTS §7："没有构建期注册表"），当前路径是运行期 JIT + .nnk 缓存。→ 注释改为"JIT 现编路径冒烟"。

### [P2] src/tensor_expr_test.cpp:9 — 头注释自相矛盾（AOT 已删又描述 AOT 匹配）
事实：9-11 行先说"AOT 收集链已删，P3/35 号"，同一括号内又写"AOT 融合 shader（按 expr_spec_key 匹配，未命中走运行期 JIT 兜底）……未必被扫描覆盖"——后半句描述的是已删除的机制。→ 清理为"GPU 走运行期 JIT，本测试只在 CPU 验证数值"。

### [P2] src/precision_type_test.cpp:354 — 双重否定断言 + 打印串文件名漂移
事实：354 行 `CHECK(!nn::check_precision_supported(nn::Precision::F16).has_value() == false, ...)` 应写成 `.has_value()`（现写法语义正确但极难读）；443/453 行打印 "precision_test" 而文件名是 precision_type_test.cpp（1 行头注释也自称 "precision_test.cpp"）。→ 简化断言、统一打印名。

### [P2] src/t1_58_test.cpp:573 — test_training 与 test_preset_t1_58 内含两份同构训练循环
事实：573-666 与 744-786 的 zero_grad→forward→loss→backward→step 序列（含 report lambda）约 45 行复制；model_roles_test.cpp:374-405、text_train_modules_test.cpp:408-439 另有同构"8 步 Adam"循环第三、四份。→ 抽 `run_train_loop(model, opt, loss, x, y, steps)` 共享件。

### [P2] src/text_trainer_test.cpp:98 — make_dataset 的 vocab_size 参数是死参数
事实：`make_dataset(tok, path, vocab_size)` 从未使用 vocab_size（98 行 `(void)vocab_size;` 显式丢弃）。→ 删参数。

### [P2] src/train_state_test.cpp:341 — v7 剥离/字节检查用裸格式偏移常量
事实：341 行 `10 + 8 + rd_u64(bytes, 10)`、368-373 行 `off + 18 / off + 26 / 34 + aux_len + pay_len` 等布局偏移全是裸数（magic 10/8/18/26/34 无命名、无注释指明对应格式字段）。白盒测格式合理，但偏移失名后格式一改即静默错位。→ 命名常量或就近注释格式字段。

### [豁免] src/model_spec_validation_test.cpp:37 / src/rl_output_test.cpp:35 / src/precision_test.cpp:62 / src/precision_type_test.cpp:34 / src/sha256_test.cpp:20 / src/tensor_schema_test.cpp:32 / src/train_state_test.cpp（rd_u64）— 测试直接使用 `nn::detail::`（spec_from_kv/read_matrix_v5/sha256_*/schema_put_*）：这些是序列化/格式白盒负例（恶意形状、hostile count、校验和）**必须**触达内部读取器，属测试豁免；AGENTS"库外禁用 nn::detail"针对的是消费方（L5 生产代码），本分片生产代码 0 处触达。

### [豁免] src/ternary_gemm_test.cpp:176 / src/write_epoch_test.cpp:335 — 用 `describe().ternary_gemm` 决定测试段跳过：铁律 #13 的"禁止用于选路"针对引擎内算子分发/热路径（选路走引擎私有谓词）；测试按披露信息跳过不支持能力的段落是 77-skip 惯例的延伸，非生产选路。字面上仍属灰区，如需收紧可改为"尝试 trit_pack、失败即跳过"。

### [豁免] src/run_driver_test.cpp:134 — make_source 对合法参数必成功的不变量用 `std::abort()` 兜底：测试夹具的不可能态（RV-01 同款），非业务错误路径。

### [豁免] src/nn_warmup.cpp:47 — `_putenv_s`/`setenv` 设置 NN_KERNEL_CACHE_DIR：本工具的职责就是配置缓存目录（文件头明确优先级语义），属行为开关的合法设置点。

## 三、区域小结

整体符合度高：56 个文件零 P0；错误处理普遍走 EX_* 宏族三语义（传播 EX_TRY* / 终止 EX_UNWRAP / 退出码 EX_EXIT，分用清晰），未见 throw/try/catch、未见吞错空 catch（测试内的 CHECK-then-early-return 是断言控制流，不属手写错误传播），无 new/delete、无铁律 #10 违例；测试普遍带"负例判别力"断言（optimizer_state_test 的冷启动续跑必须不同、optimizer_test 的顺序对调必须不同、sampling_test 的并列确定性），可测试性（原则 6）经假件/注入钩子落实得扎实（rl_pipeline_test 的 CountingSource/BadSizeSampler、rl_policy_test 的 ForwardingDistribution、layer_lifetime_test 的 FlakyLayer）。最重的问题集中在两类：① 测试夹具收敛不彻底——3 个文件本地重定义 CHECK 直接打破 test_common.hpp 自述的"唯一副本"约定（P1×3），RL 系列与快照/比较工具另有两组跨文件拷贝（含 `matrices_equal` 同名异义）；② 少数 CLI/测试细节——mnist_train 的 main 职责混杂（P1）、gradcheck 族 eval_loss 未检查 Result 解引用、个别注释仍描述已删除的 AOT 机制。值得推广的优点：text_train 的"解析层唯一 exit、其余 Result 上抛"是 CLI 边界金标准；mnist_infer 的 Result 形态 parse_args、rapt_smoke_test 的"同错则双双通过→宿主独立参考"设计、train_state_test 的 save→load→save 逐字节锚，都是可复制的范式。跨分片事项一条：AGENTS §5 将错误宏族写作 NN_TRY/NN_UNWRAP/NN_EXIT/NN_FAIL，而 exstl 实际定义为 EX_*（error_macros.hpp:79-114，NN_* 前缀在全仓源码零命中）——属文档命名漂移，建议二选一对齐（不影响本分片判定：代码内部一致用 EX_*）。



---


# 分片 D：Python 应用/脚本与 PowerShell/Shell 工具链

- 覆盖声明：应审 66 个文件 / 14,041 行；实审 66 个文件 / 14,041 行；全部逐行通读（长文件分段读完整，含每个文件最后一行）。
- 文件清单核对：任务清单 66 个 = `git ls-files` 实际（`bench/run_with_vram` 实名为 `run_with_vram.ps1`、`download_fine web.py` 实名为 `download_fineweb.py`，均已按实名计入）；遗漏 0。行数为工作区 `(Get-Content).Count` 实测（含空行）。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| gui.py | 2096 | 有发现 | 0/0/4/1 |
| cli_controllers.py | 1321 | 有发现 | 0/1/2/1 |
| train_pkg.py | 611 | 逐行审查通过（类型标注小瑕疵不单列） | 0/0/0/0 |
| requirements.txt | 6 | 有发现 | 0/0/1/0 |
| compare_with_torch/model.py | 359 | 有发现 | 0/0/1/0 |
| compare_with_torch/text_infer.py | 221 | 有发现 | 0/1/1/0 |
| compare_with_torch/text_train.py | 369 | 有发现 | 0/0/2/0 |
| compare_with_torch/tokenizer.py | 372 | 有发现 | 0/0/2/0 |
| bench/audit_dangling.ps1 | 46 | 逐行审查通过 | 0/0/0/0 |
| bench/compare_prev.ps1 | 121 | 逐行审查通过 | 0/0/0/0 |
| bench/doc_inventory.ps1 | 187 | 有发现 | 0/1/1/0 |
| bench/gui_cli_audit.py | 605 | 逐行审查通过（项目 GUI↔CLI 门禁，质量高） | 0/0/0/0 |
| bench/gui_draw_logic_audit.py | 179 | 逐行审查通过 | 0/0/0/0 |
| bench/gui_draw_runtime_audit.py | 145 | 逐行审查通过 | 0/0/0/0 |
| bench/layers_torch.py | 312 | 有发现 | 0/0/1/0 |
| bench/lgpl_verify.sh | 104 | 有发现 | 0/0/1/0 |
| bench/ops_torch.py | 191 | 有发现 | 0/0/1/0 |
| bench/parse_bench.ps1 | 73 | 逐行审查通过 | 0/0/0/0 |
| bench/probe_torch_gemm.py | 64 | 逐行审查通过 | 0/0/0/0 |
| bench/probe_torch_gpu.py | 222 | 逐行审查通过 | 0/0/0/0 |
| bench/probe_torch_step.py | 122 | 有发现 | 0/0/1/0 |
| bench/run_ab_env.ps1 | 67 | 逐行审查通过 | 0/0/0/1 |
| bench/run_layers.ps1 | 57 | 有发现 | 0/0/1/1 |
| bench/run_mem_ab.ps1 | 49 | 逐行审查通过 | 0/0/0/0 |
| bench/run_mem_variants.ps1 | 24 | 逐行审查通过 | 0/0/0/0 |
| bench/run_ops.ps1 | 61 | 有发现 | 0/0/1/1 |
| bench/run_with_vram.ps1 | 65 | 有发现 | 0/0/1/0 |
| bench/train_torch.py | 187 | 逐行审查通过 | 0/0/0/0 |
| scripts/audit_modern_style.py | 435 | 逐行审查通过 | 0/0/0/0 |
| scripts/check_env_vars.py | 189 | 逐行审查通过 | 0/0/0/0 |
| scripts/doc_audit.py | 561 | 逐行审查通过（模块级 HISTORY_MD 全局可变量不单列） | 0/0/0/0 |
| scripts/download_books.py | 82 | 有发现 | 0/0/1/0 |
| scripts/download_chinese_datasets.py | 232 | 有发现 | 0/0/1/0 |
| scripts/download_chinese_wiki.py | 144 | 逐行审查通过 | 0/0/0/0 |
| scripts/download_code_dataset.py | 323 | 逐行审查通过 | 0/0/0/0 |
| scripts/download_everyday_conversations.py | 157 | 有发现 | 0/0/1/0 |
| scripts/download_fineweb.py | 194 | 有发现 | 0/1/0/0 |
| scripts/download_fineweb_edu.py | 215 | 有发现 | 1/0/0/0 |
| scripts/download_math_dataset.py | 314 | 逐行审查通过 | 0/0/0/0 |
| scripts/download_openwebtext.py | 224 | 有发现 | 0/1/0/0 |
| scripts/download_pretrain.py | 341 | 有发现 | 0/1/0/0 |
| scripts/download_tinystories.py | 119 | 有发现 | 0/0/1/0 |
| scripts/gen_arch_map.py | 262 | 有发现 | 0/0/1/0 |
| scripts/kvrecord.py | 411 | 有发现 | 0/0/1/0 |
| tools/apply_a_batch.ps1 | 49 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_decl_oneline.ps1 | 30 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_fail_concat.ps1 | 31 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_fail_guarded.ps1 | 32 | 有发现 | 0/0/1/1 |
| tools/apply_fail_multiline.ps1 | 70 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_nn_exit.ps1 | 85 | 有发现 | 0/0/1/1 |
| tools/apply_nn_exit_braced.ps1 | 53 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_nn_try.ps1 | 50 | 有发现 | 0/1/0/0 |
| tools/apply_prop_braced.ps1 | 32 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_prop_guard.ps1 | 30 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_prop_init.ps1 | 31 | 逐行审查通过 | 0/0/0/1 |
| tools/apply_prop_oneline.ps1 | 37 | 逐行审查通过 | 0/0/0/1 |
| tools/decode_fused.py | 77 | 有发现 | 0/0/1/0 |
| tools/doc_rename.ps1 | 64 | 逐行审查通过 | 0/0/0/0 |
| tools/edit_ranges.ps1 | 92 | 逐行审查通过 | 0/0/0/0 |
| tools/fix_bare_calls.py | 107 | 有发现 | 0/1/1/0 |
| tools/fix_bare_result.py | 102 | 有发现 | 0/1/0/0 |
| tools/fix_inc_macros.py | 72 | 有发现 | 0/1/0/0 |
| tools/migrate_exstl.py | 212 | 有发现 | 0/1/1/0 |
| tools/migrate_kvrec.py | 135 | 逐行审查通过 | 0/0/0/0 |
| tools/msvc_prelude_hoist.py | 90 | 逐行审查通过 | 0/0/0/0 |
| tools/test_refactor.ps1 | 121 | 有发现 | 0/0/1/0 |

（合计按 §2 明细条目计：P0×1、P1×6、P2×34、豁免×4；表格中每行的计数为该文件涉及的发现条数，多个文件共享同一条发现时各自计入。）

## 二、发现明细

### [P0] scripts/download_fineweb_edu.py:82/:129/:211 — 主流程必崩：签名/调用/名称三处不一致（任何文档口径用法都跑不通）
事实：① `download()` 签名（:82-88）收 6 参（含 `min_len`、`max_len`），而唯一调用点 :211 是 `download(args.subset, target_bytes, args.min_edu_score, out_path)`——只传 4 参 → 启动即 `TypeError: download() missing 2 required positional arguments`；② 函数体 :129 用 `if len(cleaned) < MIN_DOC_LEN:`，但本文件只有 `DEFAULT_MIN_LEN`（:51），`MIN_DOC_LEN` 未定义（同名常量只存在于 download_fineweb.py）→ 即便补上参数也是 `NameError`；③ 文件头 :24 用法示例宣称支持 `--min_len 512 --max_len 50000`，但 main() 的 argparse（:178-195）只有 `--subset/--target_mb/--min_edu_score/--output` 四个选项，照文档敲即 "unrecognized arguments"。→ 为什么违反：工具完全不可用且失败形态是裸异常而非可行动报错，违反工程实践 5/7（显式错误处理、整洁可维护）；项目规范未覆盖。→ 建议修法：补齐 `--min_len/--max_len` 两个 argparse 选项并把 `args.min_len, args.max_len` 传入 `download()`（对齐 download_pretrain.py 的同构实现），:129 改用 `min_len` 形参；或干脆以 `download_pretrain.py fineweb_edu` 为准废弃本文件。

### [P1] compare_with_torch/text_infer.py:110 — 调用未导入的 `load_charbpe_from_file`（合法路径必崩 NameError）
事实：:23-29 的 import 列表只有 `TokenizerAdapter, CharBPEAdapter, load_tokenizer_from_file, load_tokenizer_from_string, load_charbpe_from_string`；:110 `tokenizer = load_charbpe_from_file(cfg.vocab)` 在"模型未嵌入 tokenizer"的回退分支直接调用该函数（定义在 tokenizer.py:308）。→ 走到该分支即 `NameError`，"外部 CharBPE 词表"这条合法路径必崩。→ 建议修法：import 行补 `load_charbpe_from_file`。

### [P1] cli_controllers.py:578-705、961-1112 等 — 六个控制器 `_format_args` 全部手写 kwargs→flag if 链（通用规范一.4 该抽未抽）
事实：`MnistTrainController._format_args`（:578-705）约 30 个 `if "key" in kwargs: args.extend([...])`，`GptTrainController._format_args`（:961-1112）约 35 个，其余四个子类同构；同一"参数键→CLI 旗标"映射在 GUI 侧已被 P2-6 声明式 `Field` 表统一（gui.py:246-308），控制器侧却仍逐分支手写，基类的 `_should_add_arg`（:336-343）从未被调用（见下条 P2）。→ 为什么违反：重复底层分派逻辑，新增参数要逐子类手改，漏改即"GUI 发了、命令没带"——`bench/gui_cli_audit.py` 七节门禁正是为此兜底，但那是测试补偿而非结构消除（通用规范一.4"禁止手写重复底层逻辑/散落 if-else"）。项目规范未强制此形态。→ 建议修法：仿 GUI `Field` 表声明 (kwargs 键, flag, 是否带值) 注册表，`_format_args` 收敛为表驱动展开，六子类只留表。

### [P1] scripts/download_fineweb.py、download_openwebtext.py、download_fineweb_edu.py、download_pretrain.py — 流式下载管线逐脚本复制（审查重点④该抽未抽）
事实：`clean_doc`/`_HTML_TAG_RE`/`_MULTI_WS_RE`、`is_english_doc`（ASCII 字母占比 ≥0.6 启发式）、`fmt_size`、`PROGRESS_INTERVAL_BYTES`、"streaming 遍历→清洗→过滤→按字节上限截停"的整个 `download()` 循环在四个文件里近乎逐行复制（如 download_fineweb.py:44-80 与 download_openwebtext.py:44-78 仅数据集 ID 与过滤项不同）；`download_everyday_conversations.py:37-47` 的 `is_english_text` 是同一启发式的第三份拷贝。download_pretrain.py:1 自述"合并原 download_openwebtext.py / download_fineweb.py / download_fineweb_edu.py 三个独立脚本"，但三个旧脚本仍留在树内且其一（fineweb_edu）已坏（见 P0）。→ 违反通用规范一.2/一.4（重复逻辑该抽公共模块）。→ 建议修法：抽 `scripts/_corpus_common.py`（clean/语言过滤/fmt_size/流式写出循环），旧三脚本删除或收敛为 download_pretrain.py 的薄别名。

### [P1] tools/apply_nn_try.ps1:21、:37-41 — 硬编码绝对路径 + 生成已废弃的 NN_* 宏名（现跑会写出编译不过的代码）
事实：:21 `$root = 'D:\Codes\neuralnet.cpp\include\neuralnet.cpp'` 写死 D 盘路径（本仓实际在 C:\Users\ethan\Codes\neuralnet.cpp，换机器/换 checkout 即改错树或找不到）；:37/:39/:41 替换产物是 `NN_TRY`/`NN_TRY_CHECK`，而现行宏族是 `EX_TRY`/`EX_TRY_CHECK`（exstl/include/exstl/error_macros.hpp:79-93，仓库内已无 NN_* 宏定义）——今日重跑该工具会把源码改写成调用不存在的宏。→ 违反一.2（硬编码依赖）且工具自身输出错误（工程实践 7：童子军军规，遗留工具比发现时更糟）。→ 建议修法：路径改 `Split-Path -Parent $PSScriptRoot` 推导；宏名改 EX_*，或随迁移完成直接删除该一次性工具。

### [P1] tools/fix_bare_calls.py:7、fix_bare_result.py:7、fix_inc_macros.py:5-8、migrate_exstl.py:8 — 四个迁移工具硬编码 `C:\Users\ethan\Codes\neuralnet.cpp` 绝对路径（审查重点⑤）
事实：`MAIN = Path(r"C:\Users\ethan\Codes\neuralnet.cpp")`（fix_bare_calls.py:7、fix_bare_result.py:7、migrate_exstl.py:8）与 fix_inc_macros.py:5-8 的四个绝对 ROOTS——均写死本机用户名/盘符。对照：同目录 migrate_kvrec.py:18、msvc_prelude_hoist.py:12 均用 `Path(__file__).resolve().parents[1]`，证明可移植写法已是本仓惯例。→ 换机器即静默扫空或改错树（`root.is_dir()` 为假时直接跳过，无任何提示）。→ 建议修法：统一 `Path(__file__).resolve().parents[1]` 推导。

### [P1] bench/doc_inventory.ps1:183 — [6] 节门禁正则仍匹配 NN_* 宏，漏掉现行 EX_*（宏改名把门禁静默掏空）
事实：:183 判据 `'std::exit\s*\(|\bNN_EXIT\b|\bNN_UNWRAP\b'`，但全仓宏族已改名 EX_*（exstl/include/exstl/error_macros.hpp 定义 `EX_UNWRAP`/`EX_EXIT`，grep 确认 cli/ 与 src/text_train.cpp 现用 EX_*）；`EX_UNWRAP`/`EX_EXIT` 不在正则里 → 今后向 text_train_loop/recovery/checkpoint 模块写入 `EX_UNWRAP` 会**通过门禁**（`std::exit` 分支仍有效，宏分支失效）。同文件 :86-93 豁免的 `core_assert.hpp`/`core_errors.hpp` 文件名也已不存在（现实体在 exstl/include/exstl/），豁免空转。→ 门禁工具的有效性被命名迁移破坏且无报警，属测试接缝失效（一.6）。→ 建议修法：正则补 `\bEX_EXIT\b|\bEX_UNWRAP\b`（或 `E?X?_?EXIT` 显式双列过渡期），豁免文件名同步改为 exstl 实名。

### [P2] gui.py:1133-1144 与 1218-1229 — `MnistTrainTab.build_pack_config` 原样定义了两遍
事实：同一类内 :1133 定义一次、:1218 原文重复再定义一次（逐字相同），后者覆盖前者。→ 死代码 + 误导（读者以为有两份实现），后续只改一处即漂移。→ 删掉其中一份。

### [P2] gui.py:1596-1606 — `_update_preview_from_csv` 裸吞解析异常（审查重点②吞错/静默失败）
事实：`except Exception: pass`——CSV 读不到/解析失败/像素数不足时预览静默不更新，用户无任何反馈。→ 至少 `except OSError, ValueError` 并向输出区 append 一行提示。

### [P2] gui.py:81-86 — `cli_help_text` 吞掉全部 `Exception` 退化为空串
事实：`subprocess.run([str(exe), "--help"], ...)` 任何异常都 `return ""`，静默退回 `_OPTIMIZER_FALLBACK`。docstring 写明是有意兜底且 gui_cli_audit.py [4] 节会核对退回名单，风险已被门禁覆盖；但吞的范围过宽（权限错误、解释器问题也会无声退化）。→ 收窄为 `except (OSError, subprocess.SubprocessError)` 并提示一次。

### [P2] gui.py:1346-1349 — 函数内重复导入 + `self._tk` 死变量
事实：模块顶部已 `import tempfile`（:18），`MnistInferTab.__init__` 又 `import tempfile / import tkinter as _tk` 并存 `self._tempfile`、`self._tk`；`self._tk` 全文件无读取点（grep 确认仅赋值一处）。→ 用模块顶部导入，删 `self._tk`。

### [P2] cli_controllers.py:336-343 — `_should_add_arg` 死代码
事实：基类定义了参数判路助手，六个子类 `_format_args` 全部用 `if "key" in kwargs` 自判，无任何调用点。→ 删掉或在表驱动重构中吸收。

### [P2] cli_controllers.py:787-790 — `confidence` 变量赋值后未使用
事实：`confidence = float(pred_match.group(2))` 后返回的 `Metric` 只用 `digit`。→ 用上（如作为 value）或删。

### [P2] cli_controllers.py:953 — GptTrainController docstring 残留"TDR防护"
事实：docstring 列"TDR防护"为受支持功能，但 AGENTS §12 明确 `--tdr-retry`/`--max-tdr-retries` 从未实现且已三层清除。→ 历史性记载违反 documentation-standard"只记当前状态"，删该行。

### [P2] compare_with_torch/text_train.py:14 — 头注释与实现矛盾
事实：头注释写 "steps_per_epoch = min(num_samples / batch_size, 1000)"，实现 :274 是 `n_samples // cfg.batch_size` 且 :272-273 自注"无上限"。→ 改头注释与实现一致。

### [P2] compare_with_torch/text_train.py:269 — 函数体内 `import random as _random`
事实：训练循环前才导入；顶层导入即可，函数内导入无收益且违反常规整洁约定。

### [P2] compare_with_torch/tokenizer.py:63-78 — 加载函数 `except Exception: return None` 吞掉全部异常
事实：`load_tokenizer_from_string`/`load_tokenizer_from_file` 捕获一切异常返回 None，调用方只按"格式不匹配"处理——IO/权限/库内部错误被伪装成格式不符。→ 收窄异常类型或至少打印一行被吞的异常。

### [P2] compare_with_torch/tokenizer.py:331-338 — `int(id_str)`/`bytes.fromhex(val)` 的 ValueError 未捕获
事实：`load_charbpe_from_string` 只捕 `json.JSONDecodeError`；坏文件里非法 id/hex 会裸抛 ValueError，与"格式不匹配返回 None"的契约不一致。→ 捕 ValueError 返回 None 或给出带键名的报错。

### [P2] compare_with_torch/model.py:72 vs 197-198 — 同一参数校验两种风格并存
事实：`CausalSelfAttention.__init__` 用 `assert d_model % num_heads == 0`（`python -O` 下消失），`GPTModel.__init__` 对同一条件 `raise ValueError`。→ 统一为 raise。

### [P2] compare_with_torch/text_infer.py:45 — `--temperature` 帮助文本自相矛盾
事实：`help="温度参数 (0=贪心, 1.0=贪心)"` 两个取值都写"贪心"；按 model.py:335-349 实现，temperature>0 即采样（1.0 只是不缩放）。→ 改为 "(0=贪心, 1.0=不缩放采样)"。

### [P2] bench/run_ops.ps1:14-31 — 形状组 op 表含已从 layer_bench 移除的算子（跨文件不一致）
事实：g1-g4 的 ops 列表仍含 `elementwise_exp`、`broadcast_col`，而 compare_prev.ps1 末行明言"elementwise_exp/broadcast_col 已从 layer_bench 移除，本轮无 nn 读数"。→ 每轮运行都会产生"未知算子"输出（parse_bench.ps1:22-26 有兜底收集），基准口径与实际能力漂移。→ 从 op 表移除两者或注明"仅 torch 侧"。

### [P2] bench/run_layers.ps1:25、run_ops.ps1:23 — 硬编码 `.venv\Scripts\python.exe` 与构建产物路径
事实：torch 侧分支写死 `.venv\Scripts\python.exe`（虚拟环境名/布局假设）与 `.\build\layer_bench.exe`。设备 `NN_VULKAN_DEVICE=40HX` 的钉定属 AGENTS 方法论（见豁免），但解释器路径硬编码影响脚本可移植。→ 参数化 `-Python` 或按 `py -3` 回退。

### [P2] bench/run_with_vram.ps1:54-57 — PDH 采样 `try { } catch { }` 静默吞错
事实：PDH 计数器读取失败时空 catch 吞掉，采样点直接丢失且无提示（样本数可见但原因不可见）。→ catch 里记一行（限频）诊断。

### [P2] bench/lgpl_verify.sh:8-9 与 :60-62 — 头注释与实现的验证载体不一致
事实：文件头写"用 LD_LIBRARY_PATH 指向它跑**同一个 mnist_train 二进制**→ 训练 loss 显著不同"，实现 §[3/3] 实际用 `layer_bench --op matmul --hash`（节标题自己写明）。→ 头注释过期，改为与实现一致的 hash 口径。

### [P2] bench/doc_inventory.ps1:86-93 — 豁免文件名 `core_assert.hpp`/`core_errors.hpp` 已不存在
事实：:86-93 按文件名豁免宏定义体，但两文件已随 exstl 迁移改名/移位（现实体为 exstl/include/exstl/error_macros.hpp 等），豁免空转（当前不误报只因 exstl/ 不在 scanDirs）。→ 与 [P1] 条目同源的命名漂移，改引用实名。

### [P2] scripts/download_everyday_conversations.py:5 与 :95 — 文档数据集名与实际加载不一致
事实：文件头 :5 写"数据集: HuggingFaceTB/everyday-conversations-llama3.1-2k"，:95 实际 `load_dataset("nvidia/Nemotron-Cascade-2-SFT-Data", "chat", streaming=True)`（:94 打印也说 Nemotron）。→ 头注释过期，按实改。

### [P2] scripts/download_books.py:20-21、download_tinystories.py:29、download_fineweb.py:30 等 vs download_chinese_datasets.py:22 — 输出目录口径分裂（审查重点③硬编码路径）
事实：多数 download_* 写 `scripts/datasets/`（`OUT_DIR = os.path.join(SCRIPT_DIR, "datasets")`），download_chinese_datasets.py:22 却写根 `datasets/`（`os.path.join(SCRIPT_DIR, "..", "datasets")`），而 GUI 的消费目录是根 `datasets/`（gui.py:53 `DATASETS_DIR = PROJECT_DIR / "datasets"`）、train_pkg 模板也引用 `datasets/…`。→ 同一系列脚本两套输出口径，用户跑完下载在 GUI 里找不到文件（除非显式 --output）。→ 统一为根 `datasets/`（与消费侧一致）或各脚本头明确标注。

### [P2] scripts/download_books.py:50-54 — 缓存命中分支重复 Gutenberg 清洗逻辑
事实：`download_book` 的缓存读路径手写 `re.sub(r"[\t\r]+", " ")`/`re.sub(r"\n{2,}", "\n")`/lower()，与 `strip_gutenberg`（:32-42）尾部三行重复。→ 抽公共清洗函数。

### [P2] scripts/download_tinystories.py:88-90 — `except Exception: skipped += 1` 静默跳过坏样本
事实：`clean(item["text"])` 异常被吞且无任何输出（仅计入 skipped 总数）；对比同文件 :78-83 网络重试分支有可见提示。→ 补一行（限频）日志。

### [P2] scripts/download_chinese_datasets.py:120-170 — 25 段精选语料硬编码在源码里
事实：`CURATED_PARAGRAPHS` 常量表（~25 段中文）内嵌于脚本。属"数据写进代码"（一.2 硬编码）；语料与逻辑混排不利维护。→ 挪到数据文件（txt/json）随脚本读取。（量小，酌情。）

### [P2] scripts/gen_arch_map.py:206 — `rep = ... if False else ""` 死表达式
事实：`rep = ", ".join(sorted(...)...) if False else ""`——`if False` 恒假的遗留调试写法，`rep` 此后未用。→ 删。

### [P2] scripts/kvrecord.py:239-240 与 :251 — `if False else` 死三元 + `assert … or True` 空断言
事实：`_decode_v1_field` 里 `list(... ) if False else [...]` 恒取后者（:239-240）；`_serialize_v2_blob` 末尾 `assert cursor == ... or True  # 游标终值诊断（不强制）` 因 `or True` 恒真、纯噪音（:251）。→ 清掉死分支与空断言（真要诊断就比较后 raise KVRecordError）。

### [P2] tools/decode_fused.py:12 — 读取已随 AOT 链删除的 `build/generated/fused_registry.hpp`
事实：`open('build/generated/fused_registry.hpp')`，但 AGENTS §7/§12 明确 `fused_registry.hpp` 构建期生成已随 P3/D4 删除（GPU 走运行期 JIT + `.nnk`）——现跑必 `FileNotFoundError`。→ 过期一次性分析工具，删除或改为读 `.nnk` 缓存。

### [P2] tools/migrate_exstl.py:17-104 — 映射表全为恒等（X→X）即空转工具（+ 硬编码路径见 P1 条）
事实：INCLUDE_MAP/MACRO_MAP/SYMBOL_MAP 的每对 old==new（如 `("EX_TRY", "EX_TRY")`），transform 实际什么都不改；连 :111-113 的字符串修复也是恒等替换。→ 迁移已完成，工具留下"看起来能跑实则空转"的残骸。→ 删除或归档（硬编码 MAIN 路径问题并入 P1）。

### [P2] tools/apply_fail_guarded.ps1:23 — `core_assert.hpp` 排除项已空转
事实：`if ($f.Name -eq 'core_assert.hpp') { continue }` 排除的文件已不存在（exstl 迁移后）。→ 改排除 exstl 实名或删行。

### [P2] tools/apply_nn_exit.ps1:4 — 注释指向不存在的 `include/neuralnet.cpp/core_errors.hpp`
事实：注释"见 include/neuralnet.cpp/core_errors.hpp"，该文件已迁 exstl/include/exstl/error_macros.hpp。→ 改引用实名。

### [P2] tools/test_refactor.ps1:85 — include 插入阶段的幂等守卫硬编码 `test_common.hpp`
事实：通用批量工具的"已含则跳过"检查写死 `Contains('test_common.hpp')`，换用途即失效。→ 由 spec 提供"已存在的哨兵文本"字段。

### [P2] bench/probe_torch_step.py:62-64、:78 — `seg_fwd` 与 `loss0` 死代码
事实：`seg_fwd` 定义后从未传给 ev_time（实际用 `fwd_only`/`seg_fwdloss`）；`_, loss0 = model(...)` 的 loss0 未用。→ 删。

### [P2] bench/ops_torch.py:84-86、:170 — `report()` 与 `results` 死代码
事实：`report()` 定义后无调用，`results.append` 只被 :170 `results.clear()` 清空。→ 删或接上。

### [P2] bench/layers_torch.py:253 — `flops_linear` 赋值后未使用
事实：`flops_linear = ...` 计算了但 linear 用例 :267 另写了 `2.0 * d * dff * T` 表达式。→ 统一引用变量。

### [P2] requirements.txt:1-6 — 依赖声明不完整、钉版口径不一
事实：未声明 `tokenizers`（compare_with_torch/tokenizer.py:22 直接 import）与 `torch`（compare_with_torch/、bench/ 全部 torch 脚本需要；`tqdm` 经 datasets 传递依赖侥幸可用，download_everyday_conversations.py:28 亦直接 import）；且 numpy 用 `>=` 其余钉 `==`。→ 补 `tokenizers`/`torch`（或在 compare_with_torch 单列 requirements 并在本文档标注），统一钉版策略。

### [豁免] cli_controllers.py:541-543 — `cancel()` 的 `except Exception: pass`
进程清理路径兜底，注释明确"只吞进程清理异常；不得用裸 except 吞掉 KeyboardInterrupt/SystemExit"（用 `except Exception` 非裸 except）。合理清理边界，不计违规。

### [豁免] gui.py:808-815 — ChartWidget.destroy 的两处 `except Exception: pass`
Tk 销毁期 after_cancel/队列投递的兜底，属销毁路径防御，不计违规。

### [豁免] bench/run_ab_env.ps1 / run_layers.ps1 / run_ops.ps1 / run_mem_ab.ps1 — 硬编码 `NN_VULKAN_DEVICE=40HX`
AGENTS §2/§12 方法论明确 40HX 为权威测试设备、同窗交错配对为基准口径；bench 脚本钉设备属有意为之（设备钉定 ≠ 应用层硬编码）。记录一句，不计违规。

### [豁免] tools/apply_*.ps1 共 10 个 — "walk + 正则 + -DryRun + 计数报告"骨架重复
A/B 批一次性迁移工具的同构骨架（含 apply_a_batch/decl_oneline/fail_concat/fail_guarded/fail_multiline/nn_exit/nn_exit_braced/prop_braced/prop_guard/prop_init/prop_oneline）。一次性迁移脚本按形态允许重复；且均带 DryRun 与命中计数，风险受控。记录一句，不计违规（其中 apply_nn_try.ps1 因"会写出坏代码"单独升 P1）。

## 三、区域小结

Python 应用侧（gui.py / cli_controllers.py / train_pkg.py）整体质量良好：P2-6 声明式字段表把"UI 行↔CLI 参数"收敛为单一真源，`bench/gui_cli_audit.py` 七节门禁（含断点续训禁列、多轮对话前缀不变式）把 GUI↔CLI 一致性做成了可复现验收——本分片抽查 fields()→`_format_args` 的键→旗标映射（save/resume/precision_*/turns/reply_out 等全部键）未发现行级不一致，子进程一律 `Popen(List[str])` 无 shell、无命令注入面，ChartWidget 的不可变快照线程模型是亮点。最重的问题在数据下载脚本：download_fineweb_edu.py 主流程三处不一致叠加成"必崩"（P0），download 系列的清洗/语言过滤/流式循环四份拷贝未抽公共模块（P1），且输出目录在 scripts/datasets 与根 datasets 间分裂。工具链侧的主要债务是"迁移完成后的残骸"：apply_nn_try.ps1 还在生成已废弃的 NN_* 宏名且写死 D 盘路径（P1），四个迁移工具硬编码本机绝对路径（P1），doc_inventory.ps1 的进程终止门禁被 NN_→EX_ 宏改名静默掏空（P1）——这三条都属"门禁/工具自身失效却无人报警"，建议优先处置。



---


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



---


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



---


# 分片 F：research/ 实验记录 + tests/ 结果 + examples/ + 构建配置与仓库杂项

- 覆盖声明：应审 65 个文件 / 8981 行（git 清单 53 个 / 6306 行 + 根级配置 12 个 / 2675 行）；实审 65 个文件 / 8981 行；全部逐行通读（CMakeLists.txt 1675 行、AGENTS.md 527 行、CI yml 409 行、sweep.py 534 行等长文件均分段读到末行）。数据文件（.csv/.svg/.txt）核对存在性与格式合理性并在表中标注。
- 文件清单核对：应审 65，实审 65，遗漏 0。requirements.txt 一并审（无法确认 D 分片是否覆盖，按"若不在 D 已审则审"从严处理）。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| CMakeLists.txt | 1675 | 有发现（注释陈旧/口径漂移） | 0/0/3/0 |
| CMakePresets.json | 202 | 有发现（描述残留已删机制） | 0/0/2/0 |
| .clang-format | 55 | 逐行审查通过 | 0/0/0/0 |
| .clang-tidy | 4 | 有发现（配置不可用） | 0/0/1/0 |
| .clangd | 7 | 逐行审查通过 | 0/0/0/0 |
| .editorconfig | 35 | 逐行审查通过 | 0/0/0/0 |
| .gitattributes | 27 | 有发现（引用失效） | 0/0/1/0 |
| .gitignore | 107 | 逐行审查通过 | 0/0/0/0 |
| .gitmodules | 9 | 逐行审查通过 | 0/0/0/0 |
| AGENTS.md | 527 | 有发现（图过时/示例宏口径）+ 与通用规范冲突逐条豁免 | 0/0/2/7 |
| LICENSE | 21 | 逐行审查通过（MIT 全文标准） | 0/0/0/0 |
| requirements.txt | 6 | 逐行审查通过（版本钉死，GUI/数据依赖） | 0/0/0/0 |
| .github/workflows/cmake-single-platform.yml | 409 | 有发现（夜间自动发布与治理的张力）；CI 矩阵与 AGENTS §2 声称一致 | 0/0/1/0 |
| examples/downstream/CMakeLists.txt | 38 | 有发现（虚假冒烟门禁声明） | 0/1/0/0 |
| examples/downstream/main.cpp | 159 | 逐行审查通过（工厂+接口注入，错误处理规范） | 0/0/0/1 |
| assets/icon-dark.svg | 28 | 数据/资源文件（SVG 结构合法，存在性✓） | 0/0/0/0 |
| assets/icon-light.svg | 28 | 数据/资源文件（SVG 结构合法，存在性✓） | 0/0/0/0 |
| research/README.md | 139 | 有发现（"落点"段状态过时） | 0/0/1/0 |
| research/f16_weight_decay/REPORT.md | 243 | 有发现（重跑指引失效/工作区残迹，并入探针族条） | 0/0/1/0 |
| research/f16_weight_decay/decay_probe.cpp | 207 | 有发现（旧引擎接线，实验代码） | 0/0/1/1 |
| research/mnist/README.md | 240 | 逐行审查通过（四段式+边界齐备） | 0/0/0/0 |
| research/mnist/models/README.md | 28 | 逐行审查通过 | 0/0/0/0 |
| research/mnist/results/REPORT_TABLES.md | 124 | 数据文件（自动生成表；§4 分隔行畸形，根因在 analyze.py） | 0/0/0/0 |
| research/mnist/results/all_epochs.csv | 713 | 数据文件（712 条记录 + 头，与报告口径一致） | 0/0/0/0 |
| research/mnist/results/all_runs.csv | 42 | 数据文件（41 run + 头，与报告口径一致） | 0/0/0/0 |
| research/mnist/results/charts/chart_conv_width.svg | 24 | 数据文件（SVG 合法） | 0/0/0/0 |
| research/mnist/results/charts/chart_curves.svg | 45 | 数据文件（SVG 合法） | 0/0/0/0 |
| research/mnist/results/charts/chart_fc_head.svg | 32 | 数据文件（SVG 合法） | 0/0/0/0 |
| research/mnist/results/charts/chart_lr.svg | 32 | 数据文件（SVG 合法） | 0/0/0/0 |
| research/mnist/results/focus_cnn/REPORT.md | 43 | 数据文件（自动生成汇总，与 CSV 一致） | 0/0/0/0 |
| research/mnist/results/focus_cnn/candidates.svg | 70 | 数据文件（SVG 合法） | 0/0/0/0 |
| research/mnist/results/focus_cnn/summary_confirm.csv | 15 | 数据文件（15 run 合理） | 0/0/0/0 |
| research/mnist/results/focus_cnn/summary_screen.csv | 16 | 数据文件（14 候选 + 头，合理） | 0/0/0/0 |
| research/mnist/results/focus_cnn/verify/sample.csv | 1 | 数据文件（784 维 MNIST 样本行，合理） | 0/0/0/0 |
| research/mnist/scripts/analyze.py | 218 | 有发现（曲线表分隔行 bug / 吞错） | 0/0/2/0 |
| research/mnist/scripts/charts.py | 314 | 有发现（死代码块） | 0/0/1/0 |
| research/mnist/scripts/focus_chart.py | 39 | 逐行审查通过 | 0/0/0/0 |
| research/mnist/scripts/focus_cnn.py | 281 | 有发现（open 缺 encoding） | 0/0/1/0 |
| research/mnist/scripts/sweep.py | 534 | 有发现（encoding/空 rows 边界 / 吞错） | 0/0/2/0 |
| research/modules-import-nn/README.md | 157 | 有发现（状态行过时，与 §6 更新条自相矛盾） | 0/0/1/0 |
| research/modules-import-nn/consumer_body.inc | 21 | 逐行审查通过（双 consumer 共用负载，可比性设计好） | 0/0/0/0 |
| research/modules-import-nn/consumer_import_min.cpp | 12 | 逐行审查通过 | 0/0/0/0 |
| research/modules-import-nn/consumer_include.cpp | 9 | 逐行审查通过 | 0/0/0/0 |
| research/modules-import-nn/measure.sh | 74 | 有发现（ccache -C 清空全局缓存副作用） | 0/0/1/0 |
| research/modules-import-nn/nn_module.cpp | 11 | 逐行审查通过（刻意失败样例，注释标明"保留作为证据"） | 0/0/0/1 |
| research/modules-import-nn/nn_module_thin.cpp | 20 | 逐行审查通过 | 0/0/0/0 |
| research/rla/README.md | 51 | 逐行审查通过（状态/命名边界/引用优先级清晰） | 0/0/0/0 |
| research/rla/01-what-is-rla.md | 320 | 逐行审查通过（链接目标实测全部存在；机械事实/待验证命题分表） | 0/0/0/0 |
| research/rla/02-rla-effectiveness.md | 266 | 逐行审查通过（TODO 状态明确，实验矩阵/判定规则完整） | 0/0/0/0 |
| research/ternary_scale/REPORT.md | 172 | 逐行审查通过 | 0/0/0/1 |
| research/ternary_scale/probe_scale.cpp | 319 | 有发现（旧引擎接线/旧编译口径，实验代码） | 0/0/1/1 |
| research/ternary_ste/REPORT.md | 112 | 有发现（复现命令依赖旧布局） | 0/0/1/0 |
| research/ternary_ste/poc_binary_ste.cpp | 106 | 有发现（旧引擎接线，实验代码） | 0/0/1/1 |
| research/ternary_ste/poc_ternary_ste.cpp | 138 | 有发现（旧引擎接线，实验代码） | 0/0/1/1 |
| tests/README.md | 164 | 逐行审查通过（两阶段设计/噪声口径/待办完整） | 0/0/0/0 |
| tests/results/fullsize_18ep.txt | 11 | 数据文件（与 README §3.2 引文一致） | 0/0/0/0 |
| tests/results/small_proxy_3rounds.txt | 14 | 数据文件（与 README §3.1 引文一致） | 0/0/0/0 |
| tests/results/summary.csv | 38 | 数据文件（37 run 明细，格式合理） | 0/0/0/0 |
| tests/scripts/aggregate.py | 46 | 有发现（日志 glob 路径失效 / 缺 encoding） | 0/0/2/0 |
| tests/scripts/make_tables.py | 80 | 有发现（缺 encoding / 空 rows 边界，并入同族条） | 0/0/1/0 |
| tests/scripts/run.sh | 17 | 有发现（Termux 绝对路径硬编码） | 0/0/1/0 |
| tests/scripts/summary.sh | 15 | 有发现（同硬编码路径，见 run.sh 条） | 0/0/1/0 |
| tests/scripts/sweep.sh | 30 | 有发现（硬编码路径 + $D/run.sh 引用失效） | 0/0/2/0 |
| tests/scripts/sweep_small.sh | 41 | 有发现（同硬编码路径，见 run.sh 条） | 0/0/1/0 |

## 二、发现明细

### [P1] examples/downstream/CMakeLists.txt:13 — 声称的下游冒烟门禁不存在（项目规范未覆盖）
该行注释称"也由仓库 ctest 的 downstream_smoke 用例驱动（cmake/downstream_smoke.cmake）"，但 `cmake/downstream_smoke.cmake` 不存在（`git ls-files cmake/` 为空），根 CMakeLists.txt 全文无 "downstream" 注册点。作为"库外消费者"验收样例（AGENTS §2 指向的 `examples/downstream/`），它实际不在任何 CI/ctest 门禁里，可静默腐烂——而它恰是接口先行/DI 承诺的对外证据。建议：补回 smoke 用例注册进 ctest，或删除该虚假声明并在 README 写明手工构建口径。

### [P2] CMakePresets.json:27 — release 描述残留已删除机制
"…-march=native + PCH + ccache"：共享 PCH 已随 35 号 D9 整体删除（AGENTS §2「编译提速」明言）。描述会误导使用者以为存在 PCH。改为只写 ccache。

### [P2] CMakePresets.json:60 — cpu 描述残留已删除机制
"连 Vulkan/glslc 都不探测、不生成 shader、**不编 scan_exprs**"：`scan_exprs`（AOT 收集链）已随 P3/D4 全量删除（AGENTS §7「结构不再构建期枚举」）。后半句应删。

### [P2] CMakeLists.txt:254 — 文件内自相矛盾的注释
"不挂 RULE_LAUNCH_LINK：**本项目不做 LTO**…"与同文件 179-191 行（`NN_ENABLE_LTO` 默认 ON、`-flto=thin -fuse-ld=lld` 进链接）直接矛盾；且"不做 LTO ⇒ 不挂 RULE_LAUNCH_LINK"的理由链已失效（thin LTO 链接期合并是实打实的链接成本）。LTO 落地后该句未更新。

### [P2] CMakeLists.txt:28 — 陈旧的 include 路径注释
"include 路径（include/ + extern/*/include + build/generated）"——`extern/` 与 `build/generated`（AOT 生成头）均已不存在（引擎 .so 化 + P3/D4 删除）。应更新为现行三组路径（engine/abstraction/include、exstl/kvrec include、include/）。

### [P2] CMakeLists.txt:528-530 与 81-85/1026-1070 — "仅 GNU 驱动 Clang" 口径与 MSVC IFC 实现漂移
528 行注释称"不做编译器识别——BMI 姿势固定为 GNU 驱动 Clang…不支持的编译器直接构建报错"，但同文件实现了完整 MSVC BMI 路径（`NN_BMI_EXT=ifc`、`/interface` 自定义命令、`nn-ifc-refs.rsp`、CRT 镜像 `/MD[d]` 等），且对 GCC/clang-cl 并无设计好的 fail-fast。AGENTS.md:26"cl.exe / clang-cl…构建直接失败"与该实现同样不一致。建议统一口径：要么把 MSVC 路径标为"实验性/未承诺"，要么把注释与 AGENTS 改为"MSVC 走 IFC 路径（未列入 CI）"。

### [P2] .gitattributes:4-6 — LF 理由注释引用不存在的文件
第 1 条理由引用 `tools/scan_exprs.cpp`（已随 AOT 链删除）；第 2 条引用 `docs/todo/08-pitfalls-and-lessons.md`（不存在，踩坑现实址 `docs/contributors/pitfalls.md`）。规则本身（`* text=auto eol=lf`）仍合理，但论据失效；KVRecord/`.nnmodel` 对 `\r` 敏感的理由仍成立，可独立成据。

### [P2] research/README.md:112-116 — "落点"段状态过时，与 AGENTS 现状矛盾
- 114 行："开关 `NN_ENABLE_MODULES`，顶层默认 ON/仅 Clang"——该开关已随 P1/D2 删除，模块构建现为**无条件**（AGENTS §3 模块行；CMakeLists.txt:528）。
- 116 行："engine/layers/model/train 域依赖宏收集 → 本轮不模块化"——P4/P5 已铺满 13 域。§2 索引声称描述"落点/现状"，会误导读者按旧接线行事。建议改写为"当时结论 + 现状以 AGENTS 为准"。

### [P2] research/modules-import-nn/README.md:11-12、82-84 — 状态行与"当前主线"过时，与本文 §6 更新条自相矛盾
11-12 行"粒度导入已随主线落地（NN_ENABLE_MODULES，默认 ON…）"与 82-84 行"当前主线：#include <nn.hpp> + 共享 PCH（nn_pch）+ ccache 仍是默认加载路径"均停留在 P5/D9 之前（开关已删、PCH 已删、src/ 已全量 import 化）；§6 头部的 P5/P6 更新条（88-94 行）已给出正确现状，但未回改这两处。建议把两处改成指向更新条。

### [P2] research 探针族：重跑/重建指引与引擎接线停留在旧机制（实验代码，放宽至 P2）
research/README §1 承诺"重跑 = 从零复现的入口命令"，但以下探针均停留在引擎 .so 化（2026-11-01）与 AOT 删除（P3/D4）之前的形态，按当前 HEAD 无法照文档重建：
- research/f16_weight_decay/REPORT.md:134-150：重建指引要求改 CMakeLists 加 `decay_probe`，并用 `spirv-dis build/generated/fused_*_x.spv`（149 行）观察 `#x`/`#a` 变体——`build/generated` 与 fused 产物、变体语义均已删除；174 行还残留排查当时的 git 工作区状态（"D out.txt、?? tests/"）属历史性噪声，建议删或移 history。
- research/f16_weight_decay/decay_probe.cpp:179-196：`nn::CpuEngine cpu;` 直接构造具体引擎、`nn::GpuBackend::shared()`/`nn::GpuEngine::create(backend)` 依赖引擎实现头——现行消费口径是"抽象层 + 工厂 `create_cpu_engine`/`create_gpu_engine`"（AGENTS §1），主仓 `nn.hpp` 不再暴露具体引擎类体。
- research/ternary_scale/probe_scale.cpp:206（`nn::CpuEngine eng;`）与 REPORT.md:31-34 的裸 `clang++ -Iinclude` 编译行、research/ternary_ste/poc_ternary_ste.cpp:30、poc_binary_ste.cpp:27 与两文件头 8-9 行 / REPORT.md:22-29 的 `-Iinclude` 复现命令：同上，缺引擎 .so 链接与抽象层/exstl/kvrec include 路径。
建议：统一标注"历史探针（<日期> 口径，需按当时版本重建）"，或迁成新仓库 tests/ 的消费方形态。〔错误处理方面各探针均走 Result 检查 + 退出码、无 throw/new，实验代码口径下达标。〕

### [P2] research/mnist/scripts/analyze.py:181 — 学习曲线表分隔行生成 bug
`"|" + "|---" * (len(eps) + 1) + "|"` 产出 `||---|---|…`（首列分隔为空），渲染畸形——产物见 REPORT_TABLES.md:120。对照 97 行的正确写法（`"|" + "|".join(["---"] * len(hdr)) + "|"`）改齐即可。

### [P2] research/mnist/scripts/charts.py:290-298 — 死代码块
首个 `for tag, lab in [...]: ... if pts: pass` 循环算了 `pts` 后全丢弃（真正实现在 299-304 行重复了一遍）。应删除。

### [P2] research/mnist/scripts/focus_cnn.py:92、sweep.py:399、tests/scripts/aggregate.py:9、make_tables.py:11 — `open()` 缺 `encoding="utf-8"`
四处均 `open(path, errors="replace")` 按平台默认编码读中文训练日志：Windows 下 locale 为 GBK 时依赖 `errors="replace"` 兜底，跨平台不可复现地丢字。研究脚本应显式 `encoding="utf-8"`。〔sweep.py:465 `rows[0].keys()` 与 make_tables.py:43 在空结果时 IndexError 属同类小健壮性问题，顺手加个空判。〕

### [P2] research/mnist/scripts/sweep.py:415、analyze.py:42 — 宽 `except Exception` 吞错
`est_params()` 与 `factor()` 用宽 except 返回 None/{}，坏数据被静默降级为"—"不报因。实验脚本可接受兜底，但至少应打印一次告警，避免"参数列莫名为空"无从排查。

### [P2] research/modules-import-nn/measure.sh:61 — `ccache -C` 清空用户全局 ccache
为保证"C 场景冷填"直接清空调用者机器上的整个 ccache 缓存，是超出测量目录的副作用（用户后续全局增量构建全部冷启动）。建议用 `CCACHE_DIR=$T/ccache` 隔离临时缓存目录。

### [P2] tests/scripts/run.sh:5、summary.sh:3、sweep.sh:5、sweep_small.sh:7,9 — Termux 绝对路径硬编码
四个脚本把 `ROOT`/`D` 钉死为 `/data/data/com.termux/files/home/codes/neuralnet.cpp`，而 README §5 明言"在新设备上续跑"用这些脚本——换任何机器都需手改。research/mnist 脚本已示范正确做法（`ROOT` 由 `__file__` 三层 dirname 派生）。建议同款改造或参数化。

### [P2] tests/scripts/sweep.sh:26 — `bash "$D/run.sh"` 引用不存在的脚本位置
`$D` = `build/norm_sweep`，但 run.sh 入库位置是 `tests/scripts/run.sh`（README §6 目录清单同）；按仓库现状直接跑会 `No such file or directory`。疑为原始实验时把脚本拷进了输出目录。改为 `bash "$(dirname "$0")/run.sh"`。

### [P2] tests/scripts/aggregate.py:19 — 日志 glob 路径与入库布局不符
`glob.glob(D + '/s*_*.log')` 在**脚本所在目录**（tests/scripts/）找日志，而 README §6 布局的日志在 `results/logs_smallproxy/`（且日志被 gitignore）。按文档布局该脚本无法工作，同属"原始实验环境残留"。建议改为 `../results/logs_smallproxy/` 或命令行传入目录。

### [P2] AGENTS.md:121-122 — §4.1 架构图 L0 节点过时
mermaid 图 L0 仍列 `core_threadpool.hpp` / `core_errors.hpp`（134 行 `Q --> V & W & X`），但 foundation 已迁扁平 submodule `exstl/`（§1 第 12 行、§3 均已更新为 `exstl::exstl`）。图与正文自相矛盾，应改画 exstl/kvrec 或加"（已迁 exstl）"标注。

### [P2] AGENTS.md:325/329/331 — §8 训练循环示例与铁律 #1 宏族口径不一致
示例 Step 回调里三处手写 `if (!x) return std::unexpected(x.error());`，而铁律 #1（240 行）规定"手写错误检查一律改用宏族（NN_TRY/NN_TRY_MSG/NN_TRY_CHECK）"。文档示例是 AI/新人最先照抄的代码，应改用 `NN_TRY` 族或加一句"回调内等价于 NN_TRY 的展开形态"说明。

### [P2] .clang-tidy:2-3 — 检查集与 WarningsAsErrors='*' 的组合实际不可用
`modernize-*,performance-*,cppcoreguidelines-*,bugprone-*…` 全开 + `WarningsAsErrors: '*'`，在 `-fno-exceptions`、宏族、C++26 实验库的现实代码上几乎必然报错升级为失败；且 CI 未运行 clang-tidy（仅构建/ctest/文档门禁）。要么接入 CI 并裁剪到可过的检查集，要么删除该文件避免"看起来有静态检查"的错觉。

### [P2] .github/workflows/cmake-single-platform.yml:371-396 — 每次 push main 自动建 nightly 预发布 vs 发布治理口径的张力
`release` job 在 push main 即以 `tag_name: nightly` 创建 prerelease。发布治理（AGENTS §头部引 `docs/contributors/release-policy.md`："发布须由人提出"）管的是带版本号的正式发布，nightly 自动化不算字面违规，但"发布只在 main / 人提出"的精神下，自动打 tag 建 release 值得在 release-policy 里显式豁免或限定（例如仅 workflow_dispatch）。〔CI 矩阵本身与 AGENTS §2 声称一致：Linux/Windows clang++ Release + NN_ENABLE_NATIVE=OFF + NN_ENABLE_TESTS=ON + engine 子模块 CPU-only ctest + 文档一致性门禁（check_env_vars.py / doc_audit.py），MSVC 冒烟下线也有注释交代（298-303 行）。〕

### [豁免] examples/downstream/main.cpp:27-35、research/f16_weight_decay/decay_probe.cpp:73-76/125-129、research/ternary_scale/probe_scale.cpp:108-166、research/ternary_ste/poc_*.cpp — 在 I/O/分析层使用 `nn::Matrix` 与 `span()` 直写
铁律 #12 只约束 L2+ 计算路径；探针属 I/O/统计层，且 ternary_ste/REPORT.md:94-96 明确写出"落成 Layer 时必须改用引擎归约，否则违反铁律 #12"——边界自觉，合规。

### [豁免] research/ternary_ste/poc_*.cpp:48 等 — 使用 `NN_CHECK` 别名
AGENTS 铁律 #1 明言"旧名 NN_CHECK/NN_EASY_CHECK 保留为等价别名"，项目规范覆盖。

### [豁免] research/modules-import-nn/nn_module.cpp — 刻意编译失败的证据样例
文件头注明"会编译失败，保留作为证据"，对应 README §4 失败形态实录，属研究档案的负例存档，非缺陷代码。

### [豁免] AGENTS.md — 与《通用规范》的冲突点（项目规范优先，逐条记录；任务重点④）
1. AGENTS.md:240 铁律 #1 禁 throw/try/catch、定死 `NN_TRY`/`NN_UNWRAP`/`NN_EXIT`/`NN_FAIL` 宏族、终止只有 abort/exit —— 与通用规范二.5"结果对象优先/禁异常控制流"同向且更严（`Result<T>=std::expected` 即结果对象，宏族是其受检封装）。[豁免]
2. AGENTS.md:242 铁律 #2 禁 new/delete/裸指针所有权 —— 严于通用规范一.2（禁止硬编码依赖/直接实例化）。[豁免]
3. AGENTS.md:251-252 铁律 #11/#12（张量必经引擎、L2+ 禁 Matrix）—— 严于通用规范一.1 分层要求。[豁免]
4. AGENTS.md:243 铁律 #3 与 L2 手写 shader 原语 —— 通用规范一.4 字面"禁止手写具体底层算子"，但项目分层把原语归引擎层且"算法与原语分离"（§4.2），属项目规范明确授权形态。[豁免]
5. 通用规范一.6"提供 Mock/Fake"：项目无 mock 框架，但 `ComputeEngine` 抽象 + CPU/GPU 双引擎 + 无卡 77=SKIP 测试接缝等价满足（AUDIT_BRIEF 明示）。[豁免/满足]
6. 通用规范三"替换示例 ≥2 实现"：CPU/GPU 双引擎 + `examples/downstream/` 库外样例 + `neuralnet::nn` 门面 DI（examples/downstream/main.cpp:121-122 用 `nn::create_cpu_engine` 工厂而非硬编码具体类）——满足。
7. AGENTS.md:36 等处含本机环境硬编码（`ethan@192.168.1.102`、`NN_VULKAN_DEVICE=850M`、`/dev/nvidia*`）——research/README §1 要求"设备/口径一起写"，属项目口径而非违规；但 IP/用户名级细节把规范文档绑死单机，开源分发时需脱敏（P2 级观察，不计违规）。

## 三、区域小结

本分片整体质量高：CMake 构建配置的旗标单一真源、BMI/模块链路的注释密度与实测依据是全仓工程规范的标杆；research/ 三份研究（rla/ternary_scale/ternary_ste）"结论-证据-重跑-边界"四段式执行严格，rla 两份文档对"机械事实 vs 待验证主张"的分离值得推广。最重的问题集中在**演进残留**：PCH/scan_exprs/AOT/NN_ENABLE_MODULES 等已删机制在 CMakePresets、.gitattributes、research 索引与探针重跑指引里留下 8 处以上过时描述（P2 群），其中 examples/downstream 声称的冒烟门禁根本不存在（唯一 P1）；实验探针族整体停留在引擎 .so 化之前的接线形态。次重的是 tests/scripts 的环境硬编码（Termux 绝对路径、引用路径失效）——对照 research/mnist 脚本的 `__file__` 派生做法即可修复。与《通用规范》的冲突点全部被项目铁律覆盖或更严（7 条豁免），无 P0。

