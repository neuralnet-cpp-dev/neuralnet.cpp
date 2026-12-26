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
