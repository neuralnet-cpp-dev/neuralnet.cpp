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
