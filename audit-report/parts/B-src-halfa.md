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
