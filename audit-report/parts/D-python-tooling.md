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
