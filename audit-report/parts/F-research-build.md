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
