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
