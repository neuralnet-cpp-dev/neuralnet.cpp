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
