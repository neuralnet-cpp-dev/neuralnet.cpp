# 41 号：统一语义与单一训练路径架构审查

> **读者**：维护训练入口、数学表达、编译器和后端的开发者。
> **状态**：TODO（2026-12-29 项目负责人确认架构整改待办，实施进度见 [40 号 §3.4](40-training-step-graph.md#34-按-41-号-p1-统一产品训练更新)）。
> **审查快照**：主仓 2aa7d2b，计算引擎 67bb9a6（本地开发分支，非正式发行版）。本审查为源码静态核对，引用已有实验，不重新运行基准，不修改实现。
> **关联**：[40 号整步训练图](40-training-step-graph.md) §0、§7；[30 号训练会话](30-training-session-step.md)；[38 号模型级融合](38-model-level-fusion.md)。
> **下一次继续文档 40 时先读此文档。错误修复仍优先；其余工作以统一语义、声明式表达与自动优化为第一目标。命令缓冲复用按负责人此前指示暂留待办。**

> **当前整改状态**：本篇证据表对应上方审查快照，不代表所有问题仍未修复。共享产品入口、声明式损失/优化器、结构身份与整步捕获已通过相应 CPU/Vulkan 验收；长表及打包半精度 scatter 已改为有序累加。尚未验证全图自动分块、混精度整步、重算/卸载、多结果捕获和全部数值策略，详见 [验证边界](../../research/training-step-graph/UPDATE.md#7-已验证的声明式训练与捕获)。

## 1. 不可妥协的设计约束

**同一数学语义或同一业务职责，整个框架只有一种规范的表达方式、一份语义定义、一套通用执行机制。** 不接受仅因模型、任务、数据集或 benchmark 不同而重复实现等价流程。库用户负责声明模型数学、输入数据、目标、损失和训练配置；框架负责派生执行步骤及优化策略。性能成绩不能作为破例理由。

- MNIST / GPT / 未来其他模型的区别在模型定义、输入数据、目标表示、掩码与声明的配方。**使用同一训练配方时，训练步骤的语义、事务边界和实现骨架必须绝对一致。** 不允许图片任务与文本任务分别拥有一套前向、损失、反向、梯度累积、更新、清梯度的控制流。
- 分类标签、序列标签、稠密目标、掩码等属于数据和数学语义差异，不应衍生不同的训练器核心。真正不同的算法当然拥有不同的数学定义，但由同一表达、自动微分、训练图及调度机制组合，不为它再复制训练循环。
- **后端特化允许**：CPU、Vulkan、不同指令集、GPU 架构、不同精度或存储布局可各自实现同一算子语义；编译器可根据维度、布局、数据类型、合法性、设备能力、显存预算及测量代价选择内核。实现可多份，语义和公共接口仍为一份。不得以模型名、数据集名、测试程序名、固定测试形状作为优化选择依据。
- 同一语义的兼容旧入口可以在迁移期间保留；必须委托到同一规范核心，标清迁移和退役条件。常规路径作为解释执行或合法回退并非第二套训练语义。不要为追求文件数少而把所有算法塞进大函数；真正不同的运算和职责仍可模块化。
- 形状专门化与自动分桶允许；语义解释、形状或设备切换不应要求调用方修改模型数学、手写 Fold、手动标记融合边界或选择模型专用 kernel。暂不能自动推导的情况必须明确拒绝编译或走同一语义的正确回退，不得悄悄改变计算。

## 2. 当前架构与证据

当前是**通用图记录/重放基础设施，仍带有具体配方及层级适配**，不是一个已完成的通用训练编译器。

~~~mermaid
flowchart TD
    A["现有模型工厂：Model / Layer<br/>手写 forward/backward"] --> E["常规执行"]
    A --> C["TrainingProgram：shadow model"]
    C --> R["ModelRecorder : ComputeEngine<br/>ExprSpec + 节点、槽、形状、别名"]
    R --> P["ModelProgram：模型图<br/>活跃期与临时区规划"]
    P --> U["UpdateProgram：CE + Adam(W)<br/>裁剪/累积/清梯度"]
    U --> F["ModelFrame：逐节点重放"]
    E --> S["TrainingSession：更新边界、计数、状态"]
    F --> S
    S --> H["ComputeEngine / ExprSpec / 局部融合 / JIT"]
    H --> CPU["CPU"]
    H --> GPU["Vulkan GPU / 围栏与显存池"]
~~~

图为职责关系示意，不表示当前全部计算已自动微分或一次性融合。ModelFrame 与常规路径都由会话协调并调用同一 ComputeEngine；宿主仍持有回调、计数、学习率调度、异步回读和检查点。

### A. 已符合原则、应该保留的基础

| 证据 | 判断 |
|---|---|
| [TrainingProgram](../../include/neuralnet.cpp/training_program.hpp) 的模板工厂用同一个 ModelRecorder 构造影子模型，并调用 shadow.forward/backward | 按计算行为记录，而不是按 GPT/MNIST 名称选择执行器。模型结构与输入形状检查属于合法校验。 |
| [ModelRecorder / ModelProgram / ModelFrame](../../engine/abstraction/include/neuralnet.cpp/model_program.hpp) 的 Op、Slot、Role、Shape、ExprSpec 及 read/write 关系 | 通用 IR 与绑定机制；逐节点统一调用 engine.eval_expr / eval_expr_reduce / scatter_add_rows 等，不是另造一套模型专用计算引擎。 |
| [TrainingSession](../../include/neuralnet.cpp/training_session.hpp) 的 train_step、train_captured_step、train_program_step、train_named_step 均调用 run_micro_step_；finish_update_ 集中更新及清梯度 | **已有共享更新状态机**。应该让所有高层训练入口委托此核心，进一步把常规和重放的差别收敛为执行机制而非语义分支。 |
| [UpdateProgram](../../include/neuralnet.cpp/update_program.hpp) 的 record_loss_ 复用 CrossEntropyLoss 的 sparse_log_sum_/dense_log_sum_；record_optimizer_ 调用 Adam::emit_update_；裁剪复用 Optimizer::gradient_square_sum_/scale_gradients_ | 没有另写一份 Adam/CE 数学公式来刷成绩。问题在于捕获器主动知道具体算法，尚未让算法以通用可声明接口注册/生成。 |
| [GPU scratch](../../engine/engine/include/neuralnet.cpp/compute_gpu_engine.hpp) 按 ModelProgram 和临时槽索引，围栏确认完成即复用，忙时普通分配 | 设备和资源语义驱动的优化，符合允许范围。命令缓冲复用及跨帧尾延迟仍留待办，不改变本原则。 |

### B. 具体偏离及风险（按整改优先级）

| 优先级 / 状态 | 源码证据 | 整改要求 |
|---|---|---|
| P1 / **确实存在两套产品训练流程** | [src/mnist_train.cpp](../../src/mnist_train.cpp) run_training_loop（约 905–1073 行）自行逐批 begin_batch、model.forward、CE、model.backward、end_batch、session.step、session.zero_grad；[TextTrainer::FitState::run_micro](../../include/neuralnet.cpp/text_trainer.hpp)（约 652–739 行）组装 options 后调用 session.train_step / train_program_step，拥有有效 token、累积、裁剪、尾批和回读逻辑。两者虽然都持有 TrainingSession，实际执行没有走同一单步状态机。样例的共同测试不代表产品入口统一。 | MNIST 和文本入口均通过同一通用训练 runner/TrainingSession 的规范更新入口；只保留数据转换、模型声明和展示/评估回调的差异。逐步迁移 MNIST 旧循环，不删除必要数据适配。不因迁移降低错误恢复、计数、尾批和梯度归一化正确性。 |
| P1 / **高层仍依赖手写反向和人工融合提示** | TrainingProgram::record_ 直接执行现有 shadow.forward/backward；[compute_layer_gpt.hpp](../../include/neuralnet.cpp/compute_layer_gpt.hpp) 和 [compute_layer_transformer.hpp](../../include/neuralnet.cpp/compute_layer_transformer.hpp) 在残差 FFN 中手动调用 saved_forward；[compute_layer_mlp.hpp](../../include/neuralnet.cpp/compute_layer_mlp.hpp) 的 Linear/ReLU/GeLU/LayerNorm/RMSNorm 声明 expression_forward_only；[Attention](../../include/neuralnet.cpp/compute_layer_attention.hpp) 手工接 ProgramInputs 文档流，并存在显式 FoldSpec。 | 保留这些现有能力作为迁移基准，不把手工标记推广到更多模型。高层表达应带有数据依赖、状态、掩码、收缩/归约与副作用语义；自动微分和编译器导出保存张量、可融合区、分块状态及内部 Fold。模型只描述数学，不负责选执行路径。 |
| P1 / **训练图配方绑定具体算法** | UpdateProgram::Targets 仅 Sparse/Dense，record_loss_ 直接构造 CrossEntropyLoss；OptimizerSpec、record_optimizer_ 直接处理 Adam(W) 的矩、衰减及修正，bind 用 typeid(Adam/AdamW) 检查。TrainingSession::train_program_step 有 FP32 Adam(W) 专用门槛。TextTrainer::enable_update_graph 仅 Vulkan，按文本的 seq、vocab、微批宽度构造 Sparse 计划。 | 把交叉熵、其他损失、优化器更新声明为公共数学图和状态协议，而不是在 UpdateProgram 新增模型或算法名分支；所有训练任务共用同一计划生成器。支持未覆盖配方时走规范回退，正确性优先。稀疏/稠密标签的表示差异允许在统一 loss 语义下作合法降低，而不是生成两份训练流程。 |
| P2 / **记录器覆盖白名单不能证明任意模型可编译** | ModelProgram::Shape 固定 FP32 rows/cols；ModelRecorder 对直接 matmul、batched_matmul、matmul_with_bias、im2col/col2im、scan、部分归约/视图等入口显式报 unsupported。当前 DSL 表达式路径可包含矩阵计算，所以直接原语不支持不等于所有矩阵乘法不支持。 | 补充通用语义与相应 lowering/捕获，不准为第三模型专门增加条件分支。覆盖卷积、RLA/扫描、不同布局、共享参数、多输出、动态形状等不同运算族。固定形状图允许作为编译缓存，不是模型 API 的限制。 |
| P2 / **数值确定性修复范围有限** | [scatter_add.comp](../../engine/engine/shaders/scatter_add.comp) (67bb9a6) 对 FP32 索引表 num <= 64 使用单写者输入顺序累加；长表及打包 half 保留原子 CAS，重复索引仍可能有舍入差异。 | 这是按操作和长度选择的正确性修复，**不是已经发现的 GPT 名称/benchmark 专用加速**。但不能把小形状 100 步通过泛化为所有形状确定性。为 repro 模式在长索引和不同精度实现并验证通用确定性策略，覆盖 63/64/65、跨工作组、重复索引、旧梯度非零与多个形状；按定义明确 fast 误差预算。 |
| P2 / **其它训练语义尚未进入捕获** | TrainingProgram::check 要求保留训练激活、FP32；UpdateProgram / TextTrainer 拒绝重算、激活卸载及混精度，单输出限制；G4 仅覆盖 AdamW、裁剪、微批与尾批的一部分。 | 在同一状态/数据流模型中表达混精度、重算、卸载、随机状态、多输出、优化器新配方；不允许新增一系列按模型名选择的训练器。不同存储精度和量化状态实现可以由后端选择，但上层参数/矩/更新语义唯一。 |
| P2 / **宣传和基准可能误导** | [UPDATE.md](../../research/training-step-graph/UPDATE.md) §5 记录 MNIST 2.835→1.413ms 包含常规路径每步同步 CE 标量回读与整步异步回读的区别；GPT 3.694→3.066ms 是原始单微批 Adam 配方，不代表 G4 全配方 | 比较同数学、同数值策略、同步/回读频率、批次、设备、构建和工作量；性能拆因：宿主构图、同步、kernel/派发、显存、首次编译、尾延迟。对不同模型和未训练过的形状复测。禁止人为减慢竞争路径。 |

审查结论：未发现本轮公共 ModelRecorder/ModelProgram/ModelFrame 根据 GPT/MNIST 名称选择专用核心或按 benchmark 固定尺寸硬编码快路。但产品入口、人工层级捕获适配和配方特化已经构成架构债务，不能把「已有通用骨架」写成「已经统一」或「任意模型自动训练」。先把债务列入主路线，推进公共机制而非继续扩大手工特化。

## 3. 目标架构：唯一语义，允许多个合法执行方案

~~~mermaid
flowchart TD
    D["数据适配：MNIST / GPT / 其它<br/>input、target、mask、metadata"] --> T
    M["统一声明式模型 + 损失 + 优化器配方<br/>同一用户表达式 DSL"] --> T
    T["规范 TrainStep / 状态契约<br/>唯一训练步骤实现"] --> A["高层张量语义图 + 自动微分"]
    A --> B["公共图变换：梯度累积、裁剪、状态更新<br/>自动保存/重算/卸载、分块与内部 Fold"]
    B --> C["合法性与资源分析<br/>设备能力 + 代价模型 + 形状缓存"]
    C --> I["同一语义 IR 的解释/回退"]
    C --> J["局部/全图合法融合、JIT、执行计划"]
    I --> H["统一 ComputeEngine 算子语义"]
    J --> H
    H --> P["CPU / SIMD"]
    H --> V["Vulkan 不同设备/内核变体"]
~~~

训练次序示意（以一次 optimizer update 为单位；微批循环及事务边界由通用 runner 定义，不由任务定义）：

1. 获取规范 batch、有效单位/掩码，绑定相同形状的计划或走合法回退。
2. 求值模型与声明的损失；自动导出反向计算；累积梯度、损失和归一化单位。
3. 在声明的 update 边界做归一化、裁剪、优化器更新及必要回调。更新失败按唯一事务契约处理；更新计数推进一次。
4. 清梯度、提交/回读、评估和检查点共用通用执行语义；不同任务只提供展示、评估或数据适配扩展。

不能为了多一个 kernel 就引入第二套 optimizer step，也不能用「图模式」绕过稳定的会话状态机。Eager/重放/编译是同一语义图的不同执行方案，不能成为两套训练算法。

## 4. 下一阶段实施顺序

- [ ] **先统一真实产品入口**：用 MNIST 公开 CLI 和文本公开 CLI 接入共同训练步骤核心；明确共享 runner/Session 与任务适配的边界。使用现有训练、续训、错误安全与回归用例对拍。保存旧版本兼容路径，逐步收口，不得一次性删除未经验证的功能。
- [ ] **高层表达与自动微分**：实现文档 40 §0 的两个首批用例（词表投影/CE，QK-softmax-V）。要有无需手写反向或 Fold 的第三个例子，包含共享参数或不同运算组合；明确梯度表达、状态和规约，同一输入表达无需按设备改写。
- [ ] **统一损失与优化器语义接口**：让通用训练图消费声明或可记录的 loss/update 定义。新增一种已实现的不同算法配方时只补数学定义及状态契约，不得向通用训练 runner、捕获器或融合器追加算法/模型特专流程。保留现有 Adam/W 单一公式与事务语义。
- [ ] **拓宽覆盖与后端能力**：泛化算子捕获/lowering、混精度/重算/卸载/多输出，明确数值策略。自动分块、内部 Fold、融合和显存计划统一受 IR 依赖与资源约束驱动。优先修复正确性问题；命令缓冲复用暂列原待办。
- [ ] **迁移并消除重复语义**：清点公开和内部兼容入口、人工 layer marker、重复训练循环、重复数学表达和配置映射；每一项给出唯一真源、迁移范围与退役条件。未满足共同验收前不要声称完成。

## 5. 强制验收门禁（不以速度换架构）

任何新增优化或训练能力都要通过：

1. **跨任务入口一致性**：实际 MNIST 与 GPT CLI（而非只用同一个测试 harness）走同一 train-step 核心。探针证明阶段、计数、事务、累积与更新边界来自同一实现。固定输入时用相同配方比较语义；允许计算规模和合法调度不同。
2. **未见模型测试**：至少一个此前未用于调优、由已支持公共运算组成的模型。只新增模型/损失/数据声明及测试，不改捕获器、融合器、训练 runner 或加模型专用分支即可训练。若模型需要一个新数学原语，允许增加一次通用语义/lowering，此后其它模型也自动受益，再用另一未见模型验证。
3. **单一表达验收**：完成自动微分/自动分块目标时，应用代码不出现手写 backward、FoldSpec、手工融合标记或设备分派；不同数据/标签表示只改变声明或适配。检查旧入口是否只是委托共同语义，而非重写。
4. **多形状/多设备验收**：随机和非标准维度、尾块、不同 batch/seq、不同精度、显存预算；CPU 与 Vulkan 以各自正确基线对拍，设备驱动的内核选择必须可解释。不得只测 GPT 常用尺寸、MNIST 常用尺寸或单卡。
5. **数值与状态验收**：off/repro 与各自同设备基线按约定逐字节或明确容差；fast 记录独立误差预算。对拍前向、损失、梯度、参数、优化器状态、累积中间状态、失败重试/断点恢复；全掩码/尾批/重复索引、忙时资源回退必须覆盖。正确性失败禁止以速度掩盖。
6. **公平性能验收**：只改变候选优化变量；同模型/数据、同工作量及同步口径。报告冷启动、稳态、P95、内存、正确性与回退条件。性能加速只接受通过语义门禁的候选；跨设备/模型的结果不混算，不以单模型结果宣布通用收益。
7. **结构审查与文档**：说明每条新增分支的依据（算子语义、形状、类型、设备能力、合法性或成本）；出现模型/任务/数据集或 benchmark 固定尺寸选路即退回。列出重复实现移除和旧入口委托证据，更新 40 号状态、测试覆盖及明确未完成项。机器文档审查通过不替代语义审查。

**验收裁决**：先验统一语义与正确性，再验优化。不能证明通用性的成果标为局部原型或临时迁移路径。不得将「完成 GPT/MNIST 定向重放」作为声明式通用编译器完成的依据。

## 6. 给下一次继续任务的简短指令

先阅读本文件和 40 号 §0/§7。按 P1 项审查并优先统一产品训练链、语义表达及自动微分，不要为了任何基准成绩继续增加模型/任务专用流程。性能可由通用编译器和硬件后端特化获得；每个完成项提供跨任务、未见模型、多形状和正确性证据，保留稳定回退。文档如实跟随实际代码；不要覆盖现有未提交工作，不要把未验证的实现宣称完成。
