# G2 与 G4 整步训练图

固定初态后，GPT 文本样例和 MNIST MLP 在独立 CPU 构建、40HX Vulkan 上各连续更新 100 次。`off` 和 `repro` 同设备完整训练快照逐字节一致。两个模型共用 [UpdateProgram](../../include/neuralnet.cpp/update_program.hpp) 和 [TrainingSession](../../include/neuralnet.cpp/training_session.hpp)。

## 1. 计划如何执行

从同一架构工厂构造一次脱离真实会话的模型，记录前向、交叉熵、已有反向、Adam 和清梯度。G2 单微批基线包含五个按序执行的区段。计划保存规格和槽号，会话持有真实参数、梯度和两个矩。每个更新重新检查形状、精度、设备、别名、激活存放方式和优化器状态，并重绑动态值。执行帧消费后失效。

| 区段 | 每步读取与写入 |
|---|---|
| 前向 | 读取新输入、参数和文档边界，保留反向仍要使用的激活 |
| 损失和归一化 | GPT 上传本批标签和校正后的有效掩码。先归约对数概率之和，再用当前有效数的倒数计算梯度，允许原位覆盖 logits。MNIST 绑定稠密目标，复用原有 softmax 公式。两者都把设备端标量和单位数交回会话 |
| 反向 | 使用本批次的上游梯度、保存槽和原有参数梯度，按录制顺序完成累加 |
| Adam | 读取本步学习率和按下一步计数计算的两项偏差修正，沿用原有 Adam 表达式及单个局部融合段。按参数顺序重绑权重和交错排列的一阶矩、二阶矩 |
| 清梯度 | 成功更新后先运行原有回调，再清零当前梯度存储。仅当本步写入成功时才推进对应计数 |

G2 单微批基线采用 CE 已归一化的梯度，要求梯度单位数等于本步归一化单位数。宿主保留回调、计数、学习率调度、异步损失回读、评估与检查点。计划仍逐节点发送现有引擎调用，Vulkan 命令缓冲重用在 G3 处理。

## 2. 入口与错误边界

库用户在 `TextTrainer::fit()` 前显式调用 `enable_update_graph(factory)`。工厂用收到的引擎和会话模型相同的规格构建副本。每种实际微批宽度调用一次工厂，最多捕获两份计划。`replayed_updates()` 记录完整重放成功的更新数。[文本训练例子](../../src/text_trainer_test.cpp)配合小词表数据集验证组批、文档掩码、参数更新、日志及测试集评估。完整微批和短尾批按实际列数选计划。缺少对应计划时，在本组第一次写梯度前选择常规路径。自定义数据源可调用 `UpdateProgram::capture`，把每步输入和标签放进 `UpdateProgram::Batch`，再交给 `TrainingSession::train_program_step`。

| 条件 | 行为 |
|---|---|
| 固定形状、单输出、全 FP32、Adam 或 AdamW | 支持[裁剪、微批累积和尾批](#6-g4-训练覆盖)。文本训练器面向 Vulkan，CPU 用会话入口验证两种交叉熵 |
| 混精度、重算或激活卸载 | 启用前拒绝，调用方可选择常规训练入口 |
| 形状、有效数、读写别名或状态不符合约定 | 更新前拒绝绑定。测试检查学习率、步数和梯度状态 |
| 优化器已更新，后续回调失败 | 计数只推进一次，保留脏状态。检测到脏状态后拒绝直接重试，交给现有恢复逻辑处理 |

## 3. 数值与轨迹

[两批固定输入](REPORT.md)交替改变输入、标签、学习率、GPT 的文档边界和有效掩码。每个任务的架构工厂计数为 1。两步快照使用[交叉熵和 Adam 的独立公式](verify.py)复核，另按[两种数值模式](MODES.md)校验误差预算。归一化前的梯度按有效数乘回，和独立求出的求和梯度比较。百步比较每步所有记录字节，覆盖输入、logits、损失、归一化后输出梯度、所有更新前梯度、参数、Adam 两个矩、状态步数和清零结果。

| 样例 | 100 步快照字节 | CPU off / repro | 40HX off / repro | 40HX fast 两步参数最大绝对差 |
|---|---:|---|---|---:|
| GPT | 29,332,125 | 逐字节一致 | 逐字节一致 | 2.02e-5 |
| MNIST | 52,797,677 | 逐字节一致 | 逐字节一致 | 0 |

`fast` 单独校验两步误差。跟踪使用关闭局部融合的 Vulkan 探针构建。两次更新都按规定次序进入五个程序段，逐层前反向和宿主 DSL 重建次数为零。每步 Adam 的 begin_expr 和 end_expr 各一次。GPT 和 MNIST 分别派发 154 和 40 次，与 [G1 的 off 路径](REPLAY.md)相同。

## 4. 复跑

按 [G0 的编译口径](REPORT.md#5-从零复现)准备两个 Vulkan Release 目录，关闭探针的构建负责快照、长跑与计时。另行配置 CPU 构建并设置 `NN_ENABLE_GPU=OFF`。探针构建启用引擎消费测试。执行以下命令时请按设备名称替换过滤字符串。

```sh
cmake --build build/g0-rel-plain --target step_graph_test
cmake --build build/g0-rel-trace --target step_graph_test text_trainer_test training_session_test model_program_cpu_test model_program_gpu_test
ctest --test-dir build/g0-rel-trace -R "step_graph|model_program|text_trainer|training_session" --output-on-failure
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-trace --trace
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --hundred
python -X utf8 research/training-step-graph/update.py --cpu --build build/g0-cpu --hundred
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --timing
```

## 5. 同卡窗口计时

NVIDIA CMP 40HX，Windows、Vulkan、FP32、Release、关闭探针，`NN_CAPTURE_BLOCK=off`。同一可执行文件、相同初始状态、相同 A/B 顺序。每轮按轮换次序启动三个进程，共三轮，每进程预热 20 步，再同步计时 200 步。表中给出完整窗口除以 200 得到的毫秒/步。排除首次捕获和首次核编译。每个样例的三种执行方式在第 220 步的损失打印值相同。

| 任务和路径 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位数 | 第 220 步损失 |
|---|---:|---:|---:|---:|---:|
| GPT 逐层 | 4.079 | 3.694 | 3.685 | 3.694 | 0.656080902 |
| GPT 前反向重放 | 3.578 | 3.573 | 3.432 | 3.573 | 0.656080902 |
| GPT 整步重放 | 3.066 | 3.055 | 3.080 | 3.066 | 0.656080902 |
| MNIST 逐层 | 2.792 | 2.835 | 2.843 | 2.835 | 0.376912832 |
| MNIST 前反向重放 | 2.812 | 2.682 | 2.777 | 2.777 | 0.376912832 |
| MNIST 整步重放 | 1.411 | 1.422 | 1.413 | 1.413 | 0.376912832 |

相对同构建逐层入口，窗口中位数在 GPT 下降约 17.0%，在 MNIST 下降约 50.2%。MNIST 的前两条路径每步同步下载稠密 CE 标量，整步路径改用已有的异步队列并在窗口末等完。这个差值包含回读策略、主机表达式构建和同步位置的变化。仍要在真实数据、大模型、不同设备上分开测量收益，内存峰值与回本步数留待下一阶段。

## 6. G4 训练覆盖

**结论**　GPT 稀疏交叉熵和 MNIST MLP 稠密交叉熵都通过了 AdamW、全局范数裁剪和微批累积的联合测试。独立 CPU 构建和 40HX Vulkan 分别在本设备上比较常规训练与重放。每个样例连续更新 100 次，`off` 和 `repro` 的完整快照逐字节相同。

| 样例 | 100 次更新快照字节 | Vulkan fast 前两步参数最大绝对差 | Vulkan fast 百步比较基准 |
|---|---:|---:|---|
| GPT | 31,229,081 | 3.36e-7 以内 | 同策略帧内复用，逐字节一致 |
| MNIST | 54,104,801 | 0 | 同策略帧内复用，逐字节一致 |

**证据**　[训练样例](../../src/step_graph/run.hpp)交替执行三次微批和一次强制收尾的短更新。GPT 的三个微批具有不同的有效标签数，中间微批全部掩码。MNIST 用三份稠密标签验证按样本数归一化。[独立公式](verify.py)逐微批重算 CE 和输出梯度，按整组有效数验证损失，检查裁剪阈值 0.01 确实生效，再以衰减系数 0.125 和当步学习率核对参数、两个矩、清梯度及步数。整组有效数为零时在绑定阶段拒绝。

首段和中段共用前向、损失和反向计划。末段读取一次全局梯度平方和标量，按当前阈值决定是否执行缩放，再按当步学习率执行 AdamW 衰减及自适应更新。回调成功后清梯度。训练器在 `fit()` 前按实际微批列数捕获，整批和短尾批可共用同一会话的累积状态。[断点测试](../../src/session_checkpoint_test.cpp)覆盖学习率改变、动态开启裁剪、优化器配方不匹配及恢复后重绑。

**复跑**　先按 §4 构建。去掉任意配方开关可单独核对其余组合。去掉 `--hundred` 只跑两步公式和不同临时区策略的对照。

```sh
python -X utf8 research/training-step-graph/update.py --cpu --build build/g0-cpu --adamw --clip --accumulate --hundred
python -X utf8 research/training-step-graph/update.py --device 40HX --build build/g0-rel-plain --adamw --clip --accumulate --frames --hundred
ctest --test-dir build/g0-rel-trace -R "step_graph_accum|text_trainer_update|session_checkpoint|model_program" --output-on-failure
```

**边界**　该 G4 测量快照中，Vulkan FP32 短表有序累加而较长表及打包半精度仍有原子写入顺序差异；当前散加已通过 C02 整改，见 §7 及[重复索引说明](../../docs/contributors/pitfalls.md#49-gpu-scatter_add-对重复索引的累加顺序)。`fast` 的两步误差按 §3 的预算检查，百步比较只改变临时区策略。§5 的时间数据属于原始单微批 Adam 配方。

## 7. 已验证的声明式训练与捕获

证据快照：父仓 `ce496d2`，引擎 `77236f5`；2026-12-31 的 Release/Vulkan 40HX 本地验证，逐项日志保留于原开发工作区 `build/handoff-evidence/`。下表限定为已测能力，不是发布版或全图优化完成声明。

| 阶段 | 已验证 | 边界 |
|---|---|---|
| S01 / B01 | 共同训练事务、留出模型、表达式层与一阶自动微分；投影、掩码注意力、共享权重及真实会话对拍 | 未声称任意算子均支持自动微分 |
| B02 | 损失与更新配方单一声明；软标签 CE 梯度、优化器状态、步骤和保存恢复验证 | 未支持的配方明确拒绝或规范回退 |
| B03 | MNIST 与 TextTrainer 共用 `capture_update_plan`，真实 CLI 对拍；SGD / Momentum 与 MSE 计划覆盖 | 固定输入配置下字节一致；CPU 小 MLP 计划约 4.7 倍慢，保持可选 |
| C01 | 直接矩阵、移动、原地写、归约、窗口与扫描的记录/重放；拒绝面及分桶 | 不支持多结果、量化族、混精度整步等，显式拒绝 |
| C02 | 长表与打包 f16 有序散加；13 档长度到 8193，旧值先入、半字哨兵、非法索引、重复重放逐位；40HX 变异检出并复原 | 部分其它归约组合、f16 单独耗时与跨设备调优未测 |

验收记录：B03 全量 CTest 116/116，C01 118/118，C02 120/120（两项 scatter CPU/GPU 均实际通过）；原工作区文档审查为绿，GUI 审计仍有既有偏差。合并仅纳入已提交源代码和相配引擎指针，不纳入另行进行的未提交构建性能改动。完整冷构建及 V01–V22 最终验收仍单列。

散加性能只作同卡同构建观察：40HX 8192×128→8192 中位数 767.8→249.0 µs；8192×768→8192 为 515.7→519.2 µs；不据此声明所有形状均提速。

复验：

```sh
ctest --test-dir BUILD -R "tensor_graph|autodiff_session|plan_parity|primitive_record|scatter_add_determinism" --output-on-failure
ctest --test-dir BUILD --output-on-failure
```

相关卡片及准出判据见 [42 号手册](../../docs/internal/42-training-implementation-handoff.md)。命令缓冲复用、自动分块/融合、全图资源分析、默认启用等后续门禁未因此完成。
