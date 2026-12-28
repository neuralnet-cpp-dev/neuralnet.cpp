# G1 整模型前向和反向重放

NVIDIA CMP 40HX 上，GPT 和 MNIST 的整模型计划均通过了可复现模式的完整两步快照对比。GPT 仅重放时每步耗时中位数下降约 7%，MNIST 上升约 0.6%。[复跑脚本](model.py) · [固定输入和快照定义](REPORT.md)

## 1. 计划和每步绑定

[TrainingProgram](../../include/neuralnet.cpp/training_program.hpp) 接收模型工厂、输入行列和文档 ID 数量。用同一份确定性架构工厂在传入的独立引擎上构造副本。副本各走一次前向和已有反向，在输出处分段。计划保存形状、FP32 原语、表达式规格、读写槽和跨段保存集合。每个微步重绑参数、梯度和真实输入。位置索引是给定形状的常量，文档边界每步重新上传，前反向及相同布局的各注意力头共用当步数据。

调用 [TrainingSession::train_captured_step](../../include/neuralnet.cpp/training_session.hpp) 时传入计划、当步输入、文档 ID、步选项和损失回调。回调接收引擎及 logits，返回现有的 TrainingStepOutput。损失可将梯度写回 logits，反向读取输出梯度并按原顺序累加参数梯度。每个执行帧只消费一次，最后一次读取后释放相应临时引用。归一化、清梯度、Adam、损失回读和计数继续使用会话原有流程。

| 回归样例 | 前向节点 | 反向节点 | 跨段保存槽 | 嵌入散加 |
|---|---:|---:|---:|---:|
| GPT | 35 | 76 | 18 | 2 |
| MNIST MLP | 5 | 14 | 4 | 0 |

保存槽统计由前向产生、反向仍要读取的临时存储。参数、输入和动态文档数据有独立绑定。每步跟踪要求前反向各重放一次、逐层调用次数为零。Vulkan 复用现有批量提交作用域，前向和反向各录制一个批次，已有外层批次时由外层收口。[引擎消费测试](../../engine/tests/model_program_test.cpp)覆盖调用顺序、重复使用、重复索引散加到已有梯度、绑定别名、错误形状、未支持原语和未录制写入。

调用方显式选择捕获入口。检查点重算、激活卸载、形状变化和未识别的上传等在捕获或绑定时返回错误，此时可走常规路径。执行开始后失败按会话协议处理，禁止直接重复更新。当前验证范围为固定形状、单输出、无随机层、FP32。自定义层要保证控制流由结构决定，使用同一架构工厂。当前重放沿用已有反向实现，整步图和自动微分另行验收。

## 2. 数值验收

固定初态、连续两批，切换数据、标签、有效掩码数、GPT 文档边界和学习率。同一计划重复执行。[独立公式](verify.py)复算交叉熵和两步 Adam。独立 CPU 构建在两个模型、三个模式下的快照都和各自原路径逐字节一致。40HX Vulkan 关闭区段融合和 `repro` 时，完整快照也与同卡原路径逐字节一致。`fast` 用[预设误差预算](capture.py)验收，保持初态、学习率、批次、计数和清零状态精确相同。

| 加速模式相对原路径的最大绝对差 | GPT | MNIST MLP |
|---|---:|---:|
| logits | 1.79e-7 | 0 |
| 损失对 logits 的梯度 | 8.15e-10 | 0 |
| 参数梯度 | 5.96e-8 | 0 |
| 参数 | 2.02e-5 | 0 |
| 一阶矩 / 二阶矩 | 5.59e-9 / 2.19e-11 | 0 / 0 |
| 两步损失 | 0 | 0 |

三轮连续训练中，原路径、仅重放、可复现和加速四条路径的第 220 步损失打印值相同。GPT 为 0.656080902，MNIST 为 0.376912832。两步快照校验完整状态，长跑仅核对末步损失。两批合成输入用于回归，真实数据收敛另行评估。

## 3. 同卡耗时与派发

Windows、Release、FP32、Vulkan，设备名由运行器核对。每个样例按四条路径轮换顺序，预热 20 步后测 200 步，在窗口末等待设备。每格为一次同步窗口均摊的毫秒/步。捕获在预热前执行。计时包含损失和更新，派发另用探针构建测两次完整更新。

| 样例与路径 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位数 | 每步派发 |
|---|---:|---:|---:|---:|---:|
| GPT 原路径 | 3.794 | 3.727 | 3.709 | 3.727 | 154 |
| GPT 重放 off | 3.464 | 3.576 | 3.379 | 3.464 | 154 |
| GPT 重放 repro | 3.553 | 3.671 | 3.556 | 3.556 | 152 |
| GPT 重放 fast | 3.548 | 4.339 | 3.504 | 3.548 | 150 |
| MNIST 原路径 | 3.086 | 2.916 | 2.804 | 2.916 | 40 |
| MNIST 重放 off | 2.922 | 2.935 | 3.025 | 2.935 | 40 |
| MNIST 重放 repro | 3.106 | 3.194 | 3.051 | 3.106 | 39 |
| MNIST 重放 fast | 3.458 | 3.123 | 3.030 | 3.123 | 39 |

`--model-graph` 选择整模型捕获，`NN_CAPTURE_BLOCK` 独立控制前向局部融合。在 MNIST 上派发减少一次，耗时反而上升。早期遗漏批量录制时，GPT 每步约 22 ms。恢复命令录制窗口后的测量结果列于上表，脚本会逐段检查提交边界。其他设备、构建成本、临时显存峰值和真实训练吞吐仍需分别测量。

## 4. 复跑

按 [G0 构建步骤](REPORT.md#5-从零复现)准备探针与普通构建。独立 CPU 构建设置 `NN_ENABLE_GPU=OFF`，同时开启测试和引擎消费测试。

```sh
cmake --build build/g0-rel-trace --target step_graph_test model_program_cpu_test model_program_gpu_test
cmake --build build/g0-rel-plain --target step_graph_test
ctest --test-dir build/g0-rel-trace -R "model_program|step_graph|training_session|step_trace" --output-on-failure
python -X utf8 research/training-step-graph/model.py --device "40HX" --trace
python -X utf8 research/training-step-graph/model.py --device "40HX" --build build/g0-rel-plain --long --rounds 3
python -X utf8 research/training-step-graph/model.py --cpu --build build/g0-cpu
```
