# G3 帧内复用与 Vulkan 跨帧临时缓冲区

在 NVIDIA CMP 40HX 上交替启动六轮，GPT 每步向 Vulkan 临时池的申请从 **109 次降到 86 次**，MNIST 从 **28 次降到 23 次**。GPT 的池内活跃字节峰值中位数下降 5.1%，MNIST 的峰值中位数上升 2,056 字节。两组样例都减少了每步申请量。

## 1. 计划与安全边界

[模型计划](../../engine/abstraction/include/neuralnet.cpp/model_program.hpp)在封存时计算每个临时值的生存期。参数、梯度、优化器矩、外部绑定、对外输出和 reshape 的源单独保留。反向还要用的激活持续存活到最后一次读写。生产输出和读取最后一个输入在一次派发中有重叠，输入完成本次使用后才会进入可复用列表。前向结束时清空候选表，避免额外占用跨过损失回调。

当前只复用形状完全一致、可以直接写入目标的 FP32 表达式和向量归约。沿用原缓冲区的布局和对齐。延迟融合区、Fold 和额外输出继续由原引擎管理。计划仅持有槽号。每帧独立持有实际张量，提交后沿用 Vulkan 现有的延迟销毁队列。

[整步入口](../../include/neuralnet.cpp/update_program.hpp)默认使用复用策略。捕获时可指定 `ModelProgram::Scratch::Separate` 做独立分配对照。模型前反向、交叉熵、Adam 和清梯度各自规划。训练路径共用生命周期规则，依据形状、最后使用位置和算子的目标写入能力匹配。

## 2. 显存与耗时

Windows、Vulkan、Release、FP32、关闭探针、`NN_CAPTURE_BLOCK=off`。同一程序在两种策略之间轮换启动顺序，各六次独立进程。每进程预热 20 步，计时 200 步并在窗口末同步。第 220 步损失打印值在每个样例的 12 次运行中一致。数据和批次顺序见[固定样例](REPORT.md#1-固定样例与训练配置)。

| 样例 | 临时张量策略 | 子分配次数/步 | 申请字节/步 | 临时池活跃峰值中位数（字节） | 毫秒/步中位数 |
|---|---|---:|---:|---:|---:|
| GPT | 独立 | 109 | 1,228,176 | 1,228,192 | 3.327 |
| GPT | 复用 | 86 | 1,165,968 | 1,165,984 | 3.240 |
| MNIST | 独立 | 28 | 413,472 | 408,112 | 1.536 |
| MNIST | 复用 | 23 | 412,672 | 410,168 | 1.471 |

* **静态计划**　模型前反向的逻辑临时值活跃峰值分别为 87,720 和 13,184 字节。两种策略的计算依赖相同。GPT 在模型段复用 23 次，共 62,208 字节。MNIST 复用 3 次，共 768 字节，其余两次来自模型外的区段。
* **池内实测**　[Vulkan 内存池](../../engine/engine/include/neuralnet.cpp/backend/compute_memory_pool.hpp)在分配成功时累计请求字节，实际归还时扣减活跃字节。每步申请量和次数取窗口首尾计数器之差除以 200，覆盖整步瞬态池。峰值是该进程从启动到测量窗口结束的高水位，含尚未回收的在途分配。设备底层保留块、持久池及驱动开销另计。
* **耗时**　每轮以 200 步含末次同步的总时间除以步数。GPT 和 MNIST 的中位数分别下降 2.6% 和 4.2%。时间有波动，脚本只要求子分配次数和累计申请字节下降。

## 3. 正确性与覆盖范围

CPU、40HX Vulkan 上，GPT 与 MNIST 在关闭融合和可复现模式下各跑 100 步，重放与逐层训练的每步完整快照逐字节一致。另在每个数值模式下用不同输入做两步对照，单独分配与复用的快照相同。加速模式相对逐层路径的误差仍按[既有误差预算](MODES.md)核对。

[引擎回归](../../engine/tests/model_program_test.cpp)覆盖重复操作数、输出在下一帧仍可读取、源张量被视图引用及换地址重绑。[断点回归](../../src/session_checkpoint_test.cpp)保持原会话存活，预热七步后保存断点，在独立会话中恢复并用同一份计划继续第八批。CPU 和 Vulkan 都对比连续训练的权重、Adam 两个矩和状态步数，并复查原会话的权重。

### 本实测不能说明什么

小型合成样例的池内活跃峰值会受在途帧回收时机影响，MNIST 的所有轮次均减少申请字节，峰值仍有波动。大模型可训练上限、不同设备收益、Vulkan 命令缓冲复用需要单独测试。跨帧临时区另见下文。

## 4. 复跑

按 [G2 构建步骤](UPDATE.md#4-复跑)准备三个构建目录。以下过滤串匹配本次设备，数据由测试程序生成。Windows 上可为每个测试目录指定独立的临时文件夹。

```sh
cmake --build build/g0-cpu --target session_checkpoint_test model_program_cpu_test step_graph_test
cmake --build build/g0-rel-trace --target session_checkpoint_test model_program_gpu_test model_program_cpu_test step_graph_test
cmake --build build/g0-rel-plain --target step_graph_test
ctest --test-dir build/g0-rel-trace -R "session_checkpoint|model_program" --output-on-failure
python -X utf8 research/training-step-graph/update.py --cpu --build build/g0-cpu --hundred
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --hundred
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --memory
```

[对照脚本](update.py)的 `--memory` 使用相同初态和整步入口，`--separate-buffers` 控制独立分配。进程分别打印静态计划和瞬态池计数器，统计读取位于计时窗外。

## 5. Vulkan 跨帧临时区

在同一程序的 `Scratch::Reuse` 基础上，显式选择 `ModelProgram::Scratch::FrameLocal`。默认仍按帧内最后访问复用。CPU 走常规求值和帧内复用。数值策略由原开关控制。

### 生存期与失效

* [计划器](../../engine/abstraction/include/neuralnet.cpp/model_program.hpp)给每条可直接覆写的临时缓冲区复用链分配槽号。跨前反向保存的值不进入跨帧缓存。前向提交完成时，用户仍可能持有这些值，等待损失回调或反向。只要链中存在跨段存活风险，就保留独立分配。
* [Vulkan 帧环](../../engine/engine/include/neuralnet.cpp/backend/compute_vk_backend_frame.inc)回收对应围栏后才开放该槽位。[GPU 引擎](../../engine/engine/include/neuralnet.cpp/compute_gpu_engine.hpp)按计划所有权、帧环下标和逻辑槽号定位缓存，检查形状。同一录制期再次执行时，第二次调用使用普通临时区。计划释放后，在下次开始批次或回收空闲池时清理失效条目，实际销毁沿用已有在途队列。
* 各步重新绑定输入、标签、掩码、参数、梯度、Adam 状态和动态标量。计划只保留槽号。外部张量、视图源和可逃逸结果不放进缓存。对外地址可以变化。每个物理帧槽内，临时张量首次分配后地址稳定。

### 与帧内复用对照

同一张 40HX，使用 §2 的计时条件重新测量两种策略。每组独立运行六轮，表中取中位数。整步时间包含窗口末同步。宿主 P50、P95 是每个进程内 200 次更新调用耗时的分位数，再跨进程取中位数，包含等待在途帧的时间。冷步是进程内首次更新含同步，着色器磁盘缓存已预热。

| 样例 | 策略 | 申请次数/步 | 申请字节/步 | 临时池活跃峰值（字节） | 冷步（ms） | 整步（ms） | 宿主 P50 / P95（ms） |
|---|---|---:|---:|---:|---:|---:|---:|
| GPT | 帧内 | 86 | 1,165,968 | 1,165,984 | 41.176 | 3.247 | 3.127 / 3.669 |
| GPT | 跨帧 | 80 | 1,151,712 | 1,298,944 | 39.908 | 3.213 | 3.157 / 3.632 |
| MNIST | 帧内 | 23 | 412,672 | 410,000 | 33.997 | 1.440 | 1.381 / 1.631 |
| MNIST | 跨帧 | 15 | 411,472 | 416,792 | 33.632 | 1.395 | 1.370 / 1.510 |

GPT 与 MNIST 预热后分别持有 39 和 27 个槽，每步命中 13 和 9 次。全部计时窗口内新增槽数为零，各自第 220 步损失的打印值一致。槽的命中次数包含复用链的首次写入。部分跨段保存的激活失去了帧内复用机会，因此每步净减少的申请次数分别为 6 和 8。

GPT 和 MNIST 整步时间中位数分别降低 1.0% 和 3.1%，六轮配对中分别有四轮和两轮快于帧内复用。临时池峰值分别增加 132,960 和 6,792 字节。六轮的时间区间有重叠，当前只把跨帧保留作为可选策略。命令仍按步录制。

### 复跑与验证

沿用 §4 的构建。用 `--frames` 选择跨帧策略，`--memory --frames` 将对照组改成帧内复用，并检查预热后槽分配数保持不变且命中数增长。

```sh
python -X utf8 research/training-step-graph/update.py --cpu --build build/g0-cpu --hundred --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --hundred --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-trace --trace --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --memory --frames
```

CPU 和 Vulkan 上，关闭融合与可复现模式分别以逐层训练为百步基准。加速模式使用同一加速策略下的帧内复用作百步基准，另按 §3 检查两步误差。探针统计 GPT、MNIST 每步派发数分别为 154、40。引擎测试覆盖环槽回绕、同批重复执行、跨八帧保留前向激活和计划过期清理。断点测试使用跨帧策略，按 §3 在新会话恢复。两种设备、两种样例的三组百步快照均与各自基准逐字节一致。
