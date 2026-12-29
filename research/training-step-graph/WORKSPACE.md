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

* [计划器](../../engine/abstraction/include/neuralnet.cpp/model_program.hpp)给每条可直接覆写的临时缓冲区复用链分配槽号。先按帧内策略匹配最后读写，再沿需要跨段存活的激活回溯到最初分配者。含有保存值的整条链都限于单次调用，保留该次调用内的复用。任何一次前向都能在损失回调处暂停并跨过多个帧环周期。
* [Vulkan 帧环](../../engine/engine/include/neuralnet.cpp/backend/compute_vk_backend_frame.inc)为每次成功开始的录制分配序号。[GPU 引擎](../../engine/engine/include/neuralnet.cpp/compute_gpu_engine.hpp)按计划所有权和逻辑槽号只缓存一份目标张量，同时记下最后一次借用的物理帧与录制序号。同一录制期再次请求、围栏仍在途或外层表达式延迟求值时走普通临时分配。计划所有者失效后沿用延迟销毁。
* 各步重新绑定输入、标签、掩码、参数、梯度、Adam 状态和动态标量。计划只保留槽号。外部张量、视图源和可逃逸结果不放进缓存。帧在途时可能临时换地址，命令重录仍需绑定当次实际地址。

### 为什么旧版多占显存

旧版把逻辑槽复制到碰到的每个物理帧位置。显存峰值还受第二个因素影响。为了排除需要保存到反向的激活，旧版跳过了它们在前向可接手的缓冲区。GPT 因此丢掉 7 次帧内复用，MNIST 丢掉 1 次。

在 NVIDIA CMP 40HX 上，GPT 预热后的缓存从 **39 个槽降到 6 个**，MNIST 从 **27 个降到 8 个**。GPT 每步帧内复用由 16 次恢复到 23 次，MNIST 从 2 次恢复到 3 次。两版跨帧策略的整步临时申请次数和字节相同。GPT 每步 80 次、1,151,712 字节，MNIST 每步 15 次、411,472 字节。相同请求量下，长驻槽会影响[内存池](../../engine/engine/include/neuralnet.cpp/backend/compute_memory_pool.hpp)的空闲区分布。脚本记录每步候选空闲区数，按分配时各匹配块的空闲区列表长度累计。

[Vulkan 帧回收](../../engine/engine/include/neuralnet.cpp/backend/compute_vk_backend_destroy.inc)使用零超时围栏查询。按 [Vulkan 规范](https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitForFences.html)，未完成时立即返回 `VK_TIMEOUT`。缓存只读已有回收记录。同一环位置开始了新一代录制，说明旧代已经完成回收。若仍是旧代，则检查它是否已退出在途状态。缓存忙时不添加等待、查询或第二份常驻副本。

### 同机配对计时

A 组将主仓 `2609f20` 的跨帧版本与本次优化交替运行。B 组单独启动同一新版程序，交替测量默认帧内复用与新版跨帧复用。两组各实施六轮，组内每轮交换启动顺序，预热 20 步再测 200 步，关闭融合和探针。整步时间包含末次同步，冷步为进程内首次更新含同步。宿主 P50 和 P95 由每轮 200 次调用分位数跨轮取中位数，包含等待在途帧的时间。峰值取每个进程的临时池活跃字节高水位后取中位数，驱动保留块和整卡占用另计。

| 组 | 样例 | 策略 | 临时池峰值（字节） | 候选空闲区/步 | 冷步（ms） | 整步（ms） | 宿主 P50 / P95（ms） |
|---|---|---|---:|---:|---:|---:|---:|
| A | GPT | 旧跨帧 | 1,298,944 | 1292.3 | 39.261 | 3.238 | 3.195 / 3.507 |
| A | GPT | 新跨帧 | 1,165,984 | 439.5 | 40.607 | 3.183 | 3.131 / 3.525 |
| B | GPT | 帧内 | 1,165,984 | 371.5 | 39.400 | 3.100 | 3.052 / 3.486 |
| B | GPT | 新跨帧 | 1,165,984 | 433.5 | 40.351 | 3.094 | 3.035 / 3.418 |
| A | MNIST | 旧跨帧 | 411,248 | 66.9 | 34.155 | 1.484 | 1.452 / 1.597 |
| A | MNIST | 新跨帧 | 407,312 | 50.8 | 33.424 | 1.450 | 1.399 / 1.682 |
| B | MNIST | 帧内 | 407,312 | 57.1 | 33.205 | 1.417 | 1.381 / 1.532 |
| B | MNIST | 新跨帧 | 407,312 | 51.0 | 32.749 | 1.392 | 1.352 / 1.478 |

A 组中 GPT 和 MNIST 的峰值中位数下降 10.2% 和 1.0%，同步整步时间中位数下降 1.7% 和 2.3%。两项中位数的改善均小于部分轮次之间的波动。GPT 冷步和两个样例的宿主 P95 上升，MNIST 的 P95 上升约 5%。计时有波动，池内计数支持减少分配查找工作量，无法单凭这些数据确定驱动耗时占比。

B 组两个样例的峰值中位数都与默认帧内策略相同。整步时间中位数下降约 0.2% 和 1.8%。每个样例第 220 步损失的打印值在各自对照组内一致。保留跨帧显式选择，命令仍按步录制。

### 复跑与验证

沿用 §4 的构建。用 `--frames` 选择跨帧策略，`--memory --frames` 将对照组改成帧内复用，并检查预热后槽分配数保持不变且命中数增长。

```sh
python -X utf8 research/training-step-graph/update.py --cpu --build build/g0-cpu --hundred --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --hundred --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-trace --trace --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --memory --frames
python -X utf8 research/training-step-graph/update.py --device "40HX" --build build/g0-rel-plain --memory --frames --compare-frames build/g0-previous
```

最后一条命令使用 A 组口径。在独立目录用相同的 Release 编译配置构建旧版，保留其测试程序及配套引擎动态库，传入该构建目录。两个程序共享预热的着色器磁盘缓存，脚本要求使用同一设备。

在 CPU 与 Vulkan 上，关闭融合和可复现模式都对照逐层训练做百步验证。加速模式使用同一加速策略下的帧内复用作百步基准，另按 §3 检查两步误差。探针统计 GPT、MNIST 每步派发数分别为 154、40。引擎测试覆盖环槽回绕、同批重复执行、隔八帧读取经过三次复用的激活和计划过期清理。关闭提前回收后再次运行 GPU 计划、整步更新和断点恢复测试，三项均通过。断点测试使用跨帧策略，按 §3 在新会话恢复。两种设备、两种样例的三组百步快照均与各自基准逐字节一致。
