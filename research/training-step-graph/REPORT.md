# 整步训练图 G0 · 原训练路径基线

在 AMD Radeon R5 240 上，小型 GPT 每次更新派发 **154 次**，MNIST MLP 派发 **40 次**。每轮预热 20 步、同步测量 200 步，三轮均摊步耗时的中位数分别为 **6.04 ms** 和 **2.49 ms**。两个模型各连续更新两步，重复运行得到的完整 Vulkan 快照逐字节相同。词表投影和因果注意力另有独立的数值校验。

[三轮明细、快照摘要与方法分类](baseline.json) · [GPT 第一步](gpt.A.csv) · [GPT 第二步](gpt.B.csv) · [MNIST 第一步](mnist.A.csv) · [MNIST 第二步](mnist.B.csv)

## 1. 固定样例与训练配置

只固定回归测试的初态、批次和计算顺序。用户仍可改变模型、数据、精度和优化器。测试侧的 [TrainingCase](../../src/step_graph/cases.hpp) 提供模型、批次和损失函数。[Run](../../src/step_graph/run.hpp) 调用现有训练会话、等待设备和记录结果。引擎无需知道模型名称。

| 条件 | GPT | MNIST MLP |
|---|---|---|
| 结构 | 1 个 block，宽 32，4 个头，前馈 64，词表 67，学习式位置编码，独立输出权重 | 784 → 32 → 10，隐藏层使用 LayerNorm 和 GeLU |
| 输入 | 每批 2 个序列，各 17 个位置 | 每批 4 张合成的 28 × 28 灰度图 |
| 损失 | 稀疏交叉熵，原地复用 logits，异步取回标量 | 稠密独热目标，交叉熵同步返回标量 |
| A → B | 改变 token、标签、掩码与文档边界，有效数 30 → 28 | 改变像素与类别，有效数 4 → 4 |
| 参数张量 | 22 | 6 |

双方均为 FP32、Adam、单微批，无裁剪、衰减、卸载或激活重算。学习率依次为 0.001 和 0.00025。初始化用种子 40 的确定性整数序列覆盖矩阵权重，保留工厂生成的常量偏置与归一化参数。A 和 B 形状相同，内容不同，第二步必须读取第一步更新的状态。

## 2. 两步结果与操作清单

| 任务 | CPU loss A → B | Vulkan loss A → B | 参数梯度最大绝对差 | 更新后参数最大绝对差 |
|---|---|---|---:|---:|
| GPT | 4.18188667 → 4.17715454 | 4.18188667 → 4.17715406 | 8.94e-8 | 2.10e-5 |
| MNIST | 2.26199007 → 2.39645076 | 2.26198959 → 2.39645052 | 4.02e-7 | 1.12e-8 |

每个样例在两个独立 Vulkan 进程中导出快照。两份训练样例还在探针构建导出快照，三份摘要一致。开启操作记录时另外核对每步 loss。CPU 与 Vulkan 的初态要求精确相同，参数跨后端容差为 5e-5，其他字段为 3e-6。后续同卡、同顺序重放仍要求逐字节相同。

[快照](../../src/step_graph/references.hpp)按字段写入名称、行列数和小端 FP32 值，包含初态、输入、标签、掩码、文档边界、有效计数、学习率、覆盖前 logits、损失梯度、更新前参数梯度、Adam 两个矩、参数、步数及清零后的梯度。单微批的损失函数已返回均值梯度，会话无需再次缩放。[独立校验](verify.py)从 logits 重算未除以有效数的梯度，再比较均值及乘回有效数的结果。未归一化值是公式参考，训练路径没有额外保存一份总和梯度。校验还逐元素重算两次 Adam 更新，检查每步只推进一次、参数发生变化、梯度全部清零。

[清单生成器](inventory.py)按公开方法名分类，重载按名称合并。72 项中 15 项为实测路径的录制候选，24 项留在图外，33 项应拒绝捕获。新增入口、缺失元数据、未知存储、上传目标不一致或错误写入顺序都会使检查失败。分类只说明 G0 已观察到的调用方式，后续捕获仍须校验每个变体的精度、形状、布局和别名。

| 步 | 清单行数 | 可录制候选 | 图外 | 设备派发 | 时间戳对 | 内核合计 ms |
|---|---:|---:|---:|---:|---:|---:|
| GPT A | 679 | 211 | 468 | 154 | 154 | 10.031 |
| GPT B | 677 | 210 | 467 | 154 | 154 | 5.163 |
| MNIST A | 183 | 54 | 129 | 40 | 40 | 1.494 |
| MNIST B | 183 | 54 | 129 | 40 | 40 | 1.476 |

清单中 `p.i`、`grad.i`、`m.i`、`v.i` 分别代表参数、梯度、一阶矩、二阶矩。临时存储记为 `tN`，井号后是版本，再跟形状与精度。每次新分配取得新编号，复用地址不会合并生命周期。按整块存储追踪，`alias` 表示同存储视图，`via=copy_from` 表示一次上传经过两层入口，只生成一个新版本。表达式属性包含结构键、输入视图、矩阵收缩信息、Fold 配置及运行时标量位型。入口次数保留转发调用，CSV 合并了上传，派发数来自设备命令。

1. GPT A 在 `ce.lossum` 读取 `t35#0`，随后 `ce.grad` 才把同一块存储改为 `t35#1`。反向读取新版本。
2. GPT 第一步经 `write` 上传五次，第二步四次。位置索引被缓存，文档边界仍需按批更新。异步回读分别占用槽 0、1。
3. 每步 Adam 只有一个局部表达式段，逐参数写入一阶矩、二阶矩和参数。段结束后按顺序清梯度。图外行包含同域导入和批次管理，不能用清单总行数估算 GPU 派发数。

## 3. 数学表达式

[现有实现](../../src/step_graph/expressions.hpp)与标准库双精度公式分别求值。下表给出 AMD Vulkan 相对公式的最大绝对误差，门槛均为 2e-6。

| 表达式 | 输入和边界 | 误差 |
|---|---|---|
| 词表投影和稀疏交叉熵 | 隐层 7，词表 37，34 个位置中 29 个有效。显式保留 logits 和原地复用各跑一次 | logits 为 0，loss 为 2.89e-7，输入梯度 4.91e-10，权重梯度 7.07e-9 |
| 缩放因果注意力 | 2 个序列，各 33 个位置。独立 Q、K、V 各占 4 个输入通道，补零投影到 12 维单头，缩放因子为 1/√12 | 输出 3.28e-8，Q 梯度 2.69e-8，K 梯度 3.44e-8，V 梯度 1.01e-7 |

投影测试要求显式 logits 保留完整，两个分支的损失和梯度相同。注意力测试用单位输出投影，把输入梯度的三个区块分别与独立 Q、K、V 梯度比较，逐行限制可见范围，覆盖两条序列的首尾。现有实现仍由开发者选择是否复用 logits、组织掩码和视图、保存反向所需数据，并在层内编写反向和归约。两组样例供后续自动微分、分块和编译器内部生成 Fold 时对拍。

## 4. 计时和内存

Windows x64，Clang 23.1.5，Ninja，Release，native 开启，LTO 关闭。设备为 AMD Radeon(TM) R5 240，Vulkan 1.2.170，AMD 驱动 22.6.1。引擎提交 `23771f4`。每轮独立进程、独立空内核缓存目录，使用相同初态并交替输入 A、B。

| 指标 | GPT | MNIST MLP |
|---|---:|---:|
| 首次同步更新，含首次 JIT | 11.387 s | 17.508 s |
| 三轮窗口均摊 ms/步 | 5.586 / 6.039 / 6.344 | 2.409 / 2.571 / 2.488 |
| 宿主提交路径 P50 / P95 | 5.692 / 7.423 ms | 2.437 / 2.891 ms |
| 同步窗口吞吐量 | 4,802 有效 token/s | 1,608 样本/s |
| 设备本地内存池保留量峰值 | 8 MiB | 20 MiB |

首次更新在引擎、模型和优化器建立后开始，包含在 20 步预热内。预热结束后等待设备。正式测量关闭所有探针，每轮 200 步，窗口末排空 loss 队列并读回最后一个参数以等待更新完成。吞吐量每轮按 5,800 个有效 token 或 800 张合成图计算。宿主分位数统计每次调用返回前的时间，含上传、必要等待和同步损失读取。除三轮明细外各列取对应指标的三轮中位数。

设备时间和显存另开探针进程测量。时间戳只在配对完整时求和，记录开销会影响结果。设备本地内存池从初始化起跟踪整块分配与释放，包含池内尚未使用的容量，未覆盖驱动、管线、进程外占用和其他非池分配。

## 5. 从零复现

在已初始化子模块的仓库根目录运行。需要 Clang GNU 驱动、CMake、Ninja、Vulkan SDK、可用的 shaderc 和 Python 3.10+。脚本只用 Python 标准库，固定样例无需下载数据。

```sh
cmake -S . -B build/g0-rel-plain -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DNN_ENABLE_NATIVE=ON -DNN_ENABLE_LTO=OFF -DNN_ENABLE_GPU=ON -DNN_ENABLE_TESTS=ON -DNN_ENABLE_PROBES=OFF -DNN_BUILD_TESTS=OFF -DNN_ENABLE_DOWNSTREAM_SMOKE=OFF
cmake -S . -B build/g0-rel-trace -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DNN_ENABLE_NATIVE=ON -DNN_ENABLE_LTO=OFF -DNN_ENABLE_GPU=ON -DNN_ENABLE_TESTS=ON -DNN_ENABLE_PROBES=ON -DNN_BUILD_TESTS=ON -DNN_ENABLE_DOWNSTREAM_SMOKE=OFF
cmake --build build/g0-rel-plain --target step_graph_test training_session_test
cmake --build build/g0-rel-trace --target step_graph_test step_trace_cpu_test step_trace_gpu_test
ctest --test-dir build/g0-rel-plain -R "step_graph|training_session" --output-on-failure
ctest --test-dir build/g0-rel-trace -R "step_graph|step_trace" --output-on-failure
python -X utf8 research/training-step-graph/test_baseline.py
python -X utf8 research/training-step-graph/baseline.py --device "R5 240" --check research/training-step-graph/baseline.json
```

换卡时修改 `--device` 并去掉 `--check`，用 `--out` 指定独立结果目录。默认写入 `build/g0-results/`。同设备复跑时 `--check` 对照完整 GPU 快照摘要。脚本在探针构建同时设置 `NN_STEP_TRACE=1` 和 `NN_PROFILE_TRACE`，原始 trace 含进程内存储标记，只留本地。正式计时进程清除继承的诊断开关。

另用本地 `datasets/mnist_data` 真实 CSV 做独立 CLI 验证。CPU 前 8,192 张训练两轮，10,000 张测试图准确率为 87.90% → 90.20%。重新加载模型后首张测试图识别为 7。CLI 初始化有随机性，这项只用于验证训练、保存和推理流程。

```sh
build/g0-rel-plain/mnist_train --arch mlp --layer-dims 784,32,10 --max-samples 8192 --epochs 2 --lr 0.001 --batch-size 64 --optimizer adam --shuffle-steps false --save build/g0-mnist.nnmodel
```

Windows 直接运行训练程序前，把构建目录下的 `engine` 子目录加入当前进程的 PATH。复跑脚本和 CTest 会自行设置。

## 6. G1 前向边界预检

前向段已接入可复现和加速两种策略。两步训练对照及多轮计时见[模式实测](MODES.md)。本报告的 G0 数值均以关闭前向录制为准。G1 新增 `try_begin_saved_expr` 作为段外准入检查，当前清单按方法名统计为 73 项。G0 的 72 项保留在原测量文件中。

用 `python research/training-step-graph/boundary.py` 读取本目录清单，或传入 `--source build/g0-results` 复核新生成的清单。脚本按张量首次出现的顺序分配局部编号，用进入前向时的版本作为相对零点。参数槽号、输入次序、原地写入、视图、形状、精度和表达式属性都参与 A、B 比较。[边界检查代码](boundary.py)

| 范围 | 除同域导入外的操作 | 反向还要读取的内部结果 | 其他阶段读取的结果 | 前向宿主写入 |
|---|---:|---:|---:|---:|
| GPT 第 0 个 block | 26 | 13 | 1 | 1 |
| MNIST MLP 全前向 | 5 | 4 | 1 | 0 |

两个样例的 A、B 结构分别一致。GPT 的 13 个结果已包含 block 输出，按存储版本去重后仍是 13 个。查询张量需要保存原地缩放后的版本。边界张量在每次前向时由宿主写入，形状为 1 × 136，捕获时必须为它留出动态绑定。MNIST 的分类输出另由损失消费。上述数量只覆盖清单中可见的跨段读取，后续还需在真实引擎上验证缓存所有权、逐位结果和派发数。

## 7. 实测边界

- 这是原路径的成本和正确性基线。未实现模型图捕获、自动微分、整步重放、自动分块、显存复用或自动调优，不能据此估算加速比或回本步数。
- 只有 AMD R5 240 完成上述正式计时。40HX 有早期功能验证，未做最终同口径计时。850M、V100 未测。跨厂商和不同驱动需分别复跑。
- 两步合成样例不衡量模型收敛。混合精度、多微批、跨步累积、共享权重和任意自定义回调仍需独立验收。G0 未改变用户的训练配置或默认执行路径。
