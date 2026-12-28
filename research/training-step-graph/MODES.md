# G1 前向分段的可复现模式和加速模式

在 AMD Radeon R5 240 上，小型 GPT 的每步 GPU 派发由 154 次降至可复现模式的 152 次和加速模式的 150 次。可复现模式的连续两步快照与原路径逐字节相同。加速模式的两步损失相同，参数最大绝对差约 1.90e-5。MNIST MLP 的两种模式都从 40 次降至 39 次，三份快照相同。[完整快照摘要与最大误差](modes.json)

## 1. 选择模式

用环境变量 `NN_CAPTURE_BLOCK` 选择前向策略。启动进程前设置，首次前向后固定。默认 `off`。设置 `repro` 保持分段归约顺序，设置 `fast` 允许改用单遍归约。两种模式均保留反向要读取的中间张量。操作示例见[快速上手](../../docs/usage/02-quickstart-train-infer.md#训练前向的数值模式)。

开关适用于经过检查的 FP32 纯表达式段。GPT 在注意力残差完成后录制归一化、前馈和第二次残差，编码器使用相同入口。顺序模型逐层询问是否仅生成新表达式结果，当前支持 Linear、LayerNorm、RMSNorm、GeLU、ReLU。CPU、不支持的层组合、混合精度和已有录制区段走原路径。共享 KV 跟随层、激活卸载、检查点开启的块也保留原有执行方式。

## 2. 逐字节验收与浮点误差

使用 [G0 的固定输入](REPORT.md#1-固定样例与训练配置) 跑不同批次和学习率的连续两次更新。所有数值必须有限，初始参数、步数、学习率、输入、标签、有效数和清零状态必须精确相同。独立复算交叉熵、梯度与两步 Adam。一阶矩和二阶矩分别校验。CPU 的三条完整输出流在同一构建中逐字节相同。

| FP32 字段 | 加速回归的最大绝对误差门槛 | GPT 两步实测 | MNIST 两步实测 |
|---|---:|---:|---:|
| 损失 | 2e-6 | 0 | 0 |
| logits | 3e-6 | 1.34e-7 | 0 |
| 损失对 logits 的梯度 | 2e-6 | 7.57e-10 | 0 |
| 参数梯度 | 2e-6 | 4.47e-8 | 0 |
| Adam 一阶矩 | 3e-7 | 5.59e-9 | 0 |
| Adam 二阶矩 | 1e-7 | 2.91e-11 | 0 |
| 更新后参数 | 5e-5 | 1.90e-5 | 0 |

门槛只针对这两个 FP32 样例。执行 220 步后，GPT 原路径与可复现模式的末步损失均为 0.656080842，加速模式为 0.656080902。MNIST 三种设置均为 0.376912296。脚本要求原路径与可复现模式的末步损失相等，加速模式绝对偏差上限为 1e-3。

真实 MNIST 另用训练集前 8,192 张、测试集 10,000 张，Vulkan、784 → 32 → 10、Adam、学习率 0.001、批量 64、固定批次顺序。两种模式训练两轮后准确率均为 90.20%，保存的模型文件 SHA-256 相同。重新加载后均将首张测试图判为 7。此项用于核对实际命令行流程，数据集和随机初态独立于固定回归。

用本地训练集运行真实图像回归时，分别在独立进程设置 `repro` 和 `fast`，用相同训练参数和独立输出路径重新训练。测试集与训练 CSV 由仓库的 MNIST 数据准备流程提供。

```powershell
foreach ($mode in 'repro','fast') {
    $env:NN_CAPTURE_BLOCK = $mode
    ./build/g0-rel-plain/mnist_train --gpu --arch mlp --layer-dims '784,32,10' --max-samples 8192 --epochs 2 --lr 0.001 --batch-size 64 --optimizer adam --shuffle-steps false --save "build/$mode.nnmodel"
}
Get-FileHash build/repro.nnmodel,build/fast.nnmodel
Remove-Item Env:NN_CAPTURE_BLOCK
```

## 3. 派发与耗时

Windows x64，Clang 23，Release，FP32。每个样例和模式各 9 轮，分三组，每组轮换 off、repro、fast 的运行顺序。每轮使用独立进程和空的应用内核缓存，在关闭探针的构建预热 20 步，测 200 步，窗口末同步。下表取每轮窗口均摊耗时的中位数。派发次数在单独的探针构建统计。[全部 54 个窗口](modes.csv)

| 任务 | 原路径 | 可复现 | 加速 |
|---|---:|---:|---:|
| GPT 每步派发 | 154 | 152 | 150 |
| GPT 毫秒/步 | 6.068 | 5.820 | 6.223 |
| MNIST 每步派发 | 40 | 39 | 39 |
| MNIST 毫秒/步 | 2.492 | 2.536 | 2.524 |

样例很小，计时容易受系统负载和首次编译影响。前六轮使用初版，最后三轮增加了可复现策略的变体完整性检查，跳过加速路径不使用的分段归约编译。校验构建在修改前后给出相同的张量摘要与派发数。原路径中 GPT 有一轮 25.44 ms/步，MNIST 有一轮 17.13 ms/步，汇总保留全部轮次。六轮和九轮统计中加速模式的 GPT 步耗时相对原路径方向发生变化。小型 GPT 在此设备优先选 `repro`，MNIST 可继续使用 `off`。换形状或设备后应重测。

## 4. 实现与复跑

主仓和引擎子模块应一起重新构建。试验读数来自同一卡和普通确定性矩阵乘配置。可复现验收时保持原子累加实验关闭，并固定输入顺序、批次、缓存开关、构建和驱动。首次更新包含编译，在只训练几步的任务上会影响总耗时。运行时开关的数值和训练配方分别管理。

模型声明一段纯表达式计算，引擎按算子依赖选择融合。录制过程保留前向各成员的存储，反向复用这些激活。可复现模式在矩阵乘切分 K 维时先写部分和，再按原有顺序归约并写回所有输出。缺少配套变体时，按原成员执行。加速模式允许同一核内完成累加及尾链。计划缓存把策略纳入键，防止切换后复用错误计划。这里复用的是表达式融合计划，当前每次前向仍要构造表达式段。

准备[两套 Release 构建](REPORT.md#5-从零复现)并重编主仓与引擎。双精度公式参考只用于验收，训练使用 FP32。将设备参数换成本机的 Vulkan 设备名称子串。

```sh
python -X utf8 research/training-step-graph/test_baseline.py
python -X utf8 research/training-step-graph/capture.py --device "R5 240"
python -X utf8 research/training-step-graph/capture.py --plain --build build/g0-rel-plain --device "R5 240" --out build/g1-release
python -X utf8 research/training-step-graph/capture.py --cpu --plain --build build/g0-rel-plain --out build/g1-cpu
python -X utf8 research/training-step-graph/capture.py --bench --build build/g0-rel-plain --device "R5 240" --out build/g1-timing
```

每次计时命令产生三轮原始记录。可用 `--case gpt` 或 `--case mnist` 单独测试。每个进程保持同一张卡，计时隔离应用缓存。跨卡、换驱动、含随机层和非确定性原子归约的路径需分别验收。G1 余项包括注意力和嵌入的段间依赖、完整反向捕获及故障注入。
