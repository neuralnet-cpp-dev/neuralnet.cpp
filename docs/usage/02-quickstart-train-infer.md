# 快速上手：训练与推理

> **读者**：要用本库跑训练/推理的调用者。总索引见 [`../README.md`](../README.md)；历史归档在 [`../history/history.md`](../history/history.md)。
> **一句话结论**：训练走 CLI（`text_train <dataset.nndataset>` / `mnist_train`）或库层 `nn::TextTrainer`，推理走 `text_infer` / `mnist_infer`；模型文件是 v8 单格式双角色——`*.nnmodel`（推理）与 `*.nnckpt`（训练断点），C++ 示例里每个 `Result` 都必须解包再解引用。
> **状态**：现行。

---

## 前置条件

**构建项目：**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

**数据准备：**

MNIST 数据不随仓库分发：从
[Releases](https://github.com/EthanPeng-2048/neuralnet.cpp/releases) 下载 `mnist_data`
压缩包，解压到 `datasets/mnist_data/`（`train.csv` / `test.csv`）。
GPT 训练需要一份文本语料（如 `datasets/llm_corpus.txt`，用 `scripts/download_*.py` 拉取）。

---

## 训练前向的数值模式

在启动训练程序前设置 `NN_CAPTURE_BLOCK`，进程在首次前向时读取一次。适用范围为 Vulkan FP32 的前馈残差段，以及由 Linear、LayerNorm、RMSNorm、GeLU、ReLU 组成的顺序模型。CPU 和超出支持范围的段使用原执行路径。

| 取值 | 如何选择 |
|---|---|
| `off`（默认） | 沿用当前执行顺序，作为对拍基准 |
| `repro`（可复现） | 合并符合条件的操作并保持矩阵乘的分段累加顺序。在相同设备、驱动、构建、输入及初态下逐字节验收 |
| `fast`（加速） | 允许矩阵乘改变求和次序，减少小矩阵的派发。接受浮点舍入差异，用实际步耗时和损失选择 |

PowerShell 示例

```powershell
$env:NN_CAPTURE_BLOCK = "repro"
./build/mnist_train --gpu --epochs 2
$env:NN_CAPTURE_BLOCK = "fast"
./build/mnist_train --gpu --epochs 2
Remove-Item Env:NN_CAPTURE_BLOCK
```

在 Bash 中可用 `NN_CAPTURE_BLOCK=fast ./build/mnist_train --gpu --epochs 2`。同一个开关也适用于 `text_train`。比较两种模式时应复用同一初始权重和批次。固定样例、数值门槛与各轮读数见[两种模式对照](../../research/training-step-graph/MODES.md)。

## MNIST 手写数字识别

### 训练

```bash
# MLP 架构（默认）
./build/mnist_train --epochs 10 --lr 0.001 --optimizer adam

# Transformer (ViT) 架构
./build/mnist_train --arch transformer --epochs 20 --lr 0.001

# 使用 Vulkan GPU 加速
./build/mnist_train --gpu --epochs 10

# 多卡机器：手动指定计算设备（默认自动按"独显优先 + 驱动 apiVersion"选卡）
#   索引形式（枚举索引，见初始化时打印的 GPU 名或错误里列出的候选）
./build/mnist_train --gpu 2 --epochs 10
#   名称子串形式（--gpu= 写法，避免与位置参数歧义）
./build/mnist_train --gpu=NVIDIA --epochs 10

# 恢复训练
./build/mnist_train --resume mnist_model.nnmodel --epochs 5

# 快速测试（限制样本数）
./build/mnist_train --max-samples 1000 --epochs 3
```

**完整参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--arch` | `mlp` | 架构：`mlp` / `transformer` / `cnn` |
| `--resume <path>` | 无 | 从已有模型恢复训练；显式指定的文件缺失或无效时直接报错，不自动新训 |
| `--save <path>` | `mnist_model.nnmodel` | 模型保存路径 |
| `--dataset <path>` | `datasets/mnist_data` | 数据集目录 |
| `--epochs <n>` | `10` | 训练轮数 |
| `--lr <lr>` | `0.001` | 学习率 |
| `--batch-size <n>` | `64` | 批大小 |
| `--optimizer <name>` | `adam` | 优化器：`sgd`/`sgd_momentum`/`adam`/`adamw`/`adamwquant`/`adamwint8`/`muon` |
| `--gpu <索引>` / `--gpu=<名称>` | 禁用 | 启用 Vulkan GPU 加速；可选指定计算设备（索引如 `2`，名称子串如 `--gpu=40HX`/`--gpu=NVIDIA`） |
| `--max-samples <n>` | 全部 | 限制训练样本数 |
| `--norm <type>` | `auto` | 归一化类型：`auto` / `layernorm` / `rmsnorm` / `batchnorm`（三架构通用；`auto` = 按架构：MLP/ViT = layernorm、CNN = batchnorm） |
| `--norm-place <where>` | `auto` | 归一化挂载：`auto` / `none` / `conv` / `head` / `both`（CNN）、`final`（ViT）；`auto` = 按架构：CNN = `conv`、ViT = `final`；`none` = 不额外添加（旧模型文件缺该键即此值，参数布局与旧实现一致），MLP 只接受 `none`/`auto` |

### 推理

推理入口接受**单张** CSV（`784` 像素一行）。用 GUI 的**手写板**画一个数字、
或自己导出一张 CSV 即可，无需预先准备测试图。

```bash
# 使用已训练的模型推理（图片路径是位置参数）
./build/mnist_infer my_digit.csv --model mnist_model.nnmodel
```

---

## GPT 文本生成

### 准备数据集（dataset_gen）

训练数据统一为 `.nndataset` 文件：token 流、词表、loss 掩码、test 子集都在**生成期**
定好并嵌入数据集（设计见 `docs/internal/19-unified-dataset.md`）：

```bash
# 先训词表（tokenizer_train），再打包数据集（dataset_gen）
./build/tokenizer_train datasets/llm_corpus.txt --vocab-size 10000 --output my_bpe.nnvocab
./build/dataset_gen datasets/llm_corpus.txt --vocab my_bpe.nnvocab -o llm.nndataset

# 对话 SFT：生成期写 assistant 掩码（--loss-scope assistant）；
# 可选第二输入 → test 子集（每 epoch 末自动评估 test loss）
./build/dataset_gen dialogs.txt --vocab my_bpe.nnvocab -o dialogs.nndataset \
    --loss-scope assistant --test dialogs_eval.txt
```

### 训练

```bash
# 基础训练
./build/text_train datasets/llm.nndataset --epochs 10 --lr 0.001

# 自定义模型大小
./build/text_train datasets/llm.nndataset \
    --d-model 256 --num-heads 8 --num-layers 6 --d-ff 1024 \
    --seq-len 512 --batch-size 16 --epochs 20

# 混合注意力，前两层 RLA，第三层 Full，第四层复用第三层的 K/V
./build/text_train datasets/llm.nndataset --num-layers 4 --positional-encoding rope --arch-layout rla,rla,own:0,share

# 受限上下文：第一层 Full 用 128 滑窗，其余三层全上下文
./build/text_train datasets/llm.nndataset --num-layers 4 --positional-encoding rope \
    --arch-layout "own:0@128,own:0,own:0,own:0"

# 使用 Muon 优化器
./build/text_train datasets/llm.nndataset --optimizer muon --lr 0.002

# 恢复训练（.nnckpt = 断点续训：形状/配方/计数器由断点决定，禁止再给 --epochs/--lr 等；
#           .nnmodel = warm start：CLI 全权）
./build/text_train datasets/llm.nndataset --resume gpt_model.nnckpt
```

**完整参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `<dataset.nndataset>` | 必需 | 数据集文件路径（dataset_gen 生成；词表/loss 掩码/test 子集随数据集） |
| `--save <path>` | `gpt_model.nnmodel` | 推理模型保存路径（`.nnmodel`，不含训练参数） |
| `--resume <path>` | 无 | 从模型文件恢复训练：`.nnckpt` = 断点续训（形状/配方/计数器由断点决定）；`.nnmodel` = warm start；显式文件缺失或无效直接报错，不静默新训 |
| `--epochs <n>` | `10` | 训练轮数 |
| `--lr <lr>` | `0.001` | 学习率 |
| `--batch-size <n>` | `32` | 批大小 |
| `--seq-len <n>` | `256` | 序列长度 |
| `--optimizer <name>` | `adam` | 优化器 |
| `--weight-decay <w>` | `0.01` | AdamW 权重衰减 |
| `--beta1 <b>` / `--beta2 <b>` | `0.9` / `0.999` | Adam/AdamW 动量衰减（LLM 预训练常取 β2=0.95） |
| `--max-steps <n>` | `0` | 本次运行最多训练多少 step 后停止并保存（0=不限；吞吐实测/分段跑） |
| `--d-model <n>` | `128` | 模型维度 |
| `--num-heads <n>` | `4` | 注意力头数 |
| `--num-layers <n>` | `4` | Transformer 层数 |
| `--d-ff <n>` | `512` | FFN 中间维度 |
| `--gpu <索引>` / `--gpu=<名称>` | 禁用 | 启用 Vulkan GPU 加速；可选指定计算设备（索引如 `2`，名称子串如 `--gpu=40HX`/`--gpu=NVIDIA`） |
| `--log-interval <n>` | `50` | 日志间隔 |
| `--data-mode <mapped\|materialize>` | `mapped` | 语料取数后端：`mapped` = 只读映射直读（打开 O(1)、不整段物化）；`materialize` = 整段常驻（映射不可用的环境：网络盘 / 加密或压缩卷） |
| `--prefetch-lookahead <n>` | `4` | 后台预取步数（提前装配未来 n 步的 micro-batch）；`0` = 每步同步装配 |

> 词表、loss 范围（`all`/`assistant`）、test 子集都随数据集（生成期定好），
> 不再是 `text_train` 的选项；窗口化（`--seq-len`/`--stride`）仍属训练策略，
> 由库层 `TextSampleSet` / `TextTrainer` 承担；`batch` 指 global batch，
> `step = ceil(样本数/global_batch_size)` 是一次 optimizer update。
>
> 数据集身份（整文件 `sha256`）只在**续训门禁**与**写断点状态段**时要：前者在
> 续训启动时算，后者交给后台线程（首次写 `.nnckpt` 前取结果）；既续训也不写断点
> 的运行完全不哈希，20 GB 语料也不会上来先等几分钟。

逐层排布按从输入到输出的顺序填写，每层一项。`own:0` 表示全头 Full Attention，
`own:N` 让 Full 使用 N 个 KV 头（N 必须整除注意力头数），`share` 沿用上一层的 Full KV 组。
`rla` 使用独立的线性注意力状态，要求 RoPE、偶数每头维度和非三值权重。
首层和 RLA 后一层不能是 `share`。含 `share` 时关闭梯度检查点。自定义排布和
`--cla-group` 分组互斥。CLA 或逐层排布 share 的共享 K/V 与激活卸载不兼容，开启会报错；模型和断点会保存排布字符串（含 `@` 上下文后缀），推理及断点续训无需重填。
新训练统一用逐层排布。为兼容旧脚本，`--model rapt` 会展开成全 RLA 排布并启用 RoPE。

每层条目还可以追加 `@` 后缀指定**上下文策略**：`own:N@window`（纯滑窗）或
`own:N@window:prefix:stride`（自定义组合）。`@window` / `@window:prefix:stride` 与注意力机制
（Full / RLA）可以独立设置，例如 `rla@128,own:0@256:4:64,share@32,own:0`。

三种上下文字段的语义：

| 写法 | 字段 | 语义 |
|------|------|------|
| `@N` | window=N | 只访问最近 N 个 token（含当前 token），更早的不可见 |
| `@N:P:S` | prefix=P | 开头 P 个 token 永久保留（Attention Sink），不受滑窗淘汰 |
| `@N:P:S` | stride=S | 每隔 S 个 token 保留一个全局锚点（S>=2 才有意义；S=1 等价于全上下文；S=0 表示不保留任何锚点） |

边界与口径：

- **window 的生效条件**：window 没有整除约束，但须 < `--seq-len` 才生效；window >= 序列长度
  等同全上下文（此时不施加任何限制）。
- Full 可与 ALiBi 一起使用。RLA 依然要求 RoPE。窗口、前缀和锚点取并集，因果约束和文档边界始终优先。
  位置从当前序列的 0 开始，超出模型序列长度后随生成窗口重建，前缀不会跨重建永久保留。
  **文档边界（doc 掩码）只在训练端施加**：增量解码不做 doc 掩码，带 doc 的 batch>1 生成
  与训练不一致，请避免对带文档边界的数据做生成。
- **超过 `--seq-len` 的生成是近似语义**：总序列长度达到 `--seq-len` 时 KV cache 清零并以
  最近 `seq_len-1` 个 token 重建；此时 **Sink 前缀 / 周期锚点的真实内容不保留**（pinned 槽
  被重建 token 占据）。纯 `@window` 策略重建前后大体等价；`@N:P:S` custom 策略建议
  `prompt + max_new_tokens ≤ --seq-len`（完整支持列入后续版本）。
- 训练时，Full 在长度至少 64 且缓存容量不超过序列一半时按块取可见键，其余情况由融合计算施加掩码。
  RLA 全上下文沿用前缀扫描，受限上下文按块对可见键做线性归一化。
- 增量解码使用环形 KV 缓存，前缀和周期锚点单独保留。CLA 组成员策略不同时共享完整缓存，
  各自按可见位置读取。全上下文 RLA 只需固定大小的递归状态，改为滑窗可能增加缓存。

### 推理

```bash
# 单次生成
./build/text_infer --model gpt_model.nnmodel --prompt "Once upon a time" --max-tokens 200

# 交互模式
./build/text_infer --interactive

# 调节温度（0=贪心，>1=更随机）
./build/text_infer --model gpt_model.nnmodel --prompt "Hello" --temperature 0.8

# 采样截断 + 可复现（同 seed 同 prompt ⇒ 同输出）
./build/text_infer --model gpt_model.nnmodel --prompt "Hello" --seed 7 \
    --top-k 40 --top-p 0.9 --repeat-penalty 1.2

# 多轮对话（历史自带：GUI 的「💬 发送（多轮）」发的就是这条形状）
./build/text_infer --model gpt_model.nnmodel --seed 7 \
    --turn user:"你好" --turn assistant:"你好！有什么可以帮你的？" --turn user:"再讲一遍" \
    --reply-out reply.txt

# 使用 GPU
./build/text_infer --model gpt_model.nnmodel --gpu --prompt "Hello"
```

**完整参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model <path>` | `gpt_model.nnmodel` | 模型文件路径 |
| `--vocab <path>` | `bpe_vocab.nnvocab` | 词表 `.nnvocab` 路径（仅模型未嵌入时） |
| `--prompt <text>` | `Hello` | 输入提示文本 |
| `--interactive` | 禁用 | 交互式生成模式（**多轮**：上下文累积保留，输入 `quit`/`exit` 退出） |
| `--turn <role>:<text>` | 空 | 追加一轮对话历史（`role` = `user`/`assistant`，**可重复**）。给了它即进入多轮对话模式：按词表的对话标记拼 prompt（`BOS<|system|>…<|user|>…<|end_of_user|><|assistant|>`），**末条必须是 `user`**（模型回答的就是这一轮）；角色必须 user/assistant 交替 |
| `--reply-out <path>` | 空 | 多轮模式：把本轮回复（纯文本）另写一份到该文件（GUI 靠它取回复，不解析日志） |
| `--system <text>` | `你是一个有用的AI助手。` | 对话模式的系统提示（`--turn` 与 `--interactive` 共用） |
| `--max-tokens <n>` | `200` | 最大生成 token 数 |
| `--temperature <t>` | `1.0` | 温度参数（0=贪心） |
| `--top-k <n>` | `0` | top-k 截断：只保留概率最高的 n 个候选（0=关闭） |
| `--top-p <f>` | `1.0` | top-p 核采样阈值（0<f<=1；1.0=关闭） |
| `--repeat-penalty <f>` | `1.0` | 重复惩罚（>1 抑制重复；1.0=关闭） |
| `--repeat-window <n>` | `0` | 重复惩罚只看最近 n 个 token（0=全部上下文） |
| `--seed <n>` | 空 | 随机种子（给了就固定种子 ⇒ 同 prompt 输出可复现） |
| `--gpu <索引>` / `--gpu=<名称>` | 禁用 | 启用 Vulkan GPU 加速；可选指定计算设备（索引如 `2`，名称子串如 `--gpu=40HX`/`--gpu=NVIDIA`） |
| `--show-tokens` | 禁用 | 显示 token ID（调试） |

采样顺序固定为：重复惩罚 → 温度 → top-k → top-p（核采样，保留集内重新
归一化）→ softmax → 采样/贪心；全部开关关闭时与旧版（仅 temperature）
输出**逐位一致**（`sampling_test` 锁这条等价性）。`--temperature 0` 与
`--top-k 1` 都是贪心（等价）。

**多轮对话（连续 N 轮不丢上下文）**：每轮把**整段历史**编进 prompt —— 第 N 轮
的 prompt 以第 N-1 轮的 prompt 为**逐 token 前缀**（`chat_prompt_test` 锁这条
不变式），历史因此不会"每轮从零起算"。两条用法：

- `--interactive`：一个进程内跑完整场对话，历史留在进程里；助手轮用**生成的原
  token** 回灌（不经 decode → encode 往返），超 `seq_len` 时打印丢弃了哪几轮。
- `--turn … --reply-out …`：**一次一问、历史由调用方自带**（脚本 / GUI 用）。
  每次进程只回答最后一轮，回复同时打印并写进 `--reply-out`；上下文接续由调用方
  把上一轮的回复作为 `--turn assistant:<text>` 传回来。GUI 的「💬 发送（多轮）」
  就是这个形状。

两种用法共用同一条 prompt 构建（`Tokenizer::chat_prompt`）：对话词表下套标记模板，
超 `seq_len` 时**从最旧的一问一答开始整轮丢弃**（system 块与末轮恒保留，标记结构
不破）；无对话标记的词表退化为轮次文本按换行相接。多轮模式与 `--prompt`、
`--interactive` **互斥**（显式给出即报错），形状不合法（`role` 写错 / 不交替 /
末条不是 `user`）同样报错，不静默降级。

---

## 分词器

### 训练分词器

```bash
# 训练 BPE 分词器（预分词默认自动并行，可使用全部核心）
./build/tokenizer_train datasets/llm_corpus.txt --vocab-size 10000 --output my_bpe.nnvocab

# 训练 CharBPE 分词器（字符级，适合中文）
./build/tokenizer_train datasets/llm_corpus.txt --tokenizer charbpe --vocab-size 10000 --output my_charbpe.nnvocab

# 强制顺序预分词（--threads 1）或指定并行度（--threads 4）
./build/tokenizer_train datasets/llm_corpus.txt --threads 1 --output seq.nnvocab
```

`--threads`：预分词并行线程数，`0`=自动（默认，使用线程池全部核心），`1`=顺序，`>1`=指定并行度（上限为线程池大小）。并行预分词与顺序执行结果完全一致（词表逐字节相同）。

词表输出为 `.nnvocab`（kvrec v2 二进制自描述格式）。**旧 JSON 词表不直读**，
迁移用 `./build/dataset_convert vocab old.json -o old.nnvocab`。

### 分词器推理

```bash
# 编码文本
./build/tokenizer_infer --vocab gpt_bpe.nnvocab --encode "Hello world"

# 解码 token IDs
./build/tokenizer_infer --vocab gpt_bpe.nnvocab --decode "72,101,108,108,111"

# 编码整个文件（长文本自动保序并行编码，可用 --threads 指定并行度）
./build/tokenizer_infer --vocab gpt_bpe.nnvocab --encode-file corpus.txt --threads 8
```

`--threads`：单次 encode 的并行度，`0`=自动（默认，使用线程池全部核心），`1`=顺序，`>1`=指定并行度（上限为线程池大小）。**任意并行度下输出与顺序执行逐字节一致**（按空白安全切分点分段、段内并发编码、按段序拼接）；文本小于 256 KiB 或找不到切分点时自动回退顺序路径。

### 支持的分词器类型

| 类型 | `.nnvocab` 的 `"type"` 字段 | 说明 |
|------|---------------------|------|
| BPE | `"bpe"` | Byte-Pair Encoding |
| CharBPE | `"char_bpe"` | 字符级 BPE |

V4 及以上格式的模型文件会自动嵌入分词器，推理时无需单独指定 `--vocab`——
**v5 及以下模型内嵌的是 JSON 词表（照常读取），v6 起内嵌 `.nnvocab` kvrec**
（按模型版本分派，旧模型零破坏）。

---

## C++ API 编程训练

### MNIST MLP 训练

```cpp
#include <neuralnet.cpp/nn.hpp>
#include <neuralnet.cpp/model_serialization.hpp>
#include <neuralnet.cpp/domain_mnist.hpp>

int main() {
    auto engine_owner = nn::create_cpu_engine();
    nn::ComputeEngine& engine = *engine_owner;

    // 1. 构建模型（使用工厂函数，自动创建同设备权重）
    nn::Model model = EX_UNWRAP(nn::build_mnist_mlp_model(engine));

    // 2. 优化器（名字不合法/未知 → 错误通道，消息带 nn::optimizer_names()）
    auto optimizer = EX_UNWRAP(nn::create_optimizer(
        "adam", engine,
        model.parameters(), model.param_gradients(),
        0.001,  // lr
        0.01    // weight_decay
    ));

    nn::CrossEntropyLoss loss_fn;

    // 3. 加载数据集（CSV 格式）
    // ... 假设已有 train_images (N×784) 和 train_labels (N×1) ...

    const std::size_t batch_size = 64;
    const std::size_t epochs = 10;

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        nn::Scalar epoch_loss = 0;

        for (std::size_t batch = 0; batch < num_batches; ++batch) {
            // 清零梯度
            EX_UNWRAP(optimizer->zero_grad());

            // 准备 batch 数据 (784, batch_size)
            nn::Matrix x_batch = /* ... */;
            nn::Matrix y_onehot = /* ... (10, batch_size) ... */;

            // 上传到引擎
            nn::Tensor input  = EX_UNWRAP(engine.from_matrix(x_batch));
            nn::Tensor target = EX_UNWRAP(engine.from_matrix(y_onehot));

            // 前向传播（forward 返回 Result<Tensor>，loss 返回 Result<Scalar>）
            nn::Tensor out  = EX_UNWRAP(model.forward(input));
            nn::Scalar loss = EX_UNWRAP(loss_fn.forward(engine, out, target));

            // 反向传播
            nn::Tensor grad = EX_UNWRAP(loss_fn.backward());
            EX_UNWRAP(model.backward(grad));

            // 参数更新
            EX_UNWRAP(optimizer->step());

            epoch_loss += loss;
        }

        std::cout << "Epoch " << epoch + 1
                  << "  loss=" << epoch_loss / static_cast<nn::Scalar>(num_batches) << "\n";
    }

    // 4. 保存模型（MLP 的 spec 直接构造：type + layer_dims；无 make_mlp_spec 工厂）
    //    默认 role = ModelRole::Model → 推理角色（*.nnmodel）；训练断点写 ModelRole::Checkpoint（*.nnckpt）
    nn::ModelSpec spec;
    spec.type = nn::ModelType::MLP;
    spec.layer_dims = {784, 512, 256, 128, 64, 10};
    EX_UNWRAP(nn::save_model("mnist_model.nnmodel", model, spec));
}
```

### GPT 文本生成训练

训练入口用库层训练工厂 `nn::TextTrainer`：**Dataset →（内部切样本）→ global/micro batch →
TrainingSession**。`TextTrainConfig` 是训练配方唯一真源；epoch×step 循环、shuffle、global→micro
切分、lr 调度、测试评估、断点状态在 Trainer；Session 内置 micro-batch 梯度累积并完成 update。

```cpp
#include <neuralnet.cpp/nn.hpp>
#include <neuralnet.cpp/dataset.hpp>
#include <neuralnet.cpp/text_trainer.hpp>

int main() {
    auto engine_owner = nn::create_cpu_engine();
    nn::ComputeEngine& engine = *engine_owner;

    // 1. 打开数据集（词表 / loss 掩码 / test 子集都在数据集内）
    auto dataset_owner = EX_UNWRAP(nn::Dataset::open("llm.nndataset"));
    const nn::Dataset& dataset = *dataset_owner;
    auto tokenizer = EX_UNWRAP(nn::load_tokenizer_from_kvrec(dataset.vocab_kvrec()));

    // 2. 构建 GPT 模型（vocab_size 来自数据集内嵌词表）
    nn::Model model = EX_UNWRAP(nn::build_gpt_model(
        engine,
        tokenizer->vocab_size(),
        128,    // d_model
        256,    // seq_len
        4,      // num_heads
        512,    // d_ff
        4       // num_layers
    ));

    // 3. 训练配方 + Session（Model + Optimizer + update state）
    nn::TextTrainConfig recipe;
    recipe.seq_len      = 256;
    recipe.batch_size   = 32;        // 理论 global batch
    recipe.accum_steps  = 4;         // 实际 micro-batch = 8
    recipe.epochs       = 10;
    recipe.lr           = 0.001f;
    recipe.lr_schedule  = "cosine";
    recipe.max_norm     = 1.0f;      // 梯度裁剪（0 = 不裁剪）

    nn::TrainingConfig scfg;
    scfg.optimizer      = "adamw";
    scfg.lr             = recipe.lr;
    scfg.weight_decay   = recipe.weight_decay;
    scfg.clip_grad_norm = recipe.max_norm;   // 必须与配方一致（Trainer 前置校验）
    scfg.grad_accum_steps = recipe.accum_steps;
    nn::TrainingSession session =
        EX_UNWRAP(nn::TrainingSession::create(std::move(model), scfg));

    // 4. 数据集直连训练工厂：内部建 TextSampleSet（样本 = seq_len 窗口）并跑 epoch × step
    auto trainer = EX_UNWRAP(nn::TextTrainer::create(std::move(session), dataset, recipe));
    nn::TextTrainReport report = EX_UNWRAP(trainer.fit());
    std::printf("steps=%zu samples=%zu final_lr=%.3e\n",
                report.steps_executed, report.samples_executed,
                static_cast<double>(report.final_lr));

    // 5. 保存：用 nn::save_model(..., nn::ModelRole::Model) 写 .nnmodel；
    //    训练断点（.nnckpt）由 TextTrainerHooks::on_checkpoint 落盘。
    //    现成 CLI 见上面的 text_train（--save 默认 gpt_model.nnmodel / --save-interval 写 .nnckpt）。
}
```

> **单位约定**：`.nndataset` 的存储单位是 **doc**；训练单位是 **样本**（`seq_len` 窗口，
> 可跨 doc 边界）；`batch_size` 是一次 update 的理论 global batch，
> `micro_batch_size = batch_size / accum_steps`；`step = ceil(样本数 / batch_size)` 按 update 计
> （`TextSampleSet::steps_per_epoch(global_batch_size)`）——`steps_per_epoch` **不是** CLI 旗标，
> 也不再由调用方手算。已切好样本集时用高性能入口
> `TextTrainer::create(session, train_set, test_set, recipe)`；样本集 /
> batch 装配接口见 [`../development/02-cpp-api-manual.md`](../development/02-cpp-api-manual.md) §13.3。

### GPT 推理（自回归生成）

```cpp
#include <neuralnet.cpp/nn.hpp>
#include <neuralnet.cpp/model_serialization.hpp>
#include <neuralnet.cpp/domain_gpt.hpp>

int main() {
    auto engine_owner = nn::create_cpu_engine();
    nn::ComputeEngine& engine = *engine_owner;

    // 1. 先读文件头拿 spec → 按 spec 建模型 → 再载入参数
    //    （v8 单格式双角色：role == Model 即推理角色，用 inference_only 构建可省掉三值层的 f32 latent）
    nn::ModelSpec spec = EX_UNWRAP(nn::peek_any_model_spec("gpt_model.nnmodel"));
    nn::Model model = EX_UNWRAP(nn::build_gpt_model_from_spec(
        engine, spec, nn::PrecisionProfile{}, /*inference_only=*/true));
    std::uint32_t model_version = 0;
    std::string embedded_vocab = EX_UNWRAP(
        nn::load_model("gpt_model.nnmodel", model, &model_version));
    // 内嵌词表按模型版本分派（v5 及以下 JSON / v6 起 .nnvocab kvrec）
    std::unique_ptr<nn::Tokenizer> tokenizer = EX_UNWRAP(
        nn::load_tokenizer_from_model_blob(embedded_vocab, model_version));

    // 2. 编码提示文本（encode/decode 不返回 Result）
    std::vector<std::size_t> prompt_tokens = tokenizer->encode("Once upon a time");

    // 3. 自回归生成：GPTModel::generate 已封装逐 token 前向 + host 侧采样
    //    （temperature / top-k / top-p / 重复惩罚 / 固定种子见 nn::SamplingConfig）
    auto& layer_ref = model.layer_at(0);
    auto* gpt = dynamic_cast<nn::GPTModel*>(&layer_ref);
    if (gpt == nullptr) return 1;   // RAPT 模型改用 nn::RAPTModel::generate

    nn::SamplingConfig sc;
    sc.temperature = 1.0f;
    sc.has_seed = true;
    sc.seed = 1234;                 // 同 seed 同 prompt ⇒ 同输出

    const std::size_t max_new_tokens = 200;
    std::vector<std::size_t> generated = EX_UNWRAP(
        gpt->generate(engine, prompt_tokens, max_new_tokens, sc, tokenizer->eos_id()));

    // 4. 解码输出
    std::string output = tokenizer->decode(generated);
    std::cout << output << "\n";
}
```

> 注意 `max_new_tokens` 与 `seq_len` 的关系由模型内部的滑动窗口裁剪处理，调用方不必手工拼
> `(seq_len, 1)` 输入；需要逐 token 自己控制采样/回灌时（如多轮对话）见
> [`../development/02-cpp-api-manual.md`](../development/02-cpp-api-manual.md) §14。

---

## 训练监控

### 控制台输出

训练过程中会打印：

```
[Step 50]  loss=2.345  lr=0.001000
[Step 100] loss=1.987  lr=0.001000
[Step 150] loss=1.654  lr=0.001000
...
```

### 模型保存格式

当前写出格式 = **v8**，且是**一份格式、两种角色**：

| 角色 | 扩展名 | 内容 |
|------|--------|------|
| `nn::ModelRole::Model`（推理） | `*.nnmodel` | 三值层写**打包形态**（盘上 base-3 1.6 bpw + 逐行尺度 τ），无 f32 latent；训练状态段必须为空 |
| `nn::ModelRole::Checkpoint`（训练断点） | `*.nnckpt` | 三值层写 f32 latent，并携带训练状态段（计数器 / 优化器 `t` / 训练配方含精度四槽 / 数据集身份） |

文件布局：`[magic][version=8][precision][role 1B][spec: KeyValueRecord]` → 参数区（**参数级 `kind`** 条目，Dense / TernaryLatent / TernaryPacked2 / TernaryPacked3）→ role 门控的训练状态段（Model 角色写 0 长度）→ 文件尾 `[sha256 32B]["NNEND" 5B]` 整文件校验和（role 字节与校验和分别自 v7 / v8 起存在）。

- `save_model(filename, model, spec, tokenizer_data = {}, role = ModelRole::Model, ckpt = {})` 统一写 v8；`load_model` / `verify_model_integrity` 先校验尾部校验和（截断/损坏明确报错）。
- 读盘兼容：v4/v5/v6/v7 老文件仍可读（v7 及以下无状态段 ⇒ 冷启动语义；v7 及以下无尾部标记，`load_model` 不做整文件校验）。
- `.nnmodel` 载入意图：默认 `nn::WeightLoadIntent::Inference`（部署只读态）；续训 / SFT 传 `Trainable`（按文件 τ 反量化成 f32 latent，可反向、可更新）。
- 规格头为长度前缀 KeyValueRecord（自描述、无偏移量假设）；版本默认值表保证字段缺失时回落默认（如 `norm_type` 缺失 → LayerNorm）；**例外：`norm_place` 缺失 → `None`（不额外加归一化）而非架构默认**，以保证旧 checkpoint 的参数布局逐位一致。
- 模型推理时无需单独指定 `--vocab`（嵌入词表随模型保存；未嵌入时 `text_infer --vocab` 指向 `.nnvocab`）。

---

## 图形化界面 (GUI) 操作指南

项目提供基于 CustomTkinter 的全功能 GUI（`gui.py`），覆盖全部训练/推理/分词器操作，无需记忆命令行参数。

```bash
# 启动 GUI
python gui.py
```

> **前提**: 需要先构建 C++ 项目（`cmake -B build -G Ninja`），GUI 会调用 `build/` 目录下的可执行文件。
> **依赖**: Python 3.10+，customtkinter（`pip install customtkinter`），Pillow（`pip install Pillow`，用于手写板功能）。

### GUI 功能一览

| Tab | 功能 |
|-----|------|
| **MNIST 训练** | MNIST 模型训练：支持 MLP / Transformer / CNN 架构切换、超参数调节、恢复训练、学习率调度（fixed / cosine）、每轮 lr 覆盖、batch 打乱开关、GPU 加速、评估样本数；实时 loss / acc 曲线 |
| **MNIST 推理** | MNIST 图片推理 + 图片查看：推理某张图片自动显示该图、Top-K 置信度条形图、目录翻页导航；内置**手写板**，鼠标书写数字即刻识别 |
| **GPT 训练** | GPT / RAPT 语言模型训练：位置编码（learned / sinusoidal / alibi / rope）、激活（GeLU / SwiGLU）、归一化（LayerNorm / RMSNorm）、梯度累积、滑动窗口 stride、学习率调度（fixed / cosine / step_cosine）、续训定位（resume-epoch / resume-step）、batch flush 粒度、梯度检查点、activation offload、tokenize 缓存开关；实时 loss 曲线 |
| **GPT 推理** | GPT 文本生成：模型 + 词表选择、温度调节、Token ID 调试输出 |
| **分词器训练** | 训练 BPE / CharBPE 分词器，配置词表大小、最小合并频率与预分词并行线程数 |
| **分词器推理** | 分词器编码/解码测试：文本编码、ID 解码、文件编码、最长行统计（top-N）、encode 并行度 |

---

### MNIST 训练 Tab

```
┌──────────────────────────────────────────────────┐
│  训练 Tab                                         │
│                                                    │
│  数据集目录:  [datasets/mnist_data    ] [浏览…]     │
│  模型保存路径: [pretrained/mnist_model.nnmodel] [浏览…] │
│  ☑ 从已有模型恢复训练                                │
│                                                    │
│  ┌─ 超参数 ────────────────────────────────────┐   │
│  │ 轮数: [10]  学习率: [0.001]  批大小: [64]    │   │
│  │ 优化器: [adam ▾]  权重衰减: [0.01]           │   │
│  │ 模型类型: [mlp ▾]                            │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  ┌─ 模型架构 ──────────────────────────────────┐   │
│  │ MLP: 层维度 [784,512,256,128,10]             │   │
│  │ 或 Transformer: 模型维度/头数/层数/FFN/Patch  │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  ┌─ 学习率调度 ────────────────────────────────┐   │
│  │ 调度模式: [fixed ▾] / [cosine ▾]             │   │
│  │ cosine: 预热轮数 + 最低学习率                 │   │
│  │ 手动: 逗号分隔每轮 lr                         │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  ┌─ 训练选项 ──────────────────────────────────┐   │
│  │ GPU: [None ▾]  最大样本数: [0]  评估样本数: [200] │   │
│  │ ☑ 每 epoch 打乱 batch 顺序                    │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  [▶ 开始训练]  [⏹ 停止]                            │
│                                                    │
│  ┌─ 训练日志 ──────────────────────────────────┐   │
│  │ Epoch 1/10  loss=0.4523  train_acc=90.12%   │   │
│  │ Epoch 2/10  loss=0.2134  train_acc=94.56%   │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  ┌─ 训练曲线 ────────────────────────────────┐   │
│  │  ╭──╮                                        │   │
│  │ ╭╯  ╰──╮   step_loss / epoch_loss            │   │
│  │╭╯      ╰─────────   train_acc / test_acc     │   │
│  └─────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────┘
```

**操作步骤：**

1. **选择数据集** — 点击"浏览…"选择 `datasets/mnist_data` 目录（默认已填好）
2. **设置保存路径** — 模型训练完成后保存的 `.nnmodel`（推理角色；断点续训用 `.nnckpt`）文件路径
3. **配置超参数** — 轮数、学习率、批大小、优化器（下拉名单运行时从 CLI `--help` 派生，真源是 `nn::optimizer_names()`）、权重衰减
4. **选择模型类型**：
   - `mlp`：可自定义层维度（如 `784,512,256,128,10`）
   - `transformer`：可配置模型维度、注意力头数、FFN 维度、层数、Patch 大小
5. **可选功能**：
   - ✅ 恢复训练 — 从已有模型继续训练
   - ✅ GPU 加速 — 支持 Vulkan（下拉选择设备）
   - ✅ 评估样本数 — 仅 Transformer 架构生效，限制评估样本以加快训练（0=自动）
   - ✅ 学习率调度 — 支持 cosine 衰减（含预热）和手动指定每轮 lr
6. **点击 "▶ 开始训练"** — 日志面板实时输出训练进度，下方曲线图实时绘制 step_loss、epoch_loss、train_acc、test_acc、lr

---

### MNIST 推理 Tab

**基本推理：**

1. **选择模型文件** — 点击"浏览…"选择训练好的 `.nnmodel` 模型（断点续训文件为 `.nnckpt`）
2. **选择图片** — 输入单张 CSV 图片路径或包含多张图片的目录
3. **设置 Top-K** — 控制显示前 K 个预测结果
4. **点击 "▶ 开始推理"** — 左侧显示图片预览，右侧显示 Top-K 置信度条形图

**手写板识别：**

推理 Tab 内置了手写板功能，无需准备 CSV 文件即可实时识别：

1. 在左侧白色画布上用鼠标**书写一个数字**（0-9）
2. 右侧 **28×28 预览** 窗口实时显示下采样后的效果
3. 点击 **"识别手写数字"** 按钮
4. 下方显示预测结果（数字 + 置信度百分比）
5. 点击 **"清除"** 重写

```
┌──────────────────────────────────────────────────┐
│  推理 Tab                                         │
│                                                    │
│  模型文件:  [pretrained/model.nnmodel ] [浏览…]     │
│  图片/目录: [                        ] [浏览…]     │
│  Top-K: [3]   架构: 自动识别   ☐ GPU  ☐ 显示像素   │
│                                                    │
│  [▶ 开始推理]                                       │
│                                                    │
│  ┌─ 手写识别 ───────────────────────────────┐   │
│  │ ┌──────────┐  28×28 预览:                    │   │
│  │ │          │  ┌──────┐                       │   │
│  │ │   手写   │  │▓▓▓▓▓▓│                       │   │
│  │ │  画布    │  │▓  ▓▓▓│  预测: 3 (98.2%)     │   │
│  │ │          │  │  ▓▓▓▓│  条形图:              │   │
│  │ └──────────┘  └──────┘  ████░ 3  98.2%      │   │
│  │ [清除] [识别手写数字]    █░░░░ 7   1.2%   │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  ┌─ 图片预览 ────────┐  ┌─ 预测结果 ───────────┐   │
│  │                   │  │ filename.csv          │   │
│  │   28×28 灰度图    │  │ ████░░ 3  95.3%      │   │
│  │                   │  │ █░░░░░ 5   3.1%      │   │
│  └───────────────────┘  └──────────────────────┘   │
└──────────────────────────────────────────────────┘
```

---

### 图片查看（并入 MNIST 推理 Tab）

图片查看与推理合并：选择单张 CSV 或目录后，**推理某张图片会自动显示该图**。

1. 选择单张 CSV 图片文件或包含多张图片的目录
2. 使用 **上一张 / 下一张** 按钮翻页导航（已推理过的图片会缓存预测结果）
3. 左侧显示 28×28 灰度图片预览，右侧显示该图的 Top-K 置信度条形图
4. 点击 **"推理当前图片"** 推理当前图并自动刷新预览与预测；**"推理整个目录"** 可批量推理并逐个自动显示

---

### GPT 训练 Tab

```
┌──────────────────────────────────────────────────┐
│  GPT 训练 Tab                                     │
│                                                    │
│  数据集文件:  [datasets/llm.nndataset  ] [浏览…]   │
│  模型保存路径: [gpt_model.nnmodel       ] [浏览…]   │
│  ☑ 从已有模型恢复训练                                │
│                                                    │
│  ┌─ 超参数 ────────────────────────────────────┐   │
│  │ 轮数: [10]  学习率: [0.001]  批大小: [32]    │   │
│  │ 序列长度: [256]  优化器: [adam ▾]            │   │
│  │ 权重衰减: [0.01]  日志间隔: [50]             │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  ┌─ 模型架构 ──────────────────────────────────┐   │
│  │ 模型维度: [128]  注意力头: [4]  层数: [4]     │   │
│  │ FFN 维度: [512]                              │   │
│  └─────────────────────────────────────────────┘   │
│                                                    │
│  位置编码 / 激活 / 归一化: [learned ▾] [gelu ▾] [layernorm ▾] │
│  梯度累积: [1]  stride: [0]   GPU: [None ▾]      │
│                                                    │
│  ▶ 高级选项（学习率调度 / TDR 防护 / 梯度日志 / 梯度裁剪） │
│    - 调度: fixed / cosine / step_cosine + 预热 + min-lr │
│    - flush 间隔（中间提交防 TDR）；梯度裁剪 max-norm       │
│                                                    │
│  ☑ 显示梯度统计                                    │
│                                                    │
│  [▶ 开始训练]  [⏹ 停止]                            │
│                                                    │
│  ┌─ 训练曲线 ────────────────────────────────┐   │
│  │  ╭──╮   step_loss / epoch_loss / lr          │   │
│  │ ╭╯  ╰──╮                                     │   │
│  │╭╯      ╰─────────                            │   │
│  └─────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────┘
```

**操作步骤：**

1. **选择数据集** — 点击"浏览…"选择 `.nndataset` 数据集文件（由 `dataset_gen` 生成；
   词表、loss 掩码、test 子集都随数据集）
2. **配置模型架构** — 模型维度、注意力头数、Transformer 层数、FFN 维度
3. **选择位置编码 / 激活 / 归一化** — `learned`/`sinusoidal`/`alibi`，`gelu`/`swiglu`，`layernorm`/`rmsnorm`
4. **配置超参数** — 轮数、学习率、批大小、序列长度、优化器；可开启梯度累积与滑动窗口 stride
5. **高级选项** — 学习率调度（cosine / step_cosine）、TDR 防护、梯度统计、梯度裁剪
6. **点击 "▶ 开始训练"** — 实时显示 loss 曲线

---

### GPT 推理 Tab

**操作步骤：**

1. **选择模型** — 指定训练好的 GPT 模型 `.nnmodel` 文件
2. **选择词表** — 模型未嵌入词表时指定 `.nnvocab` 词表文件
3. **设置生成参数** — 最大 token 数（默认 200）、温度（0=贪心，>1=更随机，默认 1.0）
4. **输入提示文本** — 在输入框中输入起始文本（如 "Hello"）
5. **点击 "▶ 生成文本"** — 在输出区域显示生成结果
6. **多轮对话** — 在同一个输入框里输入这一轮的话 → 点 **"💬 发送（多轮）"**：
   每轮把**整段历史**（含模型自己之前的回复）交给 CLI，所以连续 N 轮上下文不丢；
   "对话记录"面板显示当前历史与轮数，**"🧹 清空对话"** 开一场新对话（下一轮从零起算）。
   系统提示可在上面的「系统提示（多轮对话）」框里改（对应 CLI `--system`）。
   采样参数（温度 / top-k / top-p / 重复惩罚 / 种子）**每轮都可以改** —— 多轮协议是
   无状态的（历史每轮随参数一起传回 CLI），不像 stdin 交互模式那样被启动参数钉死。

**可选项：**
- ✅ **显示 Token ID** — 调试用，显示每个 token 的 ID
- ✅ **GPU 加速** — 支持 Vulkan（下拉选择设备）

> **两种多轮实现的取舍**：GUI 走 `--turn` + `--reply-out` 的无状态协议（历史在
> `ChatSession` 里，每轮随命令行一起传回 CLI）——代价是每轮重新编码整段历史
> （本项目推理本就不带跨轮 KV cache，代价与一次 prefill 同量级），换来的是
> 每轮可改参数、进程崩了历史还在、GUI 无需解析 stdin 交互的输出流。
> CLI 的 `--interactive` 则把历史留在进程内（助手轮用生成的原 token 回灌），
> 适合终端里连着聊。

---

### 分词器训练 Tab

**操作步骤：**

1. **选择训练文本** — 用于训练分词器的 `.txt` 文件
2. **设置输出路径** — 分词器词表保存的 `.nnvocab` 文件（kvrec v2）
3. **选择类型** — `bpe`（字节级 BPE）或 `charbpe`（字符级 BPE，中文推荐）
4. **配置参数** — 词表大小（默认 5000）、最小合并频率（默认 2）
5. **点击 "▶ 开始训练"**

---

### 分词器推理 Tab

**操作步骤：**

1. **选择词表** — 加载 `.nnvocab` 词表文件
2. **选择操作模式**：
   - **编码+解码验证** — 输入文本，查看编码再解码的完整流程
   - **仅编码** — 将文本编码为 token ID 序列
   - **仅解码** — 将 token ID 序列解码为文本
3. **输入内容** — 文本或逗号分隔的 ID 列表（按 Enter 快速执行）
4. **可选** — 勾选"显示 Token 详情"查看字节级信息
5. **点击 "▶ 执行"** — 输出区域显示结果
