# .nndataset 启动成本与取数路径实测（流式加载立项依据）

> 本报告是 [`docs/internal/39-dataset-streaming.md`](../../docs/internal/39-dataset-streaming.md) 的**前置证据**：
> 量化"训练启动为什么要等"以及"流式取数该用什么 I/O 原语"。按 [`../README.md`](../README.md) 四段式组织。

## 1. 结论

**结论（可引用）**：`.nndataset` 的启动等待与内存占用**不是格式问题，而是加载实现问题**——本仓实现在
`Dataset::load_text` 里对**每个 token** 做一次 8 字节 `istream::read` 并三次 `push_back`，
实测：

1. **物化成本**：`tinystories_full`（3.64 GB / 450,239,458 tokens）`load_text` = **195–321 s**、常驻
   **7514 MB = 17.50 B/token**（理论 17 B）；同一文件**顺序读满只需 21.75 s** ⇒ **约 90% 时间花在 CPU**，
   不是磁盘。
2. **规模外推**：`fineweb_edu_en_10000mb`（19.95 GB / 2,489,338,489 tokens）按同一速率 = **约 18–30 min
   启动 + 约 43.6 GB 常驻**，才能跑第一步。
3. **格式已具备随机寻址**：`doc_index` 相邻差 + 块长定式（`8 + n×8 [+ n]`）可**零 IO**反演每 doc 的 token 数，
   2.1M docs 耗时 **9–10 ms**，得到的 450,239,458 tokens 与 `load_text` 计数**逐值相同**。
   对照：逐 doc seek 读块头建索引要 **76.8 s**（36.2 µs/doc）——索引必须靠反演，不能靠扫描。
4. **取数原语决定流式成败**：同一随机窗口负载（`seq=256`、`batch=32`、2000 batch），
   `ifstream` seek+read = **3.107 ms/batch（97.1 µs/window）**，且**页缓存热了也一样**（热区 50 MB 复读同值）；
   只读内存映射直读 = **0.027 ms/batch（0.84 µs/window）**，快 **约 115×**（热）/ **约 31×**（冷，0.099 ms）。
5. **第二笔全量 pass**：数据集身份 `sha256_file_hex` = **39.0–41.6 s**（93 MB/s，3.64 GB），
   20 GB 文件约 **3.5 min**；它在训练开始时同步阻塞，但只用于"写进断点 / resume 比对"。

一句话：**要动的三处 = 逐 token 解码、17 B/token 物化、身份哈希的同步全量读；格式不用改。**

## 2. 证据

### 2.1 口径

| 项 | 值 |
|----|----|
| 采集时间 | 2026-12-26 |
| 机器 | Windows / 64 GB RAM；顺序读吞吐 **167 MB/s**（`ifstream` 4 MB 块实测） |
| 编译器 | clang++ 23.1.5（GNU 驱动），`-std=c++2b -O2 -fno-exceptions` |
| 数据集 A | `datasets/tinystories_full.nndataset` — 3,636,131,053 B / 2,119,479 docs / 450,239,458 tokens / `loss_scope=all` |
| 数据集 B | `datasets/fineweb_edu_en_10000mb.nndataset` — 19,950,571,917 B / 2,212,650 docs / 2,489,338,489 tokens / `loss_scope=all` |
| 探针 | [`probe_dataset_load.cpp`](probe_dataset_load.cpp)（只调 `nn::Dataset` / `nn::sha256_file_hex` / `kvrec::KeyValueRecord`，不碰内部实现） |

### 2.2 启动路径逐项（数据集 A；B 为同代码线性外推）

| 步骤 | A（3.64 GB） | B（19.95 GB） |
|------|--------------|----------------|
| `Dataset::open`（label + 根 kvrec + doc_index） | 0.13–0.14 s | 0.13 s（实测） |
| 其中根 kvrec 解析（ifstream `ReadAt`） | 130–142 ms | — |
| 其中根 kvrec 解析（映射内存源，对照） | **32.4–33.0 ms** | — |
| token 前缀和反演（零 IO） | **9–10 ms** | 8.6 ms（实测） |
| `load_text` 全量物化 | **195–321 s** | 推算 18–30 min |
| 物化常驻 | **7514 MB（17.50 B/token）** | 推算 43.6 GB |
| 数据集身份 `sha256_file_hex` | 39.0–41.6 s | 推算约 3.5 min |
| 参考：顺序读满整个文件（IO 下限） | 21.75 s | 推算约 2 min |

`load_text` 的两次观测（195 s / 321 s）差异来自页缓存命中率，**吞吐 1.4–2.3 Mtok/s** 说明主要成本在
CPU（每 token 一次 `read_pod` + 三次 `push_back`），不在磁盘。

### 2.3 随机窗口取数（数据集 A，`seq=256 / batch=32`，2000 batch = 16.4 Mtok）

| 后端 | 每 batch | 每 window | 有效吞吐 |
|------|----------|-----------|----------|
| `ifstream`：每个跨 doc 段一次 `seekg` + `read`（冷区、热区**同为** 3.107 ms） | **3.107 ms** | 97.1 µs | 21 MB/s |
| 只读内存映射直读（首次、部分冷） | 0.099 ms | 3.09 µs | 662 MB/s |
| 只读内存映射直读（热，20000 batch 两轮） | **0.027–0.028 ms** | 0.84–0.89 µs | 2307–2430 MB/s |

结论：**seek 型随机读在 Windows 上单次约 100 µs，页缓存救不了**（`seekg` 使 `basic_filebuf` 丢缓冲）；
流式后端必须是映射（或等效的"一次大块读 + 用户态切分"），不能是"每窗一次 seek"。

### 2.4 索引反演 vs 块头扫描（数据集 A）

| 方式 | 耗时 | 备注 |
|------|------|------|
| `doc_index` 相邻差 + 块长定式反演 | **9.14–10.17 ms** | 零 IO；结果 450,239,458 tokens 与 `load_text` 一致 |
| 逐 doc `seekg`+`read` 8 字节块头 | **76.82 s**（36.2 µs/doc） | 作对照，证明"扫描建索引"不可接受 |

块长定式（写侧与读侧同源）：`[token_count u64][count × u64 tokens][count × u8 mask（仅 assistant）]`
⇒ `count = (doc_index[i+1] - doc_index[i] - 8) / (8 + has_mask)`。
抽查前 64 个 doc：反演值与块头**逐值一致**。

## 3. 重跑

```bash
# 构建（Windows；Linux 去掉 -D_CRT_SECURE_NO_WARNINGS）
clang++ -std=c++2b -O2 -fno-exceptions -D_CRT_SECURE_NO_WARNINGS \
    -Iinclude -Iexstl/include -Ikvrec/include \
    research/dataset_load/probe_dataset_load.cpp -o build/probe_dataset_load

# 启动路径（Dataset::open + load_text）
build/probe_dataset_load datasets/tinystories_full.nndataset open
build/probe_dataset_load datasets/tinystories_full.nndataset load

# 索引反演 / 块头扫描对照
build/probe_dataset_load datasets/tinystories_full.nndataset index
build/probe_dataset_load datasets/tinystories_full.nndataset scan

# 取数路径对照（ifstream seek vs 只读映射）
build/probe_dataset_load datasets/tinystories_full.nndataset stream 256 32 2000
build/probe_dataset_load datasets/tinystories_full.nndataset mmap   256 32 20000

# 数据集身份哈希
build/probe_dataset_load datasets/tinystories_full.nndataset sha
```

`mmap` 模式首次运行含缺页冷启动（约 0.1 ms/batch），跑第二轮才是稳定值（0.027 ms/batch）；
`load` 模式的绝对秒数随页缓存状态在 195–321 s 间浮动，**引用时请连吞吐（1.4–2.3 Mtok/s）一起引用**。

## 3.1 实现后复测（P1/P1.5 落地后的同一口径）

流式实现落地后（只读映射 + 索引反演 + 异步预取，见 [`../../docs/internal/39-dataset-streaming.md`](../../docs/internal/39-dataset-streaming.md)），
`text_train` 在**同一台机器**上的端到端数字（GPT d64·1 层、`--max-steps 3`）：

| 场景 | 旧 | 新 |
|------|----|----|
| `tinystories_full`（3.64 GB / 450,239,458 tokens）总墙钟 | 321 s（`load_text`）+ 39 s（身份 sha）+ 训练 | **40.0 s**（训练循环 0.8 s，其余几乎全是身份 sha） |
| 启动到第一步 | ≈ 360 s | **≈ 1 s** |
| 峰值工作集 | 7514 MB（语料常驻）+ 模型 | **178.8 MB** |
| `fineweb_edu_en_10000mb`（19.95 GB / 2,489,338,489 tokens）总墙钟 | 推算 18–30 min + 3.5 min | **212.5 s**（训练循环 1.9 s，其余是身份 sha） |
| 同上峰值工作集 | 推算 43.6 GB | **393.7 MB** |
| `build/ab/bench.nndataset`（7.3 MB）总墙钟 | — | **0.38 s**（含 sha） |
| 运行输出 | `训练子集: 2119479 docs / 450239458 tokens`、`样本数=3517496` | 与旧口径逐字相同（O(1) 访问器给出） |

结论：**启动成本已与语料大小解耦**；剩余唯一的大头是数据集身份 `sha256`（39 s / 3.64 GB、约 215 s / 19.95 GB），
属 39 号 §8 的 P2（异步化）——本报告 §1 的第 5 条结论因此仍然成立。

## 4. 本实测不能说明什么

- **不外推到 GPU 侧**：这里只量宿主侧数据装配；训练 step 本身的耗时未测，"流式后每步不变慢"需要
  实现后在真实训练里量（映射取数 0.027 ms/batch 相对 step 量级可忽略是**推断**，非本报告结论）。
- **不覆盖 `loss_scope=assistant`**：两个数据集都是 `all`（无 mask 段）。assistant 文件的块长是 9 B/token、
  掩码统计要多读 1 B/token，比例可推但**未实测**。
- **不覆盖冷盘随机访问**：本报告的热值来自页缓存；文件大于 RAM + 全局洗牌时每 epoch 会有页故障放大
  （数量级可推，未测），也未测 HDD。
- **不覆盖 Windows 以外的映射行为**：Linux `mmap` 分支同样代码存在，但本报告未在 Linux 采集。
- **映射失败环境未覆盖**：网络盘 / 加密卷上 `CreateFileMapping` 的失败率未统计，仅作为设计约束记录。
- **不代表吞吐上限**：21 MB/s（seek）与 2430 MB/s（映射热）都是单线程数字，未测多线程/预取。
