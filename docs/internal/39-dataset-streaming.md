# 流式数据集加载（`.nndataset` 随机寻址：kvrec 提供映射，nn 消费）

> **读者**：项目开发者（改数据集加载 / 训练入口 / `kvrec` 子模块的人）。本分册定位见 [`README.md`](README.md)；
> 历史归档在 [`../history/history.md`](../history/history.md)。
> **一句话结论**：训练启动不该等——`.nndataset` 的 `doc_index` 可**零 IO 反演**每 doc token 数
> （2.1M docs / 9 ms），配合 **`kvrec::MappedFile` 只读映射**（随机窗口 0.84 µs vs `ifstream` seek 的 97 µs）
> 与**异步预取**，P1/P1.5 已把 3.64 GB 数据集"启动到第一步"从 **360 s 压到约 1 s**、峰值常驻从
> **7514 MB 降到 179 MB**（实测，见 §0）。**格式未改**。
> **状态**：现行（P1/P1.5/P2 已实施；P3/P4 未做，见 §8）

## 0. 实施状态（续做入口）

| 阶段 | 状态 | 落点 |
|------|------|------|
| P1 kvrec 映射原语 | ✅ 已实施 | `kvrec/include/kvrec/mapped_file.hpp`（`kvrec::MappedFile`：`bytes()` / `view_at()` / `read_at()` / `prefetch()`）；`kvrec/tests/kvrec_test.cpp` 新增映射组；`kvrec` 版本 0.1.0 → **0.2.0** |
| P1 Dataset 索引反演 + 映射读取 | ✅ 已实施 | `include/neuralnet.cpp/dataset.hpp`：`detail::SubsetIndex`（`doc_bytes` + `tok_begin` 反演）、`detail::DatasetCore`（`shared_ptr` 共享映射）、`Dataset::token_count()`、`text_doc` / `load_text` 整块 `memcpy`、`Dataset::make_text_view()` |
| P1 取数视图 + TextSampleSet | ✅ 已实施 | `include/neuralnet.cpp/dataset_samples.hpp`：`nn::TextCorpusMode{Mapped,Materialized}`、`detail::TextCorpusView` 两实现、`TextSampleSet` 改为持视图（`offsets_` 删除，`offset = i·stride`）、`corpus()` 删除、`sample()` 返回拥有型 `nn::TextWindow` |
| P1 门禁 | ✅ 已实施 | `src/dataset_stream_test.cpp`（ctest `dataset_stream_test`）：两后端在 375 个 batch 上逐位一致 + `masked_token_count` 一致；`src/dataset_samples_test.cpp` 跟进新 `sample()` |
| P1.5 异步预取 | ✅ 已实施 | `include/neuralnet.cpp/dataset_samples.hpp` 的 `nn::TextBatchPrefetcher` / `nn::PreparedStep`；`text_trainer.hpp` 的 `FitState::do_update` 改从 `acquire(step)` 取；`TextTrainReport.prefetch_wait_ns` / `prefetch_stalls` 披露取数等待 |
| P2 收尾 | ✅ 已实施 | ① 数据集身份 `sha256` **不再挂在启动路径上**：只有"续训门禁"与"写断点状态段"要身份，前者即时取、后者由 CLI 的后台线程算出、`TextTrainer::ensure_dataset_sha256()` 在首次写断点前取结果（`TextTrainConfig::defer_dataset_sha256` / `dataset_sha256_provider`）；既续训也不写断点的运行完全不哈希。② `--data-mode <mapped\|materialize>` / `--prefetch-lookahead <n>` 已接线（CLI + 配方 + 两个 GUI + 两道 GUI 审计）；③ 逐位门禁 `text_trainer_test` 新增：{mapped, materialize} × {lookahead 0, 4} 四条组合的 batch 哈希与训练后参数逐位相同 |
| P3 / P4 | ⏳ 未做 | 整文件顺序预热 / 顺序化取数（需裁定）；格式瘦身（u64 → u16/u32，另立项） |

**实测（P1/P1.5 落地后，本机 Windows / clang++ 23 / 64 GB）**：

| 场景（`text_train`，GPT d64·2 层，`--max-steps 3`） | 旧 | 新 |
|---|---|---|
| `tinystories_full`（3.64 GB / 450M tokens）总墙钟（**不写断点**） | 321 s（load_text）+ 39 s（sha）+ 训练 | **1.2 s**（含启动与 3 步训练；身份 sha 不参与） |
| 同上，`--save-interval 1`（**要写断点状态段**） | 同上 | 40 s（其中训练循环 <1 s，其余是首次写断点前的身份 sha——后台线程已在算，没跑完就在这里等并打一行提示） |
| 同上的"启动到第一步" | ≈ 360 s | **≈ 1 s** |
| 同上峰值工作集 | 7514 MB（语料）+ 模型 | **178.8 MB** |
| `fineweb_edu_en_10000mb`（19.95 GB / 2,489,338,489 tokens）总墙钟（**不写断点**） | 推算 18–30 min（load_text）+ 3.5 min（sha） | **4.82 s**（启动 + 3 步 + 存 `.nnmodel`；身份 sha 不参与） |
| 同上的峰值工作集 | 推算 43.6 GB | **393.7 MB**（顺序表 19.4M×8 B + 索引 35 MB + 模型 + 触达的映射页） |
| `build/ab/bench.nndataset`（7.3 MB）总墙钟 | — | **0.38 s** |
| ctest（dev preset，全量） | 84 项 | **84/84 通过**（含 GPU 与 `downstream_smoke`） |

`kvrec` 侧：0.2.0 已推送到 `origin/main`（`1f36068`），主仓 submodule pin 已更新。

## 1. 裁定与边界

| 项 | 内容 |
|----|------|
| 用户裁定（2026-12-26） | **只读映射 / 随机寻址能力由 `kvrec` 提供，`neuralnet.cpp` 只消费**；`kvrec` 侧改动提交后**推送**到 `neuralnet-cpp-dev/kvrec`，主仓更新 submodule pin（推送属外发动作，落地时按用户确认执行） |
| 裁定坐标 | [`18-roadmap.md`](18-roadmap.md) §4.3 **P2-4 后半**（"流式 Dataset / DataLoader"）、§3.3 **X2**；执行排序见 [`27-execution-plan.md`](27-execution-plan.md) |
| 目标 | ① 训练启动与语料大小**解耦**（不再有"开到第一步"的全量 pass）；② 常驻内存**有界且可回收**；③ 取数语义与今天**逐位一致**；④ 大语料（≥ 内存一半）能开跑 |
| 非目标（本轮不做） | `.nndataset` 文件格式改版；取样/洗牌语义变更；step 与梯度归一化；引擎/GPU 侧；tabular 数据集（阶段四） |

## 2. 立项时的现状（P1 之前的启动路径，作为对照）

启动路径（`text_train`）与它每一步的代码坐标：

| 步骤 | 代码 | 现状 |
|------|------|------|
| 打开数据集 | `Dataset::open`（`include/neuralnet.cpp/dataset.hpp`） | 读 label + 根 kvrec（含 `doc_index`），约 0.13 s |
| 建训练样本集 | `TextSampleSet::create` → `Dataset::load_text` | **整段物化** `TextCorpus`（`token_flow` / `doc_ids` / `loss_mask`） |
| 逐 token 解码 | `detail::read_doc_block` | **每 token 一次 8 字节 `read_pod`** |
| 逐 token 装填 | `Dataset::load_text` | 每 token 三次 `push_back`（17 B/token） |
| 窗口偏移表 | `TextSampleSet::offsets_` | `0, stride, 2·stride, …` 全量物化（8 B/样本） |
| 装配 batch | `TextSampleSet::make_batch` / `valid_target_count` | 从 `corpus_` 三个扁平数组取数 |
| 启动打印 | `src/text_train.cpp`（doc 数 / token 数 / assistant 掩码计数） | 遍历 `corpus()` 得到 |
| 数据集身份 | `nn::sha256_file_hex`（CLI 与 `TextTrainer::create_impl` 两处） | 全量读文件的第二次 pass |

`TextSampleSet::corpus()` 曾是"整段物化"的对外泄口（CLI 打印与训练评估各一处）；P1 起该访问器已删除，改为 O(1) 访问器。

## 3. 立项依据（实测，详见研究档案）

| 指标（`tinystories_full`，3.64 GB / 450,239,458 tokens） | 值 |
|---|---|
| `Dataset::open` | 0.13–0.14 s |
| token 前缀和反演（零 IO） | **9–10 ms** |
| `load_text` 全量物化 | **195–321 s**（1.4–2.3 Mtok/s） |
| 物化常驻 | **7514 MB = 17.50 B/token** |
| 参考：顺序读满文件（IO 下限） | 21.75 s |
| 随机窗口取数：`ifstream` seek+read | 3.107 ms/batch（97.1 µs/window） |
| 随机窗口取数：只读映射直读（热） | **0.027 ms/batch（0.84 µs/window）** |
| 数据集身份 `sha256` | 39.0–41.6 s |

外推到 `fineweb_edu_en_10000mb`（19.95 GB / 2,489,338,489 tokens）：**约 18–30 min 启动 + 约 43.6 GB 常驻**，
外加约 3.5 min 的身份哈希，才能跑第一步。这是本条立项的直接理由。

## 4. 关键事实（决定方案形态）

**F1 索引可零 IO 反演。** 块长是定式：`[token_count u64][count × u64 tokens][count × u8 mask（仅 assistant）]`，
而 `doc_index` 就是相邻 doc 的字节偏移，于是

```
count[i] = (doc_index[i+1] - doc_index[i] - 8) / (8 + has_mask)
tok_begin[i+1] = tok_begin[i] + count[i]
token_count    = tok_begin[num_docs]
```

实测 2.1M docs 用 9–10 ms，结果与 `load_text` 计数**逐值相同**；逐 doc seek 读块头要 76.8 s（36.2 µs/doc），
所以**只能反演，不能扫描**。⇒ 格式里已具备随机寻址所需的全部信息，**不需要新键、不需要 `file_version` 升级、
不需要转换器**。

**F2 流式取数不能是"每窗一次 seek"。** Windows 上 `ifstream` 的 `seekg`+`read` 单次约 100 µs，**页缓存热了
也一样**（`basic_filebuf` 在 seek 时丢缓冲）；只读映射直读快约两个数量级。⇒ 后端 = 只读内存映射
（页缓存即缓存，文件页可回收，不会像 43 GB 堆那样把机器顶死）。

**F3 窗口可跨 doc。** 训练样本是拼接流上的 `seq_len` 窗口，可能横跨多个 doc。取数原语因此是
"**token 区间 → 分段读**"：二分定位首尾 doc，逐 doc 读其重叠子段，`doc_ids` 按段填。

**F4 x64 上映射直读零拷贝。** 文件里 token 是 u64、`std::size_t` 在目标平台同宽（64 位），映射切片可
`memcpy` 进 `size_t` 缓冲；非 64 位目标退化为逐元素转换（本项目承诺 x64）。

## 5. 职责划分：kvrec 提供 / nn 消费

| 层 | 归属 | 内容 |
|----|------|------|
| 只读文件映射（平台 RAII） | **kvrec** | `MapViewOfFile` / `mmap` 的打开、越界检查、零拷贝切片、解析适配、预取提示、析构 |
| 记录容器与偏移寻址 | kvrec（已有） | `KeyValueRecord` / `KvReadAt` / `kvrec_memory_source` |
| 数据集语义 | nn | `doc_index` 反演、跨 doc 窗口分段、PAD/目标位/掩码/doc_ids 装配、样本与 step 派生 |
| **不进 kvrec** | — | `.nndataset` 的键名、窗口策略、训练语义（否则 kvrec 变成数据集库） |

### 5.1 kvrec 侧（拟新增 `kvrec/mapped_file.hpp`，版本 0.1.0 → 0.2.0）

```cpp
// kvrec::MappedFile —— 只读整文件映射（RAII；不可拷贝，可移动；-fno-exceptions，错误走 Result）
namespace kvrec {
class MappedFile {
public:
    static exstl::Result<MappedFile> open(const std::string& path);   // 空文件 ⇒ 空视图（合法）
    std::string_view bytes() const noexcept;                          // 整文件视图（零拷贝）
    std::uint64_t size() const noexcept;
    exstl::Result<std::string_view> view_at(std::uint64_t addr, std::uint64_t len) const noexcept;
    KvReadAt read_at() const;                                         // 供 KeyValueRecord::parse_at
    void prefetch(std::uint64_t addr, std::uint64_t len) const noexcept; // 预取提示（P3 用，可空实现）
};
}
```

约束与实现要点：

- **平台分支**：Windows `CreateFileW`（UTF-8 → wide）+ `GetFileSizeEx` + `CreateFileMappingW` + `MapViewOfFile`；
  POSIX `open` + `fstat` + `mmap(MAP_PRIVATE)`。两者都在析构里成对释放，移动后析构安全。
- **错误**：映射失败返回 `Result` 错误并带上系统错误码（调用方据此给出"换 `--data-mode materialize`"的提示）。
- **边界**：映射有效的前提是文件不被其他进程截断（写进 `MappedFile` 头注释，作为已声明边界）。
- **测试**（`kvrec/tests/kvrec_test.cpp` 增组）：临时文件映射 → `bytes()` 与内容一致；`view_at` 越界报错；
  经 `read_at()` 的 `parse_at` 与 `parse()` 结果一致（v2 往返）；空文件与不存在的文件各有明确错误。
- **发布**：`kvrec` `CMakeLists.txt` 版本 0.2.0、README 表加一行头文件说明；提交后推送到
  `neuralnet-cpp-dev/kvrec`，主仓 `git add kvrec` 更新 pin。

### 5.2 nn 侧

**5.2.1 `Dataset` 变轻句柄 + `DatasetCore`**

- 新增内部 `DatasetCore`：`kvrec::MappedFile` + 已解析根记录 + 每子集 `SubsetIndex`
  （`doc_bytes`（原有 `doc_index`）+ `tok_begin`（反演前缀和）+ `has_mask`）。
- `Dataset` = `std::shared_ptr<const DatasetCore>` 句柄；`open` 改用映射内存源解析（today 的
  ifstream `ReadAt` 路径 137 ms → 映射 33 ms，同时删掉一份重复实现）。
- 新增 O(1) 访问器：`token_count(subset)`（= `tok_begin.back()`）；`doc_count` / `info` 语义不变。
- 内存代价：`16 B/doc`（细分为 `8 B/doc_bytes` + `8 B/tok_begin`）⇒ fineweb 2.2M docs = 35 MB。

**5.2.2 取数后端：`TextCorpusMode` + `TextCorpusView`（内部接口）**

```cpp
enum class TextCorpusMode : std::uint8_t { Mapped = 0, Materialized = 1 };

// nn::detail —— 唯一接口：把一个 token 区间读进缓冲（跨 doc 自动分段）
class TextCorpusView {
public:
    std::uint64_t token_count() const;
    bool has_mask() const;
    exstl::Result<void> read_tokens(std::uint64_t begin, std::size_t count, TextRangeBuffer& out) const;
};
```

- `MappedCorpusView`（**默认**）：区间 → doc 段 → 映射切片 `memcpy`。
- `MaterializedCorpusView`：包住既有 `TextCorpus`，`read_tokens` 从三个扁平数组 `memcpy`。
- **装配逻辑只有一份**（`make_batch` / `valid_target_count`）：两后端都经 `read_tokens` 取数，因此
  "PAD / 目标位 / 掩码按目标位 / `doc_ids` PAD=0 / batch-major 列序"这些逐位约定只有一处实现，
  对拍即等价性证明（见 §9）。

**5.2.3 `TextSampleSet` 改造**

| 现状 | 目标 |
|------|------|
| 持有 `TextCorpus corpus_` | 持有 `std::shared_ptr<const DatasetCore>` + 一个 `TextCorpusView`（自包含，不依赖 `Dataset` 对象存活） |
| `offsets_`（8 B/样本全量） | 派生式：`offset = i * stride`（`sample_count = ceil((token_count-1)/stride)，token_count < 2 时为 0`） |
| `sample(i)` 返回 span 视图 | 返回**拥有型**窗口（`tokens` / `loss_mask` / doc 段），供检查与调试 |
| `corpus()`（对外泄口） | 删除；改为 O(1) 访问器 `token_count()` / `doc_count()` / `loss_scope()` / `masked_token_count()` |
| `create(dataset, subset, window)` | 增加可选 `TextCorpusMode` 形参（默认 `Mapped`） |

`masked_token_count()` 在 `Mapped` 下是映射上的字节累加（只对 `loss_scope=assistant` 有意义；两个大数据集都是
`all`，零成本）。

**5.2.4 顺带修解码（不改语义）**

`read_doc_block` / `load_text` 改为"整块读 + `memcpy`"（依赖 F4 的等宽前提）：`load_text` 从 195–321 s
降到接近 IO 下限（本机 21.75 s），输出**逐字节不变**。`Dataset::text_doc` 现有"每次调用新开一个 `ifstream`"
也随之消失（检查类工具从 0.34 ms/doc 降到 µs 级）。

**5.2.5 启动路径与身份哈希（CLI 侧）**

- `src/text_train.cpp` 三处打印改 O(1) 访问器（`doc_count()` / `token_count()` / `masked_token_count()`），
  **文案与顺序不变**；`text_trainer.hpp` 的测试集 assistant 计数同改。
- 数据集身份 `sha256` 是第二个全量 pass（20 GB 约 3.5 min），且只用于"写进断点 / `--resume` 比对"：
  - 无 `--resume`：后台线程算，首个断点写盘前 join（打印一行进度）；
  - 有 `--resume`：先比对 O(1) 硬事实（docs / tokens / samples / steps_per_epoch / loss_scope，来自索引），
    `sha256` 算完再最终确认；不一致同样**硬报错**（语义不变，只是错误晚几秒出现）。
- `--data-mode materialize`（**计划中，未实现**）作为逃生阀：映射不可用或想逐位对照时强制走物化后端。

```mermaid
graph LR
  F[".nndataset"] -->|kvrec::MappedFile| C["DatasetCore<br/>doc_bytes + tok_begin（反演）"]
  C --> V1["MappedCorpusView<br/>默认"]
  C --> V2["MaterializedCorpusView<br/>对拍 / 逃生"]
  V1 --> S["TextSampleSet::make_batch<br/>唯一装配实现"]
  V2 --> S
  S --> T["TextTrainer → RunDriver"]
```

## 6. 异步预取：让加载等训练（P1.5）

P1 之后每 batch 的取数是 `0.027 ms`（热映射），相对一个 GPT step（AGENTS §7 记录的 40HX 实测
**90.6 ms**）是 0.03%；**剩余风险全在"冷"与"抖动"**：文件首次被读时每个窗口是一次缺页，
32 窗口/batch 可能落到 `3 ms` 量级（`ifstream` 同构测得 97 µs/窗口），相对小 step 已不可忽略；
再叠加磁盘偶发延迟，step 线程就会被"等数据"打到。⇒ 需要**边界异步预取**。

### 6.1 生产单位：不是"1M token 的连续块"，是"未来 N 步的样本集"

| 方案 | 形态 | 与全局洗牌的关系 | 判定 |
|------|------|------------------|------|
| A 连续块（1M token，doc 边界对齐） | 后台把文件某段连续 token 读进内存，训练按块消费 | **不成立**：一个 global batch 的 32 个窗口在文件里相距≈全文，连续块里命中率≈0 | **不采用** |
| B 未来 N 步的样本集（本设计） | 后台按 epoch 顺序**提前 assemble 未来的 micro-batch**（token/目标/mask/doc_ids 全部就位） | 与洗牌无关：预取器知道完整 epoch 顺序（`IndexedBatchSource` 的排列已预先生成） | **采用** |
| C 整文件顺序预热 | 后台顺序 `prefetch` 整文件，靠页缓存 | 与洗牌无关，但是**带宽**开销 | 可选开关（文件 ≤ RAM 时有价值） |

**块大小不是越大越好。** 若真做物化块（方案 A），lookahead 的合理量是"覆盖读延迟/步抖动"：
`L ≥ T_read / T_step`，即 `3 ms / 90 ms` ⇒ **2 步就够，4 步有余**；一个 global batch（32×256）只占
**64 KB payload**。1M token 的块 = **8 MB ≈ 120–390 步的 lookahead**，是需求的 **30–100 倍**：
文件放不进 RAM 时会把这些页挤出去，反而把有用页冲掉。

**"最后一条 doc 完整"这条直觉**：对物化块是必需的（否则跨块窗口要读两块），但映射后端**没有块边界**，
窗口跨 doc 本来就按段读、跨块读同一段代码——它消灭的是"截断"这个概念本身。该不变量本设计保留为
**读取合并规则**（见 §6.3）：合并只在同一 doc 内做，绝不跨 doc 拼接。

### 6.2 结构：生产者/消费者环形 + 背压

```cpp
// nn::detail —— 与 TextSampleSet 同层（数据装配侧），不碰梯度/优化器
struct PreparedStep {
    std::size_t units = 0;                       // 本步归一化单位（有效 token 数，全局 batch 口径）
    std::vector<TextSampleBatch> micros;         // 已装配好的 micro-batch（可直接 from_matrix 上传）
};

class TextBatchPrefetcher {
public:
    TextBatchPrefetcher(const TextSampleSet& set, std::span<const std::size_t> epoch_order,
                        std::size_t micro_batch_size, std::size_t batch_size,
                        std::size_t lookahead = 4);
    exstl::Result<const PreparedStep*> acquire(std::size_t step);   // 消费者（step 线程）
    void stop();                                                    // 析构 join；幂等
    struct Stats { std::uint64_t wait_ns; std::uint64_t stalls; std::uint64_t steps; };
    Stats stats() const;                                            // data/wait 指标来源
};
```

- **生产者 = 1 个后台线程**：按 `epoch_order` 顺序对每一步做 `valid_target_count`（全局 batch 口径）+
  逐 micro `make_batch`，塞进容量 `lookahead` 的环形队列；队满阻塞（**生产者让路，消费者永不等待**，
  除队列空时的一次同步等待）。
- **消费者 = step 线程**：`acquire(step)` 直接拿到已装配好的 `PreparedStep`，只做 `from_matrix` 上传 +
  `train_step`。页故障 / 解压 / 掩码统计**全部发生在生产者线程**。
- **错误透传**：生产者捕获 `Result` 错误存进队列项，`acquire` 原样返回（`-fno-exceptions` 下不跨线程
  抛异常，也不 terminate）。
- **内存**：`lookahead=4` ⇒ `4 × 8 KB`（矩阵）+ 目标/mask/doc_ids 数组 ≈ **几十 KB**，可忽略。
- **跨 epoch**：排列可由 `(seed, epoch)` 提前算出 ⇒ 在 epoch N 末尾就预取 epoch N+1 的前几步，
  消除"每个 epoch 开头一次停顿"。

### 6.3 批内读取合并（冷读的关键优化）

生产者对一步的 32 个窗口按**文件偏移升序**排序后再读；同一 doc 内相邻段若间隔 < 64 KB 就合并成一次读。
收益：随机读次数从"每窗口一次"降到"每 doc 段一次"，且给 OS 预读一个可用的顺序信号。这条规则**只在
同一 doc 内合并**（doc 边界不退让），因此不改变任何字节语义。

### 6.4 不做什么

- **不做手工块缓冲 / 自管 LRU**：页缓存就是缓存，文件页可回收；手工块会把常驻内存从"可回收"变回"占用"。
- **不预取到磁盘前**：预取器不写盘、不做格式转换。
- **不改取样语义**：预取只搬运"已经定好的顺序"，排列不变 ⇒ 与逐位对拍门禁完全兼容。

### 6.5 带宽才是硬上限（预取救不了的情形）

20 GB 语料在 167 MB/s 的盘上，一个 epoch 至少 **2 min** 的读；若模型小到一个 epoch 只要 2–5 min，
则数据**带宽**而非延迟成为瓶颈，这时唯一的解是**顺序化**（shard/块洗牌 ⇒ 每个字节只读一次），
预取只能隐藏延迟、不能压缩体积。该选项**改变取样语义，需单独裁定**（默认关闭，见 §11 D6）。

## 7. 语义契约（不变项）

实现完成后，以下**必须**保持逐位/逐字不变：

1. **batch 内容**：`input` / `flat_targets` / `flat_mask` / `doc_ids` / `valid_tokens` 与今天逐字节相同
   （`Mapped` 与 `Materialized` 两后端互相对拍，且 `Materialized` 与今天实现等价）。
2. **取样**：`IndexedBatchSource` 的每 epoch 洗牌、版本化的 (seed, epoch) 确定性语义、末批不满、`step = ceil(样本数/global_batch)`。
   采样器 v1 使用实际 seed 与 epoch 独立初始化随机数流，显式 Fisher–Yates 消除标准库洗牌差异；
   断点保存 seed / sampler_version，计数器保存下一步位置。历史断点缺种子无法复现旧顺序，CLI 会提示。
   单 token 尾窗无移位目标，自样本网格排除；旧断点若网格改变仍按身份门禁拒绝续训。
3. **`load_text` 输出**：`(token_flow, doc_ids, loss_mask)` 逐字节不变（只是变快）。
4. **打印与错误文案**：启动信息、epoch 汇总、测试评估的顺序与文案不变。
5. **数据集身份字段**：`DatasetIdentity` 的字段集合与 `sha256` 定义（整文件）不变。旧断点仅在身份和网格一致时允许续训。

## 8. 分期与改动清单（✅ = 已实施）

### P1（核心）✅ 已实施

| 文件 | 改动 |
|------|------|
| `kvrec/include/kvrec/mapped_file.hpp` | 新增：`MappedFile`（平台 RAII + 切片 + `read_at` + 预取提示） |
| `kvrec/tests/kvrec_test.cpp` | 新增映射组用例（含空文件 / 越界 / `parse_at` 往返） |
| `include/neuralnet.cpp/dataset.hpp` | `DatasetCore` / `SubsetIndex` / 反演；`open` 走映射；`token_count`；`read_doc_block`+`load_text` 整块解码 |
| `include/neuralnet.cpp/dataset_samples.hpp` | `TextCorpusMode` + `TextCorpusView`；`TextSampleSet` 持 view、派生 `offset`、访问器替换 `corpus()`、`sample()` 拥有型 |
| `src/dataset_samples_test.cpp` | 跟进 `sample()` 新签名；**新增对拍**：两后端 × {seq_len 小/256} × {stride 0/小于 seq} × {batch 1/3} × {跨 doc 窗、末窗 PAD、assistant 掩码、空 test} |
| `modules/nn.dataset.cpp` | 导出新增公开符号（`TextCorpusMode`；`TextSampleSet` 新签名不需改导出表） |

### P1.5（异步预取：让"加载等训练"成立）✅ 已实施

| 文件 | 改动 |
|------|------|
| `include/neuralnet.cpp/dataset_samples.hpp`（或同层新头） | 新增 `TextBatchPrefetcher` / `PreparedStep`：后台线程 + 环形队列 + `lookahead`（默认 4）+ 批内升序合并读 + `Stats`（`data/wait` / stalls） |
| `include/neuralnet.cpp/text_trainer.hpp` | `FitState::do_update` 改为从预取器 `acquire(step)` 取 `PreparedStep`（`valid_target_count` 与 `make_batch` 移出 step 线程）；epoch 切换时把新排列交给预取器，并在 epoch 末尾预取下一步 epoch 的头部 |
| `src/text_trainer_test.cpp` | 端到端不移动（预取只搬顺序，不改内容）；新增"预取开关下逐位相同"的对拍用例 |
| `core_profile.hpp` 接线 | `data/wait` 进 phase 统计（NN_PROFILE 可见） |

### P2（启动收尾 + 文档）✅ 已实施

| 文件 | 改动 |
|------|------|
| `include/neuralnet.cpp/text_train_config.hpp` | `corpus_mode`（取数后端进配方）；`defer_dataset_sha256` + `dataset_sha256_provider`（身份延后计算与其来源） |
| `include/neuralnet.cpp/text_trainer.hpp` | 便捷入口按 `cfg.corpus_mode` 建样本集；`ensure_dataset_sha256()`（懒补齐、幂等、写断点前调用）；`FitState::on_checkpoint` 先补齐再装配状态段 |
| `include/neuralnet.cpp/cli/text_train_config.hpp` | `--data-mode <mapped\|materialize>` / `--prefetch-lookahead <n>` 的帮助与解析族（`parse_text_train_loading_flags`） |
| `src/text_train.cpp` | 样本集按 `cfg.corpus_mode` 建；身份 sha256 的后台线程 + 三态提示（续训即时取 / 后台算 / 不写断点则跳过）；横幅打印加载后端与预取步数 |
| `gui.py` / `gui_web/schema.py` / `cli_controllers.py` | 两个新参数的字段行与 `ARG_TABLE` 条目（`bench/gui_cli_audit.py` 与 `bench/gui_web_audit.py` 双闸 PASS） |
| `src/text_trainer_test.cpp` | 逐位门禁：{mapped, materialize} × {lookahead 0, 4} 的 batch 哈希与训练后参数逐位相同；延后身份用例（provider 只调一次、状态段带上补齐值） |
| `modules/nn.train.cpp` / `modules/nn.cli.cpp` | 导出 `TextCorpusMode`（配方成员类型需对消费方可见） |

文档联动：本节、[`18-roadmap.md`](18-roadmap.md) P2-4 状态、[`27-execution-plan.md`](27-execution-plan.md)、AGENTS §12、[`../usage/02-quickstart-train-infer.md`](../usage/02-quickstart-train-infer.md)。

### P3（条件触发，先测后做）

- **整文件顺序预热**（`prefetch(0, size)` 分段，后台）：仅当实测表明"文件 ≤ RAM 且首 epoch 冷读明显"
  时开启；与随机读抢带宽，默认关。
- 测试集评估也走预取（每 epoch 一次，收益小，后置）。
- 可选顺序策略（块洗牌 / shard 内顺序）：**会改变取样语义 ⇒ 单独裁定**，默认关闭；触发条件见 §6.5
  （带宽受限：小模型 + 大语料）。

### P4（另立项）

- 格式瘦身：token 宽度 `u64 → u16/u32`（词表 32K 足够），文件可缩到 1/4，IO 侧收益最大；
  代价 = `file_version` 2 + 转换器 + 兼容矩阵。**本轮不动**。

## 9. 验收门禁

1. **逐位对拍（新增 ctest）**：`Mapped` vs `Materialized` 的 batch 三元组逐字节相同（覆盖矩阵见 P1 表）；
   预取开启/关闭下同一批内容逐字节相同；既有 `dataset_test` / `dataset_integration_test` 的 `load_text`
   round-trip 断言保持、`text_trainer_test` 端到端不移动。
2. **逐位一致性（✅ `text_trainer_test`）**：{`Mapped`, `Materialized`} × {`prefetch_lookahead` 0, 4}
   四条组合喂给模型的 batch（输入 + 目标 + 掩码 + doc_ids）逐位相同、训练后参数逐位相同；
   `Mapped` vs `Materialized` 的 batch 级对拍另有 `dataset_stream_test`（375 个 batch）。
   取数等待（`prefetch_wait_ns` / `prefetch_stalls`）**只披露不断言**——阈值是机器相关的，
   断言会让 CI 在慢盘上假红。
3. **启动探针**（✅ 已重跑，见 §0 表）：`probe_dataset_load` 的 `open` / `index` / `stream` / `mmap` / `load` 在实现后重跑，
   `open + 首 batch` 的耗时与常驻写回 [`../../research/dataset_load/REPORT.md`](../../research/dataset_load/REPORT.md)。
4. **大集实跑（✅ `fineweb_edu_en_10000mb` 19.95 GB）**：`text_train` d64·2 层、`--max-steps 3`、
   `--save-interval 0` 全程 **4.82 s**（启动 + 3 步 + 存 `.nnmodel`）⇒"启动到第一步"满足 < 5 s；
   常驻不随语料线性增长见 §0 表（393.7 MB）。**取数等待的 p99 不做断言**（机器/盘相关，
   阈值断言会让 CI 在慢盘上假红），一致性由上面第 2 条与 `dataset_stream_test` 保证。
5. **文档审计**（✅ `doc_audit` 全绿）：`python scripts/doc_audit.py` 全绿；`bench/doc_inventory.ps1` 零新增违规（L2 不得出现 `Matrix` 型 I/O）。
6. **submodule（✅ 已推送）**：`kvrec` 0.2.0 在 `origin/main`（`1f36068`），主仓 pin 已更新，
   CPU-only / GPU 两种配置构建通过。

## 10. 风险与边界

| 风险 | 处置 |
|------|------|
| 映射在部分环境不可用（网络盘 / 加密或压缩卷） | `Result` 错误带系统码 + 明确提示改用物化后端；`Materialized` 是正式支持的逃生阀 |
| 常驻内存语义改变（页缓存可回收，`NN_MEM_STATS` 只看堆） | 写进文档与 release-note；报告只看 RSS 与堆两块 |
| 大文件 + 全局洗牌的页故障放大（每 epoch 约 4× 文件字节，量级可推、未实测） | P1.5 预取吃掉延迟；若撞到**带宽**上限（§6.5）再谈顺序策略（需裁定） |
| 预取线程与 step 线程的争用（同一磁盘 + 同一页缓存） | `lookahead` 默认 4（几十 KB），生产者队满即阻塞；`data/wait` / `stalls` 可观测 |
| 预取引出的并发读（映射视图跨线程） | `TextCorpusView::read_tokens` 规定为**只读无状态**，可并发；`ifstream` 兜底后端改为预取器独占一个句柄 |
| 文件被其他进程截断导致映射失效 | 头注释声明为已声明边界（数据集是只读产物） |
| API 破坏（删 `corpus()`、`sample()` 改拥有型） | 调用点仅 4 处（CLI 3 + Trainer 1）+ 1 个测试；按项目规范记 release-note 破坏性变更段 |
| 32 位目标无法映射 > 2/4 GB | 本项目承诺 x64；非 x64 明确报错 |

## 11. 待裁定

| # | 问题 | 倾向 |
|---|------|------|
| D0 | `kvrec` 0.2.0 的**推送**（外发动作）与主仓 submodule pin 更新 | ✅ 已执行：`kvrec` `1f36068` 在 `origin/main`，主仓 pin 已更新 |
| D1 | 默认后端 = `Mapped` 单一生产路径，还是 `Auto` 阈值（小数据物化） | **单一 `Mapped`**：避免"小数据走 A、大数据走 B"的双路径漂移 |
| D2 | 是否接受删除 `TextSampleSet::corpus()`、`sample()` 改拥有型（下一版记破坏性变更） | 接受（调用点少，收益是消除"整段物化"的对外泄口） |
| D3 | 身份哈希异步化（`--resume` 时校验结论晚几秒出现）是否本轮做 | ✅ 已做：CLI 后台线程 + `defer_dataset_sha256` / `dataset_sha256_provider`；续训门禁仍即时取（需要它才继续），其余路径延到首次写断点，不写断点则整段不哈希 |
| D4 | 是否同批做 `load_text` 快解码 | 做（几乎免费，不动任何字节锚） |
| D5 | P4 格式瘦身（`u64 → u16/u32`）是否另立项 | 另立项（收益最大但动格式，与本条正交） |
| D6 | 异步预取（P1.5）是否**默认开启**、`lookahead` 默认值 | 默认开、`lookahead=4`（= 4 步、几十 KB；`0` 可关）；理由是"加载等训练"必须是默认行为，而不是要用户记得开的开关 |
| D7 | 带宽受限时是否引入顺序化取数（shard/块洗牌，会改取样语义） | 先不做：当前 step ≫ 读延迟；仅当实测"磁盘带宽饱和"时再裁定 |
