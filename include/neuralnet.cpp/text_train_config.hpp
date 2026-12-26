// ── text_train_config.hpp（库层）— 文本训练配方 ────────────────────────────
//
// P2b：把"训练循环 + 断点状态段"需要的配方字段上收到库层，供训练驱动
// `TextTrainer` 直接消费；CLI 层 `cli/text_train_config.hpp` 的 `TrainConfig`
// 继承本结构，只额外保留**入口相关**字段（数据集/保存路径/恢复/GPU/日志等）。
// 这样"配方"只有一份定义，就不会出现 CLI 与训练工厂各漂各的默认值。
//
// 本头只依赖数值/精度基础类型（无引擎、无模型），可被 CLI 参数解析层轻量包含。
// ─────────────────────────────────────────────────────────────────────────

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <neuralnet.cpp/core_config.hpp>   // nn::Scalar
#include <neuralnet.cpp/dataset.hpp>       // nn::TextCorpusMode（取数后端）
#include <neuralnet.cpp/precision.hpp>     // nn::PrecisionProfile
#include "train_state.hpp"   // nn::DatasetIdentity（断点状态段的数据身份）

namespace nn
{
// 文本训练配方（epoch × step 循环、lr 调度、记录、断点状态段共用的形状）
//
// ⚠ **配方一致性**：优化器侧字段（`optimizer_name`/`lr`/`weight_decay`/`beta1`/
// `beta2`/`precision`/`max_norm`）的真源是 `TrainingSession` 的 `TrainingConfig`；
// 本结构的同名字段只是"喂给循环/断点状态"的副本，必须与 Session 完全一致
// （`TextTrainer::create` 逐项校验并报错）。起步用 `nn::make_text_train_config(session)`。
//
// **Batch 语义（docs/internal/30）**：`batch_size` 是一次 optimizer update 覆盖的
// 理论 global batch；每次 forward/backward 的 micro batch =
// `batch_size / accum_steps`。`steps_per_epoch` 与计数器均以 update step 为单位。
//
// 默认值 = 原 `text_train` CLI 默认值（2026-10 口径）。`seq_len` 的 CLI 默认
// 是 `nn::GPT_SEQ_LEN`（当前 256），CLI 构造 TrainConfig 时显式对齐一次，
// 避免本头反向依赖 domain_gpt。
struct TextTrainConfig
{
    // ── 数据网格（样本/step 的派生根）────────────────────────────────────
    std::size_t seq_len = 256;   // 每个训练样本（窗口）的 token 数
    std::size_t stride = 0;      // 窗口步长；0 = seq_len（不重叠）
    std::size_t batch_size = 32; // global batch（一次 optimizer update）
    int epochs = 10;
    int start_epoch = 0;         // resume 后从第几个 epoch 继续（0-based）
    std::size_t start_step = 0;  // resume 后本 epoch 内从第几步继续（0-based）
    std::size_t max_steps = 0;   // 本进程最多训练步数（0 = 按 epoch 跑完）
    std::size_t accum_steps = 1; // 梯度累积次数；micro = batch_size / accum_steps

    // ── 学习率调度 ───────────────────────────────────────────────────────
    // schedule 名单由 `nn::lr_schedule_names()` 给出（lr_scheduler.hpp 是唯一真源）
    std::string lr_schedule = "fixed";
    Scalar lr = 0.001f;
    Scalar min_lr = 1e-6f;
    int warmup_epochs = 0;
    std::size_t warmup_steps = 0;
    std::vector<Scalar> lr_per_epoch;

    // ── 记录 / 断点 ──────────────────────────────────────────────────────
    std::size_t log_interval = 50;
    std::size_t save_interval = 100;
    bool grad_log = false;
    // 每 epoch shuffle 的种子；0 = 每进程从 random_device 取（默认，不可复现），
    // 非 0 = 固定种子（同种子同数据 ⇒ 同 batch 顺序，用于可复现实验/单测）。
    std::uint64_t shuffle_seed = 0;

    // ── 训练期配方（也写进断点状态段，续训时是权威）──────────────────────
    Scalar max_norm = 0.0f;              // 0 = 不裁剪
    // 默认值 = CLI `--optimizer` 的默认值（`text_train` 口径），**不是**
    // `TrainingConfig::optimizer` 的默认值（adamw）；两者都默认构造时
    // `TextTrainer::create` 会按"配方一致性"报错，起步请用
    // `nn::make_text_train_config(session)` 从 Session 派生。
    std::string optimizer_name = "adam";
    Scalar weight_decay = 0.01f;
    Scalar beta1 = 0.9f;
    Scalar beta2 = 0.999f;
    PrecisionProfile precision{};        // 默认全 F32（零回归）

    // ── 数据身份（断点状态段；也参与 continue-training 门禁）──────────────
    // 调用方（CLI）已算好 sha256/身份时直接填入——避免大文件被重复哈希；
    // 未填的字段由训练工厂从样本集合补齐（sha256 空 = 工厂自行计算整文件摘要）。
    DatasetIdentity identity{};
    // 大集启动优化（docs/internal/39 §8 P2）：`identity.sha256` 为空时**不**在构造期
    // 哈希整文件，而是延到首次写断点状态（或调用方显式 `ensure_dataset_sha256()`）
    // 时算一次并缓存。断点续训的门禁需要身份，那条路径仍即时算。
    bool defer_dataset_sha256 = false;
    // 延后计算的来源：通常在 CLI 侧由一个后台线程承担——启动即开始哈希，写断点时
    // 才取结果，首个训练步不再等它（大集上这是几十秒到几分钟）。空 = 届时现算。
    std::function<exstl::Result<std::string>()> dataset_sha256_provider;

    // ── 数据加载（docs/internal/39）────────────────────────────────────────
    // 语料取数后端：`Mapped`（默认）= 只读映射直读，打开 O(1)、不整段物化；
    // `Materialized` = 整段常驻（映射不可用的环境：网络盘 / 加密或压缩卷；
    // 也是两条后端逐位对拍的参考实现）。只影响"怎么读"，不改样本网格。
    TextCorpusMode corpus_mode = TextCorpusMode::Mapped;
    // 后台线程提前装配未来这么多**步**的 micro-batch，训练线程只取不算：
    // 0 = 关闭（每步同步装配，便于逐位对照与排障）；默认 4（几十 KB，足以覆盖读延迟）。
    std::size_t prefetch_lookahead = 4;
};
} // namespace nn
