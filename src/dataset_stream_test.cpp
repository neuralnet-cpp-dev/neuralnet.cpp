// ── dataset_stream_test — 流式取数后端与异步预取（P1/P1.5 验收门禁）──────────
//
// 设计出处：docs/internal/39-dataset-streaming.md（§5 后端 / §6 预取 / §9 门禁）。
// 锁住四件事：
//   [1] **逐位对拍**：`Mapped` 与 `Materialized` 两后端在
//       {seq_len}×{stride}×{batch} 矩阵上产出的 input / flat_targets / flat_mask /
//       doc_ids / valid_tokens 逐字节相同（覆盖跨 doc 窗、末窗 PAD、assistant 掩码）
//   [2] **O(1) 元数据**：Dataset::token_count / doc_count 与 load_text 的物化结果一致
//   [3] **sample(i) / masked_token_count** 两后端一致
//   [4] **异步预取**：TextBatchPrefetcher 的产出与同步 make_batch 逐字节相同；
//       lookahead=0（退化同步）与乱序 acquire 语义正确
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#define NN_TEST_COUNTER g_failures
#include "test_common.hpp"
#include <kvrec/kvrecord.hpp>
import nn.cli;
import nn.core;
import nn.dataset;
import nn.domain;
import nn.engine;
import nn.expr;
import nn.kvrecord;
import nn.layer;
import nn.loss;
import nn.model;
import nn.opt;
import nn.tokenizer;
import nn.train;

int g_failures = 0;

namespace
{
void write_file(const std::string& path, const std::string& bytes)
{
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// 组装一个最小 .nndataset（与 dataset_samples_test 同一构造器）
std::string make_dataset_file(const std::string& path,
                              const std::vector<std::vector<std::size_t>>& train,
                              const std::vector<std::vector<std::size_t>>& test,
                              const std::string& loss_scope,
                              const std::vector<std::vector<unsigned char>>& train_masks = {})
{
    nn::NndatasetBuild b;
    b.vocab_kvrec.set("size", static_cast<std::uint64_t>(16));
    b.source_path = "synthetic";
    b.source_sha256 = std::string(64, 'a');
    b.source_docs = train.size();
    b.loss_scope = loss_scope;
    b.tool = "dataset_stream_test";
    b.created = 1;
    b.train_docs = train;
    b.train_masks = train_masks;
    b.test_docs = test;
    if (loss_scope == "assistant") b.test_masks = train_masks;

    std::ostringstream oss;
    const auto wr = nn::write_nndataset(oss, b);
    if (!wr) EX_ASSERT_ALWAYS(false, ("dataset_stream_test: write_nndataset 失败: " +
                                      wr.error().message).c_str());
    write_file(path,
               nn::write_file_label(nn::NNDATASET_MAGIC, nn::NNDATASET_FILE_VERSION) + oss.str());
    return path;
}

bool same_batch(const nn::TextSampleBatch& a, const nn::TextSampleBatch& b)
{
    if (a.batch != b.batch || a.seq_len != b.seq_len || a.valid_tokens != b.valid_tokens)
        return false;
    if (a.flat_targets != b.flat_targets || a.flat_mask != b.flat_mask ||
        a.doc_ids != b.doc_ids)
        return false;
    if (a.input.rows() != b.input.rows() || a.input.cols() != b.input.cols()) return false;
    const auto sa = a.input.span();
    const auto sb = b.input.span();
    for (std::size_t i = 0; i < sa.size(); ++i)
        if (sa[i] != sb[i]) return false;
    return true;
}

// ── [1]+[2]+[3] 两后端在矩阵上逐位对拍 ─────────────────────────────────
void test_backends_bitwise(const std::string& path)
{
    auto ds_r = nn::Dataset::open(path);
    CHECK(ds_r, "[bitwise] Dataset::open");
    if (!ds_r) return;
    const nn::Dataset& ds = *ds_r;

    // O(1) 元数据 == 物化结果
    auto corpus_r = ds.load_text(nn::DatasetSubset::Train);
    CHECK(corpus_r, "[bitwise] load_text");
    if (!corpus_r) return;
    CHECK(ds.token_count(nn::DatasetSubset::Train) == corpus_r->token_flow.size(),
          "[meta] token_count(O(1)) == 物化 token 数");
    CHECK(ds.token_count(nn::DatasetSubset::Test) ==
              [&]
              {
                  auto t = ds.load_text(nn::DatasetSubset::Test);
                  return t ? t->token_flow.size() : std::size_t{0};
              }(),
          "[meta] token_count(test) 与物化一致");

    const std::size_t seq_cases[] = {1, 3, 4, 8};
    const std::size_t stride_cases[] = {0, 1, 2, 5};
    const std::size_t batch_cases[] = {1, 2, 3};
    std::size_t combos = 0;

    for (std::size_t seq : seq_cases)
        for (std::size_t stride : stride_cases)
        {
            const nn::TextWindowConfig win{seq, stride, /*pad_id=*/37};
            auto mapped_r = nn::TextSampleSet::create(ds, nn::DatasetSubset::Train, win,
                                                      nn::TextCorpusMode::Mapped);
            auto mat_r = nn::TextSampleSet::create(ds, nn::DatasetSubset::Train, win,
                                                   nn::TextCorpusMode::Materialized);
            CHECK(mapped_r && mat_r, "[bitwise] create(Mapped/Materialized)");
            if (!mapped_r || !mat_r) return;
            const nn::TextSampleSet& a = *mapped_r;
            const nn::TextSampleSet& b = *mat_r;

            CHECK(a.sample_count() == b.sample_count() && a.token_count() == b.token_count(),
                  "[bitwise] 样本数 / token 数一致");

            // sample(i)
            for (std::size_t i = 0; i < a.sample_count(); ++i)
            {
                auto wa = a.sample(i);
                auto wb = b.sample(i);
                CHECK(wa && wb, "[bitwise] sample(i) 两后端均成功");
                if (!wa || !wb) break;
                if (wa->tokens != wb->tokens || wa->doc_ids != wb->doc_ids ||
                    wa->loss_mask != wb->loss_mask || wa->offset != wb->offset ||
                    wa->valid_len != wb->valid_len)
                {
                    CHECK(false, "[bitwise] sample(i) 逐字节一致");
                    return;
                }
            }

            // batch 装配
            for (std::size_t bs : batch_cases)
            {
                for (std::size_t off = 0; off < a.sample_count(); off += bs)
                {
                    std::vector<std::size_t> idx;
                    for (std::size_t k = 0; k < bs && off + k < a.sample_count(); ++k)
                        idx.push_back(off + k);
                    if (idx.empty()) continue;
                    nn::TextSampleBatch ba;
                    nn::TextSampleBatch bb;
                    const auto ra = a.make_batch(idx, ba);
                    const auto rb = b.make_batch(idx, bb);
                    if (!ra || !rb || !same_batch(ba, bb))
                    {
                        CHECK(false, "[bitwise] make_batch 两后端逐字节一致");
                        std::printf("         （seq=%zu stride=%zu batch=%zu off=%zu）\n", seq,
                                    stride, bs, off);
                        return;
                    }
                    const auto ua = a.valid_target_count(idx);
                    const auto ub = b.valid_target_count(idx);
                    if (!ua || !ub || *ua != *ub || *ua != *ra)
                    {
                        CHECK(false, "[bitwise] valid_target_count 两后端一致且等于 make_batch 计数");
                        return;
                    }
                    ++combos;
                }
            }
        }
    CHECK(combos > 100, "[bitwise] 组合覆盖数 > 100");
    std::printf("         （共对拍 %zu 个 batch）\n", combos);

    // masked_token_count（assistant 数据集才有意义；all 时 == token 数）
    auto mapped_r = nn::TextSampleSet::create(ds, nn::DatasetSubset::Train,
                                              nn::TextWindowConfig{4, 0, 37},
                                              nn::TextCorpusMode::Mapped);
    auto mat_r = nn::TextSampleSet::create(ds, nn::DatasetSubset::Train,
                                           nn::TextWindowConfig{4, 0, 37},
                                           nn::TextCorpusMode::Materialized);
    auto ca = mapped_r ? mapped_r->masked_token_count() : exstl::Result<std::uint64_t>{};
    auto cb = mat_r ? mat_r->masked_token_count() : exstl::Result<std::uint64_t>{};
    CHECK(ca && cb && *ca == *cb, "[bitwise] masked_token_count 两后端一致");
    if (ca) CHECK(*ca == ds.token_count(nn::DatasetSubset::Train), "[bitwise] all 子集 = 全 token");
}

// ── [4] 异步预取：产出与同步装配逐字节相同 ─────────────────────────────
void test_prefetcher(const std::string& path)
{
    auto ds_r = nn::Dataset::open(path);
    CHECK(ds_r, "[prefetch] Dataset::open");
    if (!ds_r) return;
    const nn::TextWindowConfig win{4, 0, 37};
    auto set_r = nn::TextSampleSet::create(*ds_r, nn::DatasetSubset::Train, win);
    CHECK(set_r, "[prefetch] create");
    if (!set_r) return;
    const nn::TextSampleSet& set = *set_r;

    const std::size_t samples = set.sample_count();
    CHECK(samples >= 4, "[prefetch] 样本数足够构造多步");

    std::vector<std::size_t> order;
    order.reserve(samples);
    for (std::size_t i = 0; i < samples; ++i) order.push_back(i);

    for (std::size_t batch_size : {std::size_t{1}, std::size_t{2}, std::size_t{3}})
    {
        for (std::size_t accum : {std::size_t{1}, std::size_t{2}})
        {
            if (batch_size % accum != 0) continue;
            const std::size_t micro = batch_size / accum;
            for (std::size_t lookahead : {std::size_t{0}, std::size_t{1}, std::size_t{4}})
            {
                nn::TextBatchPrefetcher pf(set, batch_size, micro, lookahead);
                pf.restart_epoch(order, 0);
                const std::size_t steps = pf.steps_per_epoch();
                CHECK(steps == set.steps_per_epoch(batch_size),
                      "[prefetch] steps_per_epoch 与样本集派生量一致");

                for (std::size_t s = 0; s < steps; ++s)
                {
                    auto ps_r = pf.acquire(s);
                    if (!ps_r)
                    {
                        CHECK(false, "[prefetch] acquire 成功");
                        std::printf("         （%s）\n", ps_r.error().message.c_str());
                        return;
                    }
                    const nn::PreparedStep& ps = **ps_r;
                    CHECK(ps.step == s, "[prefetch] 返回的步号正确");
                    const std::size_t off = s * batch_size;
                    const std::size_t n = std::min(batch_size, samples - off);
                    const std::size_t micro_count = (n + micro - 1) / micro;
                    CHECK(ps.micros.size() == micro_count, "[prefetch] micro 数正确");
                    if (ps.micros.size() != micro_count) return;
                    for (std::size_t m = 0; m < micro_count; ++m)
                    {
                        const std::size_t mo = m * micro;
                        const std::size_t mn = std::min(micro, n - mo);
                        std::vector<std::size_t> idx(order.begin() +
                                                         static_cast<std::ptrdiff_t>(off + mo),
                                                     order.begin() + static_cast<std::ptrdiff_t>(
                                                                        off + mo + mn));
                        nn::TextSampleBatch expect;
                        const auto r = set.make_batch(idx, expect);
                        if (!r || !same_batch(expect, ps.micros[m]))
                        {
                            CHECK(false, "[prefetch] 预取产出与同步装配逐字节一致");
                            std::printf("         （batch=%zu micro=%zu lookahead=%zu step=%zu）\n",
                                        batch_size, micro, lookahead, s);
                            return;
                        }
                    }
                }

                // 换 epoch：新顺序（逆序）后第一步必须按新顺序产出
                std::vector<std::size_t> rev(order.rbegin(), order.rend());
                pf.restart_epoch(rev, 0);
                auto ps_r = pf.acquire(0);
                CHECK(ps_r, "[prefetch] 换 epoch 后 acquire 成功");
                if (ps_r && !(*ps_r)->micros.empty())
                {
                    std::vector<std::size_t> idx0(rev.begin(),
                                                  rev.begin() + static_cast<std::ptrdiff_t>(
                                                                    std::min(micro, samples)));
                    nn::TextSampleBatch expect;
                    const auto r = set.make_batch(idx0, expect);
                    CHECK(r && same_batch(expect, (*ps_r)->micros[0]),
                          "[prefetch] 换 epoch 后按新顺序装配");
                }
                // 乱序请求：跳过中间若干步仍返回正确内容
                if (steps > 2)
                {
                    auto skip_r = pf.acquire(steps - 1);
                    CHECK(skip_r && (*skip_r)->step == steps - 1, "[prefetch] 跳步 acquire 正确");
                }
                pf.stop();
            }
        }
    }
}

// ── [5] assistant 掩码数据集上也要逐位对拍 ──────────────────────────────
void test_assistant_mask_backends(const std::string& path)
{
    auto ds_r = nn::Dataset::open(path);
    CHECK(ds_r, "[assistant] open");
    if (!ds_r) return;
    const nn::TextWindowConfig win{4, 2, 37};
    auto a_r = nn::TextSampleSet::create(*ds_r, nn::DatasetSubset::Train, win,
                                         nn::TextCorpusMode::Mapped);
    auto b_r = nn::TextSampleSet::create(*ds_r, nn::DatasetSubset::Train, win,
                                         nn::TextCorpusMode::Materialized);
    CHECK(a_r && b_r, "[assistant] create 两后端");
    if (!a_r || !b_r) return;

    const auto ma = a_r->masked_token_count();
    const auto mb = b_r->masked_token_count();
    CHECK(ma && mb && *ma == *mb, "[assistant] masked_token_count 两后端一致");
    // 掩码 [1,0,1,1,0] ⇒ 3 个位置为 1
    CHECK(ma && *ma == 3, "[assistant] masked_token_count 计数正确");

    for (std::size_t off = 0; off < a_r->sample_count(); ++off)
    {
        std::vector<std::size_t> idx{off};
        nn::TextSampleBatch ba;
        nn::TextSampleBatch bb;
        const auto ra = a_r->make_batch(idx, ba);
        const auto rb = b_r->make_batch(idx, bb);
        if (!ra || !rb || !same_batch(ba, bb))
        {
            CHECK(false, "[assistant] make_batch 两后端逐字节一致");
            return;
        }
    }
}
}  // namespace

int main()
{
    std::printf("dataset_stream_test:\n");

    const std::string all_path = "dataset_stream_test_all.nndataset";
    make_dataset_file(all_path,
                      {{1, 2, 3, 4, 5}, {6, 7, 8}, {9, 10, 11}, {12}, {13, 14, 15, 16}, {17, 18},
                       {19, 20, 21, 22}, {23}},
                      {{1, 2}, {3}}, "all");
    test_backends_bitwise(all_path);
    test_prefetcher(all_path);

    const std::string asst_path = "dataset_stream_test_asst.nndataset";
    make_dataset_file(asst_path, {{1, 2, 3, 4, 5}}, {}, "assistant", {{{1, 0, 1, 1, 0}}});
    test_assistant_mask_backends(asst_path);

    std::error_code ec;
    std::filesystem::remove(all_path, ec);
    std::filesystem::remove(asst_path, ec);

    std::printf("\ndataset_stream_test: %d failure(s)\n", g_failures);
    return g_failures != 0 ? 1 : 0;
}
