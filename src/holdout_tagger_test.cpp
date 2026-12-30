// ── holdout_tagger_test — 留出任务（S01 第 4 项 / 42 号 §11.2 V05）─────────
//
// 待证命题：通用实现冻结后，**只新增数学与数据声明**（holdout_tagger_decl.hpp）
// 就能在真实训练事务里完成"数据 → 可恢复的参数更新"，且 CPU 与 Vulkan 同口径。
//
// 受测入口（与两条产品路径完全同一套）：
//   RunDriver::create / fit（epoch 循环、lr 接线、断点节奏）
//     → RunDriver::train_update（微批组 = 一次事务）
//     → CrossEntropyBatch::execute → TrainingSession::train_step
//     → Model::forward / CrossEntropyLoss::forward_sparse_sum / Model::backward
//
// 判据分层（42 号 §11.1）：
//   [0] 数据声明自洽：规则、mask、batch-major 列序、确定性（同种子同数据）。
//   [1] 独立参考：double 手算 CE + 中心差分（h=1e-2）对拍**整链**解析梯度
//       （Embedding → 编码层 → 线性头），并给出"被缩放梯度必须判失败"的红灯。
//   [2] 真实训练：20 epoch × 3 步（批 4 / 累积 2），loss 下降、训练集与留出集
//       准确率、每步一次参数写与一次清梯度、编码器参数确实移动。
//   [3] 恢复：驱动自身节奏写出的 .nnckpt → 新引擎/新会话 resume → 续跑 3 步与
//       不间断直跑**逐位一致**；换 lr 的对照必须不同（判据有判别力）。
//   [4] 形状变化：另一份声明参数（vocab/seq_len/d_model/heads/d_ff/classes 全变）
//       直接训练；批宽 1..3 复用同一模型；列数不整除 seq_len 必须明确报错。
//   [5] 规格往返：.nnckpt 的 spec 头按类型名 "HoldoutTagger" 读回并参与
//       load_model 架构校验；架构不符的 resume 必须失败。
// ─────────────────────────────────────────────────────────────────────────

#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <exstl/error_macros.hpp>
#include "test_common.hpp"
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

#include "holdout_tagger_decl.hpp"

int g_fail = 0;

namespace
{

using holdout::TaggerConfig;

// ── 独立参考（double）：交叉熵均值 + 对 logits 的梯度 ────────────────────
// logits 布局 = (classes, cols) 行主序（Engine::to_matrix 口径）。
struct Reference
{
    double loss = 0;
    std::vector<double> dlogits;
};

[[nodiscard]] Reference reference_ce(const std::vector<nn::Scalar>& logits, std::size_t classes,
                                     std::size_t cols, const std::vector<std::size_t>& labels,
                                     const std::vector<float>& mask, std::size_t units)
{
    Reference out;
    out.dlogits.assign(classes * cols, 0.0);
    if (units == 0) return out;
    const double inv_units = 1.0 / static_cast<double>(units);
    std::vector<double> prob(classes);
    for (std::size_t c = 0; c < cols; ++c)
    {
        if (!(mask[c] > 0.5f)) continue;
        const double top = [&]
        {
            double m = -std::numeric_limits<double>::infinity();
            for (std::size_t r = 0; r < classes; ++r)
                m = std::max(m, static_cast<double>(logits[r * cols + c]));
            return m;
        }();
        double sum = 0;
        for (std::size_t r = 0; r < classes; ++r)
        {
            prob[r] = std::exp(static_cast<double>(logits[r * cols + c]) - top);
            sum += prob[r];
        }
        const std::size_t label = labels[c];
        EX_ASSERT_ALWAYS(label < classes, "reference_ce: 标签越界");
        out.loss +=
            -(static_cast<double>(logits[label * cols + c]) - top - std::log(sum)) * inv_units;
        for (std::size_t r = 0; r < classes; ++r)
            out.dlogits[r * cols + c] = (prob[r] / sum - (r == label ? 1.0 : 0.0)) * inv_units;
    }
    return out;
}

[[nodiscard]] std::vector<nn::Scalar> as_scalar(std::vector<double> v)
{
    std::vector<nn::Scalar> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        out[i] = static_cast<nn::Scalar>(v[i]);
    return out;
}

// 一个 batch 视图 → 引擎张量（ids 按 Embedding 的索引张量形状 (N, 1)）
[[nodiscard]] exstl::Result<nn::Tensor> upload_ids(nn::ComputeEngine& engine,
                                                   const holdout::BatchView& view)
{
    return nn::upload_span(engine, view.ids.size(), 1, nn::Precision::F32,
                           std::span<const nn::Scalar>(view.ids));
}

// ── [0] 数据声明自洽 ─────────────────────────────────────────────────────
void test_data_declaration()
{
    std::cout << "\n── [0] 数据声明：规则 / mask / 列序 / 确定性 ──\n";
    const TaggerConfig cfg{5, 5, 8, 2, 12, 3};
    const auto a = holdout::make_corpus(cfg, 4, 12345);
    const auto b = holdout::make_corpus(cfg, 4, 12345);
    const auto c = holdout::make_corpus(cfg, 4, 999);
    CHECK_EX(a.tokens == b.tokens && a.labels == b.labels && a.mask == b.mask,
             "同种子 ⇒ 逐位相同的语料");
    CHECK_EX(a.tokens != c.tokens, "不同种子 ⇒ 不同语料（不是常量夹具）");

    bool rule_ok = true;
    bool mask_ok = true;
    bool range_ok = true;
    for (std::size_t s = 0; s < a.samples; ++s)
    {
        for (std::size_t t = 0; t < a.seq_len; ++t)
        {
            const std::size_t i = s * a.seq_len + t;
            const auto token = static_cast<std::size_t>(a.tokens[i]);
            if (token >= cfg.vocab) range_ok = false;
            if (a.labels[i] != holdout::tag_label(token, cfg)) rule_ok = false;
            const float want = (t < a.ignore[s]) ? 0.0f : 1.0f;
            if (a.mask[i] != want) mask_ok = false;
        }
    }
    CHECK_EX(rule_ok, "标签 = (3*token + 1) mod classes（声明规则的独立复算）");
    CHECK_EX(mask_ok, "mask = 1 仅在被忽略前缀之后");
    CHECK_EX(range_ok, "token id 落在 [0, vocab)");

    const std::size_t idx[] = {2, 0, 3};
    auto view = holdout::assemble(a, std::span<const std::size_t>(idx, 3));
    CHECK_EX(view.has_value(), "装配 batch");
    if (!view) return;
    bool layout_ok = true;
    std::size_t units = 0;
    for (std::size_t bi = 0; bi < view->count; ++bi)
    {
        for (std::size_t t = 0; t < view->seq_len; ++t)
        {
            const std::size_t from = idx[bi] * a.seq_len + t;
            const std::size_t to = bi * view->seq_len + t;
            if (view->ids[to] != a.tokens[from] || view->labels[to] != a.labels[from] ||
                view->mask[to] != a.mask[from])
                layout_ok = false;
        }
    }
    for (float m : view->mask)
        if (m > 0.5f) ++units;
    CHECK_EX(layout_ok, "batch-major 列序 i = b*seq_len + t");
    CHECK_EX(units == view->units, "有效单位 = 掩码内位置数");

    auto part = holdout::slice(*view, 1, 3);
    CHECK_EX(part.count == 2 && part.seq_len == view->seq_len &&
                 part.ids.front() == view->ids[view->seq_len],
             "微批切片保持列序（样本区间 = 连续列区间）");
    CHECK_EX(!holdout::assemble(a, std::span<const std::size_t>()).has_value(),
             "空 batch 明确报错");
    const std::size_t bad[] = {9};
    CHECK_EX(!holdout::assemble(a, std::span<const std::size_t>(bad, 1)).has_value(),
             "越界样本下标明确报错");
}

// ── [1] 独立参考：double CE + 中心差分对拍整链解析梯度 ───────────────────
void test_gradient_reference(nn::ComputeEngine& engine)
{
    std::cout << "\n── [1] 独立参考：中心差分 vs 整链解析梯度 ──\n";
    const TaggerConfig cfg{3, 2, 4, 2, 6, 2};
    auto model_r = holdout::build_tagger_model(engine, cfg);
    CHECK_EX(model_r.has_value(), "建留出模型");
    if (!model_r) return;
    auto model = std::move(*model_r);

    const auto corpus = holdout::make_corpus(cfg, 1, 7);
    const std::size_t idx[] = {0};
    auto view_r = holdout::assemble(corpus, std::span<const std::size_t>(idx, 1));
    CHECK_EX(view_r.has_value(), "装配 batch");
    if (!view_r) return;
    const auto view = std::move(*view_r);

    auto input_r = upload_ids(engine, view);
    CHECK_EX(input_r.has_value(), "上传 ids");
    if (!input_r) return;
    const nn::Tensor input = std::move(*input_r);

    auto loss_of_forward = [&]() -> double
    {
        auto lg = model.forward(input);
        if (!lg) return std::numeric_limits<double>::quiet_NaN();
        auto host = nn::download_vector(engine, *lg);
        if (!host) return std::numeric_limits<double>::quiet_NaN();
        return reference_ce(*host, cfg.classes, lg->cols(), view.labels, view.mask, view.units)
            .loss;
    };

    EX_UNWRAP(model.zero_grad());
    auto logits_r = model.forward(input);
    CHECK_EX(logits_r.has_value(), "前向");
    if (!logits_r) return;
    auto logits_host = nn::download_vector(engine, *logits_r);
    CHECK_EX(logits_host.has_value(), "回读 logits");
    if (!logits_host) return;
    const std::size_t cols = logits_r->cols();
    const auto ref =
        reference_ce(*logits_host, cfg.classes, cols, view.labels, view.mask, view.units);
    std::printf("     logits %zux%zu  参考 loss = %.6f\n", cfg.classes, cols, ref.loss);

    auto dlogits = as_scalar(ref.dlogits);
    auto grad_r = nn::upload_span(engine, cfg.classes, cols, nn::Precision::F32,
                                  std::span<const nn::Scalar>(dlogits));
    CHECK_EX(grad_r.has_value(), "上传独立参考的 dlogits");
    if (!grad_r) return;
    auto bw = model.backward(*grad_r);
    CHECK_EX(bw.has_value(), "反向（模型梯度由本步产生）");
    if (!bw) return;

    auto g_lr = nn::download_vector(engine, *bw);
    CHECK_EX(g_lr.has_value() && g_lr->size() == view.ids.size(), "输入梯度形状镜像 ids");
    if (g_lr)
    {
        double max_abs = 0;
        for (nn::Scalar v : *g_lr)
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
        std::printf("     |dInput|max = %.3e（Embedding 之后不可导，应为 0）\n", max_abs);
        CHECK_EX(max_abs == 0.0, "Embedding 的输入梯度为 0（索引不可导）");
    }

    auto params = model.parameters();
    auto grads = model.param_gradients();
    CHECK_EX(!params.empty() && params.size() == grads.size(), "参数与梯度一一对应");

    // 中心差分：逐坐标 ±h，loss 由**同一个** double 参考计算（不含解析梯度）
    constexpr double kH = 1e-2;
    std::vector<double> fd;
    std::vector<double> an;
    for (std::size_t pi = 0; pi < params.size(); ++pi)
    {
        auto base_r = nn::download_vector(engine, params[pi].get());
        auto an_r = nn::download_vector(engine, grads[pi].get());
        CHECK_EX(base_r.has_value() && an_r.has_value(), "下载参数 / 梯度");
        if (!base_r || !an_r) return;
        auto base = std::move(*base_r);
        auto analytic = std::move(*an_r);
        for (std::size_t ci = 0; ci < base.size(); ++ci)
        {
            const nn::Scalar original = base[ci];
            base[ci] = original + static_cast<nn::Scalar>(kH);
            EX_UNWRAP(engine.write(params[pi].get(), std::span(base)));
            const double plus = loss_of_forward();
            base[ci] = original - static_cast<nn::Scalar>(kH);
            EX_UNWRAP(engine.write(params[pi].get(), std::span(base)));
            const double minus = loss_of_forward();
            base[ci] = original;
            EX_UNWRAP(engine.write(params[pi].get(), std::span(base)));
            fd.push_back((plus - minus) / (2.0 * kH));
            an.push_back(static_cast<double>(analytic[ci]));
        }
    }
    CHECK_EX(!fd.empty(), "差分坐标数 > 0");
    if (fd.empty()) return;

    double max_abs_err = 0;
    double max_rel_err = 0;
    std::size_t mismatches = 0;
    std::size_t nontrivial = 0;
    for (std::size_t i = 0; i < fd.size(); ++i)
    {
        const double err = std::fabs(fd[i] - an[i]);
        const double tol = 3e-3 + 0.03 * std::fabs(an[i]);
        max_abs_err = std::max(max_abs_err, err);
        max_rel_err = std::max(max_rel_err, err / (1.0 + std::fabs(an[i])));
        if (std::fabs(an[i]) > 1e-3) ++nontrivial;
        if (!(err <= tol)) ++mismatches;
    }
    std::printf("     坐标 %zu（其中 |梯度| > 1e-3 的 %zu 个）   max|fd-an| = %.3e   max 相对偏差 "
                "= %.3e\n",
                fd.size(), nontrivial, max_abs_err, max_rel_err);
    CHECK_EX(mismatches == 0, "全部坐标：中心差分 ≈ 解析梯度");
    CHECK_EX(nontrivial >= 40, "多数坐标梯度非平凡（编码层在计算图内，不是残差直通）");

    // 红灯：同一判据必须能识别"被缩放的梯度"（否则上面的通过没有判别力）
    std::size_t detect = 0;
    for (std::size_t i = 0; i < fd.size(); ++i)
    {
        const double scaled = 1.5 * an[i];
        if (!(std::fabs(fd[i] - scaled) <= 3e-3 + 0.03 * std::fabs(scaled))) ++detect;
    }
    CHECK_EX(detect > 0, "判据能识别被 1.5 倍缩放的梯度（红灯对照）");
}

// ── 训练域：与两条产品路径同形的 do_update（取批 / 切微批 / train_update）──
struct Domain
{
    holdout::Corpus corpus;
    TaggerConfig cfg;
    nn::CrossEntropyLoss loss;
    std::size_t micro = 1;
    std::vector<double> step_loss;
    std::size_t updates = 0;

    [[nodiscard]] exstl::Result<nn::UpdateOutcome> do_update(nn::ComputeEngine& engine,
                                                             nn::BatchSource& source,
                                                             nn::TrainingSession& session,
                                                             std::size_t step, nn::Scalar lr)
    {
        EX_TRY(at, source.next(step));
        const auto* global = std::any_cast<holdout::BatchView>(&at->payload);
        if (global == nullptr) EX_FAIL("HoldoutTagger: batch 载荷类型不符");
        std::vector<holdout::BatchView> parts;
        for (std::size_t begin = 0; begin < global->count; begin += micro)
            parts.push_back(holdout::slice(*global, begin, std::min(begin + micro, global->count)));

        nn::TrainingStepOptions options;
        options.lr = lr;
        options.normalization_units = at->units;
        auto prepare = [this, &engine,
                        &parts](std::size_t i) -> exstl::Result<nn::CrossEntropyBatch>
        {
            const auto& mb = parts[i];
            EX_TRY(input, upload_ids(engine, mb));
            return nn::CrossEntropyBatch{this->loss,
                                         std::move(*input),
                                         {},
                                         {},
                                         std::span<const std::size_t>(mb.labels),
                                         std::span<const nn::Scalar>(mb.mask),
                                         this->cfg.classes};
        };
        EX_TRY(rep, nn::RunDriver::train_update(session, parts.size(), options, prepare));
        if (rep->aborted) return nn::UpdateOutcome{false, true, at->samples};
        if (rep->parameters_updated) ++updates;
        EX_TRY(values, nn::download_vector(engine, rep->loss_sum));
        const double mean =
            -static_cast<double>((*values)[0]) / static_cast<double>(rep->loss_units);
        step_loss.push_back(mean);
        nn::UpdateOutcome out;
        out.parameters_updated = rep->parameters_updated;
        out.samples = at->samples;
        out.loss = static_cast<nn::Scalar>(mean);
        out.has_loss = true;
        return out;
    }

    [[nodiscard]] nn::RunHooks make_hooks(nn::ComputeEngine& engine, nn::BatchSource& source)
    {
        nn::RunHooks h;
        h.do_update = [this, &engine,
                       &source](nn::TrainingSession& session,
                                const nn::UpdateRequest& req) -> exstl::Result<nn::UpdateOutcome>
        { return do_update(engine, source, session, req.step, req.lr); };
        return h;
    }
};

[[nodiscard]] Domain make_domain(const holdout::Corpus& corpus, const TaggerConfig& cfg,
                                 std::size_t micro)
{
    Domain d;
    d.corpus = corpus;
    d.cfg = cfg;
    d.micro = micro;
    return d;
}

[[nodiscard]] nn::IndexedBatchSource::AssembleFn make_assembler(const holdout::Corpus& corpus)
{
    return
        [&corpus](
            std::span<const std::size_t> indices) -> exstl::Result<std::pair<std::any, std::size_t>>
    {
        EX_TRY(view, holdout::assemble(corpus, indices));
        const std::size_t units = (*view).units;
        return std::pair{std::any(std::move(*view)), units};
    };
}

[[nodiscard]] nn::IndexedBatchSource make_source(const holdout::Corpus& corpus, std::size_t batch,
                                                 bool drop_last)
{
    auto r = nn::IndexedBatchSource::create(corpus.samples, batch, 0, make_assembler(corpus),
                                            /*shuffle=*/false, drop_last);
    EX_ASSERT_ALWAYS(r, "holdout: 建 batch 源");
    return std::move(*r);
}

// ── 评估：逐批前向 + argmax（不走训练事务，只读）────────────────────────
struct Accuracy
{
    double correct = 0;
    double total = 0;
    double mean_loss = 0;
    [[nodiscard]] double ratio() const { return total > 0 ? correct / total : 0.0; }
};

[[nodiscard]] Accuracy evaluate(nn::ComputeEngine& engine, nn::Model& model,
                                const TaggerConfig& cfg, const holdout::Corpus& corpus,
                                std::size_t batch)
{
    Accuracy out;
    double loss_sum = 0;
    std::size_t loss_units = 0;
    for (std::size_t begin = 0; begin < corpus.samples; begin += batch)
    {
        const std::size_t count = std::min(batch, corpus.samples - begin);
        std::vector<std::size_t> indices(count);
        for (std::size_t i = 0; i < count; ++i)
            indices[i] = begin + i;
        auto view = holdout::assemble(corpus, std::span<const std::size_t>(indices));
        EX_ASSERT_ALWAYS(view, "evaluate: 装配失败");
        auto input = upload_ids(engine, *view);
        EX_ASSERT_ALWAYS(input, "evaluate: 上传失败");
        auto logits = model.forward(*input);
        EX_ASSERT_ALWAYS(logits, "evaluate: 前向失败");
        auto host = nn::download_vector(engine, *logits);
        EX_ASSERT_ALWAYS(host, "evaluate: 回读失败");
        const std::size_t cols = logits->cols();
        for (std::size_t c = 0; c < cols; ++c)
        {
            if (!(view->mask[c] > 0.5f)) continue;
            std::size_t best = 0;
            for (std::size_t r = 1; r < cfg.classes; ++r)
                if ((*host)[r * cols + c] > (*host)[best * cols + c]) best = r;
            out.total += 1;
            if (best == view->labels[c]) out.correct += 1;
        }
        const auto ref =
            reference_ce(*host, cfg.classes, cols, view->labels, view->mask, view->units);
        loss_sum += ref.loss * static_cast<double>(view->units);
        loss_units += view->units;
    }
    out.mean_loss = loss_units ? loss_sum / static_cast<double>(loss_units) : 0.0;
    return out;
}

[[nodiscard]] std::unique_ptr<nn::TrainingSession> make_session(nn::ComputeEngine& engine,
                                                                const TaggerConfig& cfg,
                                                                std::size_t accumulation,
                                                                nn::Scalar lr = 0.02f)
{
    auto model = holdout::build_tagger_model(engine, cfg);
    EX_ASSERT_ALWAYS(model, "holdout: 建模型失败");
    nn::TrainingConfig tcfg;
    tcfg.optimizer = "adam";
    tcfg.lr = lr;
    tcfg.weight_decay = 0;
    tcfg.grad_accum_steps = accumulation;
    auto session = nn::TrainingSession::create(std::move(*model), tcfg);
    EX_ASSERT_ALWAYS(session, "holdout: 建会话失败");
    return std::make_unique<nn::TrainingSession>(std::move(*session));
}

// 手动推进若干次更新（与 do_update 同一入口；用于精确控制起点与 lr）
void run_updates(nn::ComputeEngine& engine, nn::TrainingSession& session, nn::BatchSource& source,
                 Domain& dom, std::size_t from_step, std::size_t count, nn::Scalar lr)
{
    for (std::size_t k = 0; k < count; ++k)
    {
        auto out = EX_UNWRAP(dom.do_update(engine, source, session, from_step + k, lr));
        EX_ASSERT_ALWAYS(out.parameters_updated, "holdout: 手动推进的更新未提交");
    }
}

[[nodiscard]] double mean_of(const std::vector<double>& v, std::size_t begin, std::size_t end)
{
    double sum = 0;
    for (std::size_t i = begin; i < end; ++i)
        sum += v[i];
    return end > begin ? sum / static_cast<double>(end - begin) : 0.0;
}

// ── [2] 真实训练（产品事务）─────────────────────────────────────────────
void test_product_training(nn::ComputeEngine& engine)
{
    std::cout << "\n── [2] 真实训练：RunDriver + CrossEntropyBatch（批 4 / 累积 2）──\n";
    const TaggerConfig cfg;
    const std::size_t total = 12, batch = 4;
    const auto corpus = holdout::make_corpus(cfg, total, 11);
    auto session = make_session(engine, cfg, /*accumulation=*/2);
    const auto before = snapshot_params(engine, session->model());
    Domain dom = make_domain(corpus, cfg, batch / 2);
    auto source = make_source(corpus, batch, /*drop_last=*/true);

    nn::RunDriverConfig dcfg;
    dcfg.epochs = 20;
    dcfg.lr = 0.02f;
    dcfg.lr_schedule = "fixed";
    auto driver =
        nn::RunDriver::create(*session, source, std::make_unique<nn::TextTrainState>(), dcfg);
    CHECK_EX(driver.has_value(), "RunDriver::create");
    if (!driver) return;
    driver->set_hooks(dom.make_hooks(engine, source));
    auto report = driver->fit();
    CHECK_EX(report.has_value(), "fit 完成");
    if (!report) return;

    CHECK_EX(report->steps_executed == 60, "20 epoch × 3 步 = 60");
    CHECK_EX(dom.updates == 60, "每次更新恰好提交一次（60 次参数写）");
    CHECK_EX(session->step_count() == 60, "会话步数 = 优化器 t = 60");
    CHECK_EX(session->state().microsteps_in_update == 0 && !session->state().accumulation_dirty,
             "结束时微批计数归零且无脏标记（梯度已清）");

    const double head = mean_of(dom.step_loss, 0, 3);
    const double tail = mean_of(dom.step_loss, dom.step_loss.size() - 3, dom.step_loss.size());
    std::printf("     loss 首 3 步均值 %.4f → 末 3 步均值 %.4f\n", head, tail);
    CHECK_EX(tail < 0.5 * head, "loss 相对下降超过 50%");

    const auto train_acc = evaluate(engine, session->model(), cfg, corpus, batch);
    const auto held_corpus = holdout::make_corpus(cfg, 40, 777);
    const auto held_acc = evaluate(engine, session->model(), cfg, held_corpus, 5);
    std::printf("     准确率：训练集 %.3f（%zu 位置）  留出集 %.3f（%zu 位置）\n",
                train_acc.ratio(), static_cast<std::size_t>(train_acc.total), held_acc.ratio(),
                static_cast<std::size_t>(held_acc.total));
    CHECK_EX(train_acc.ratio() >= 0.95, "训练集准确率 ≥ 0.95");
    CHECK_EX(held_acc.ratio() >= 0.90, "留出集准确率 ≥ 0.90（随机基线 0.250）");

    const auto after = snapshot_params(engine, session->model());
    CHECK_EX(before.size() == after.size() && l1_move(before, after) > 0.0, "参数确实移动");
    auto params = session->model().parameters();
    std::size_t moved = 0;
    for (std::size_t i = 0; i < params.size(); ++i)
    {
        auto m = nn::download_vector(engine, params[i].get());
        EX_ASSERT_ALWAYS(m, "回读参数");
        double norm = 0;
        for (nn::Scalar v : *m)
            norm += std::fabs(static_cast<double>(v));
        if (norm > 0) ++moved;
    }
    std::printf("     参数张量 %zu 个（编码层 + 词嵌入 + 线性头）\n", params.size());
    CHECK_EX(params.size() >= 10 && moved == params.size(), "每个参数张量都参与并持有非零权重");
}

// ── [3] 恢复：驱动断点 → 新引擎/新会话续跑 ──────────────────────────────
void test_recovery(nn::ComputeEngine& engine, const std::string& path)
{
    std::cout << "\n── [3] 恢复：断点节奏 → resume → 续跑与直跑逐位一致 ──\n";
    const TaggerConfig cfg{5, 4, 12, 2, 20, 3};
    const std::size_t total = 12, batch = 4;   // 3 步/epoch
    const auto corpus = holdout::make_corpus(cfg, total, 21);

    auto session_a = make_session(engine, cfg, 2);
    Domain dom_a = make_domain(corpus, cfg, 2);
    auto source_a = make_source(corpus, batch, true);
    std::vector<nn::Scalar> at_checkpoint;
    std::size_t saved = 0;
    nn::RunHooks hooks = dom_a.make_hooks(engine, source_a);
    hooks.on_checkpoint = [&](nn::TrainingSession& session,
                              const nn::TrainState& state) -> exstl::Result<void>
    {
        if (saved > 0) return {};
        auto owned = state.clone();
        const auto wrote = session.save_checkpoint(path, holdout::make_tagger_spec(cfg), *owned);
        if (!wrote) std::printf("     [ckpt] %s\n", wrote.error().message.c_str());
        at_checkpoint = snapshot_params(engine, session.model());
        if (wrote) ++saved;
        return wrote;
    };
    nn::RunDriverConfig dcfg;
    dcfg.epochs = 2;
    dcfg.lr = 0.02f;
    dcfg.lr_schedule = "fixed";
    auto driver_a =
        nn::RunDriver::create(*session_a, source_a, std::make_unique<nn::TextTrainState>(), dcfg);
    CHECK_EX(driver_a.has_value(), "直跑：RunDriver::create");
    if (!driver_a) return;
    driver_a->set_hooks(std::move(hooks));
    auto report_a = driver_a->fit();
    CHECK_EX(report_a && report_a->steps_executed == 6 && saved == 1,
             "直跑 6 步并在 epoch 边界写出 1 个断点");
    if (!at_checkpoint.empty())
        std::printf("     断点（epoch 1 边界）参数快照 %zu 个标量\n", at_checkpoint.size());
    const auto direct = snapshot_params(engine, session_a->model());

    auto session_b = make_session(engine, cfg, 2);
    nn::TextTrainState cur;
    session_b->fill_recipe(cur.recipe);
    auto loaded = session_b->resume(path, &cur, nn::ResumePolicy::Strict);
    CHECK_EX(loaded.has_value(), "resume（配方交叉校验通过）");
    if (!loaded) return;
    auto restored = std::move(*loaded);
    const auto resumed = snapshot_params(engine, session_b->model());
    CHECK_EX(!at_checkpoint.empty() && resumed == at_checkpoint, "续训起点与断点时刻逐位一致");
    CHECK_EX(session_b->step_count() == restored->optimizer_step, "会话镜像 = 优化器权威 t");

    Domain dom_b = make_domain(corpus, cfg, 2);
    auto source_b = make_source(corpus, batch, true);
    auto driver_b = nn::RunDriver::create(*session_b, source_b, restored->clone(), dcfg);
    CHECK_EX(driver_b.has_value(), "续训：RunDriver::create（起点来自断点计数器）");
    if (!driver_b) return;
    driver_b->set_hooks(dom_b.make_hooks(engine, source_b));
    auto report_b = driver_b->fit();
    CHECK_EX(report_b && report_b->steps_executed == 3, "续训从 epoch 1 起跑 3 步");
    const auto continued = snapshot_params(engine, session_b->model());
    CHECK_EX(continued == direct, "续跑 3 步与不间断直跑**逐位一致**");

    // 红灯：同一判据必须能识别"状态没接上"（换 lr 的续跑必须不同）
    auto session_c = make_session(engine, cfg, 2);
    nn::TextTrainState cur_c;
    session_c->fill_recipe(cur_c.recipe);
    auto loaded_c = session_c->resume(path, &cur_c, nn::ResumePolicy::Strict);
    CHECK_EX(loaded_c.has_value(), "红灯对照：resume");
    if (!loaded_c) return;
    Domain dom_c = make_domain(corpus, cfg, 2);
    auto source_c = make_source(corpus, batch, true);
    run_updates(engine, *session_c, source_c, dom_c, 0, 3, 0.04f);
    const auto other_run = snapshot_params(engine, session_c->model());
    std::printf("     lr=0.04 的续跑与 lr=0.02 直跑的 L1 距离 = %.3e\n",
                l1_move(other_run, direct));
    CHECK_EX(other_run != direct, "换 lr 的续跑必须与直跑不同（逐位判据有判别力）");
}

// ── [5] 规格往返：spec 头按类型名读回 + 架构校验 ────────────────────────
void test_spec_roundtrip(nn::ComputeEngine& engine, const std::string& path)
{
    std::cout << "\n── [5] 规格往返：.nnckpt 的 spec 头 ──\n";
    const TaggerConfig cfg{5, 4, 12, 2, 20, 3};
    auto peek = nn::peek_model_spec(path);
    CHECK_EX(peek.has_value(), "peek_model_spec");
    if (!peek) return;
    CHECK_EX(std::string(peek->type_name()) == "HoldoutTagger", "类型名读回 = HoldoutTagger");
    const auto* spec = peek->as<holdout::TaggerSpec>();
    CHECK_EX(spec != nullptr && spec->vocab == cfg.vocab && spec->seq_len == cfg.seq_len &&
                 spec->d_model == cfg.d_model && spec->num_heads == cfg.num_heads &&
                 spec->d_ff == cfg.d_ff && spec->classes == cfg.classes,
             "规格字段逐项读回");
    CHECK_EX(nn::spec_matches(*peek, holdout::make_tagger_spec(cfg)), "spec_matches 同一份声明");

    TaggerConfig other = cfg;
    other.d_model = cfg.d_model * 2;
    other.d_ff = cfg.d_ff * 2;
    auto session = make_session(engine, other, /*accumulation=*/2);
    nn::TextTrainState cur;
    session->fill_recipe(cur.recipe);
    auto bad = session->resume(path, &cur, nn::ResumePolicy::Strict);
    CHECK_EX(!bad.has_value(), "架构不符的 resume 必须失败（spec 头参与校验）");
    // 配方与断点一致 ⇒ 拒绝必须来自 spec 头的架构校验，而不是配方门
    if (!bad)
    {
        std::printf("     %s\n", bad.error().message.c_str());
        CHECK_EX(bad.error().message.find("architecture") != std::string::npos,
                 "拒绝原因 = 架构不符（spec 头回读参与 load_model 校验）");
    }
}

// ── [4] 形状变化：另一份声明参数 + 批宽 1..3 + 非法列数 ─────────────────
void test_shape_change(nn::ComputeEngine& engine)
{
    std::cout << "\n── [4] 形状变化：vocab/seq_len/d/heads/ff/classes 全变 ──\n";
    const TaggerConfig cfg{5, 4, 12, 3, 20, 3};
    const std::size_t total = 9, batch = 4;
    const auto corpus = holdout::make_corpus(cfg, total, 33);
    auto session = make_session(engine, cfg, 2);
    Domain dom = make_domain(corpus, cfg, 2);   // 尾组（1 样本）只 1 个微批
    auto source = make_source(corpus, batch, /*drop_last=*/false);
    nn::RunDriverConfig dcfg;
    dcfg.epochs = 3;
    dcfg.lr = 0.02f;
    dcfg.lr_schedule = "fixed";
    auto driver =
        nn::RunDriver::create(*session, source, std::make_unique<nn::TextTrainState>(), dcfg);
    CHECK_EX(driver.has_value(), "RunDriver::create");
    if (!driver) return;
    driver->set_hooks(dom.make_hooks(engine, source));
    auto report = driver->fit();
    if (!report) std::printf("     [fit] %s\n", report.error().message.c_str());
    std::printf("     steps = %zu  updates = %zu  steps_per_epoch = %zu\n",
                report ? report->steps_executed : 0, dom.updates,
                source.steps_per_epoch().value_or(0));
    CHECK_EX(report && report->steps_executed == 9 && dom.updates == 9,
             "9 样本 / 批 4（保留尾批）= 每轮 3 步 × 3 轮");
    CHECK_EX(source.steps_per_epoch() == 3, "steps_per_epoch = ceil(9 / 4)");

    for (std::size_t width : {std::size_t{1}, std::size_t{2}, std::size_t{3}})
    {
        std::vector<std::size_t> indices(width);
        for (std::size_t i = 0; i < width; ++i)
            indices[i] = i;
        auto view = holdout::assemble(corpus, std::span<const std::size_t>(indices));
        EX_ASSERT_ALWAYS(view, "形状变化：装配失败");
        auto input = upload_ids(engine, *view);
        EX_ASSERT_ALWAYS(input, "形状变化：上传失败");
        auto logits = session->model().forward(*input);
        CHECK_EX(logits.has_value() && logits->rows() == cfg.classes &&
                     logits->cols() == width * cfg.seq_len,
                 "同一模型接受不同批宽（logits = classes × batch*seq_len）");
        if (!logits) continue;
    }
    const auto acc = evaluate(engine, session->model(), cfg, corpus, 3);
    std::printf("     9 步后训练集准确率 %.3f\n", acc.ratio());
    CHECK_EX(acc.ratio() > 0.34, "9 步内已高于随机基线 0.333");

    const auto before = snapshot_params(engine, session->model());
    std::vector<nn::Scalar> broken(cfg.seq_len * 2 - 1, 0.0f);
    auto bad_input = nn::upload_span(engine, broken.size(), 1, nn::Precision::F32,
                                     std::span<const nn::Scalar>(broken));
    EX_ASSERT_ALWAYS(bad_input, "形状变化：上传非法输入");
    auto bad_logits = session->model().forward(*bad_input);
    CHECK_EX(!bad_logits.has_value(), "列数不整除 seq_len → 明确报错");
    if (!bad_logits) std::printf("     %s\n", bad_logits.error().message.c_str());
    CHECK_EX(snapshot_params(engine, session->model()) == before, "失败前向不改动参数");
}

} // namespace

int main(int argc, char** argv)
{
    std::shared_ptr<nn::ComputeEngine> engine;
    std::string suffix = "cpu";
    if (argc == 2 && std::string_view(argv[1]) == "--gpu")
    {
#ifdef NN_GPU_ENGINE
        engine = nn::create_gpu_engine("");
        if (!engine)
        {
            std::printf("[SKIP] 无可用 Vulkan 设备\n");
            return 77;
        }
        suffix = "gpu";
#else
        return 77;
#endif
    }
    else
    {
        engine = nn::create_cpu_engine();
    }
    EX_ASSERT_ALWAYS(engine != nullptr, "holdout: 引擎创建失败");
    const bool is_gpu = engine->device() == nn::Device::GPU;
    EX_ASSERT_ALWAYS(is_gpu == (suffix == "gpu"), "holdout: 实际后端与命令行参数不一致");
    std::printf("holdout backend: %s\n", engine->describe().text().c_str());

    holdout::register_tagger_spec();
    test_data_declaration();
    test_gradient_reference(*engine);
    test_product_training(*engine);
    const auto path = std::filesystem::current_path() / ("holdout-tagger-" + suffix + ".nnckpt");
    test_recovery(*engine, path.string());
    test_spec_roundtrip(*engine, path.string());
    test_shape_change(*engine);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    if (g_fail == 0)
    {
        std::printf("\nholdout_tagger_test: ALL PASS\n");
        return 0;
    }
    std::printf("\nholdout_tagger_test: %d FAILURE(S)\n", g_fail);
    return 1;
}
