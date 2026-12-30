// ── session_checkpoint_test — TrainingSession 断点编排（issue #37）────────
//
// 覆盖：
//   [1] save_checkpoint → resume 往返：权重逐位一致、优化器 t 恢复、
//       会话计数器（global_step/lr）恢复、加载态返回
//   [2] 编排自动同步：blob 计数由 save_model 回填（peek 验证）、
//       fill_recipe 派生配方字段（optimizer/lr/wd/beta/max_norm/accum/精度）
//   [3] 交叉校验：配方不一致 Strict fail-fast、Relaxed 放行
//   [4] 续训连通：resume 后继续 train_step，参数确实移动（优化器状态接上）
//   [5] 域字段不被覆盖：save_checkpoint 不清掉域预填的 dataset 身份
//   [6] 续训 → 再存档 → 再续训：优化器 t 连续累计不退化（issue #42）
//   [7] 失败路径无半提交：Strict 校验失败后模型参数逐位不变（issue #43）
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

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

int g_fail = 0;

namespace
{

constexpr std::size_t VOCAB = 32, D_MODEL = 16, SEQ_LEN = 8, HEADS = 2, D_FF = 32, LAYERS = 1;

std::filesystem::path scratch_dir()
{
    const auto dir = std::filesystem::temp_directory_path() / "nn_session_ckpt_test";
    std::filesystem::create_directories(dir);
    return dir;
}

nn::ModelSpec tiny_spec()
{ return nn::make_gpt_spec(VOCAB, D_MODEL, SEQ_LEN, HEADS, D_FF, LAYERS); }

std::vector<nn::Scalar> snapshot(nn::ComputeEngine& e, nn::Model& m)
{
    std::vector<nn::Scalar> out;
    for (auto& t : m.parameters())
    {
        auto m2 = e.to_matrix(t.get(), nn::Precision::F32);
        EX_ASSERT_ALWAYS(m2, "snapshot: to_matrix");
        for (auto v : m2->span())
            out.push_back(v);
    }
    return out;
}

// 走一遍 train_step（固定输入/标签，确定性）
exstl::Result<nn::TrainingStepReport> one_step(nn::TrainingSession& s, const nn::Tensor& x,
                                            nn::Scalar lr)
{
    nn::TrainingStepOptions opts;
    opts.lr = lr;
    opts.normalization_units = 1;
    opts.force_update = true;
    return s.train_step(
        0, opts,
        [&](nn::Model& model, nn::ComputeEngine& eng, int) -> exstl::Result<nn::TrainingStepOutput>
        {
            EX_TRY(logits, model.forward(x));
            // step_fn 契约：返回**对模型输出**的梯度；model.backward 由 session 执行
            //（本测试焦点是断点编排，直接给常数输出梯度，不经 loss 层）
            auto go = eng.create_tensor(logits->rows(), logits->cols(), nn::Precision::F32,
                                        nn::InitSpec::constant(0.01f));
            if (!go.valid()) EX_FAIL("one_step: go 分配失败");
            return nn::TrainingStepOutput{std::move(go), 1, {}};
        });
}

nn::TextTrainState sample_domain_state()
{
    nn::TextTrainState st;
    st.stride = 8;
    st.dataset.path = "/data/train.nndataset";
    st.dataset.sha256 = "deadbeefcafe0123456789abcdef";
    st.dataset.num_tokens = 1000;
    st.dataset.num_docs = 10;
    st.dataset.num_samples = 100;
    st.dataset.steps_per_epoch = 25;
    st.dataset.loss_scope = "all";
    return st;
}

// Keep the original session alive. A stale binding would write the first
// session again when the same sealed program runs against the restored one.
void test_program_resume(nn::ComputeEngine& engine, const std::string& filename,
                         bool adamw = false)
{
    auto build = [](nn::ComputeEngine& e)
    {
        return nn::build_gpt_model_from_spec(e, tiny_spec(), nn::PrecisionProfile{});
    };
    nn::TrainingConfig cfg;
    cfg.optimizer = adamw ? "adamw" : "adam";
    cfg.weight_decay = adamw ? 0.125f : 0.f;
    cfg.clip_grad_norm = adamw ? 0.01f : 0.f;
    cfg.grad_accum_steps = 1;
    nn::UpdateMath math;
    math.beta1 = cfg.beta1;
    math.beta2 = cfg.beta2;
    math.weight_decay = cfg.weight_decay;
    nn::UpdateProgram::OptimizerSpec spec{cfg.optimizer, math, adamw};
    const auto program = EX_UNWRAP(
        nn::UpdateProgram::capture(build, SEQ_LEN, 1, 0, nn::UpdateProgram::Targets::Sparse, spec,
                                   nn::ModelProgram::Scratch::FrameLocal));

    auto step = [&](nn::TrainingSession& session, std::size_t index)
    {
        auto input = make_tensor(engine, SEQ_LEN, 1, static_cast<float>(index), 1.0f);
        std::array<std::size_t, SEQ_LEN> labels{};
        std::array<nn::Scalar, SEQ_LEN> mask{};
        for (std::size_t i = 0; i < SEQ_LEN; ++i)
        {
            labels[i] = (index + i + 1) % VOCAB;
            mask[i] = i == index ? 0.f : 1.f;
        }
        nn::TrainingStepOptions options;
        options.lr = 0.001f / static_cast<float>(index + 1);
        options.clip_grad_norm = index % 2 ? cfg.clip_grad_norm : 0.f;
        options.normalization_units = SEQ_LEN - 1;
        options.force_update = true;
        const nn::UpdateProgram::Batch batch{input, {}, labels, mask, {}};
        auto result = EX_UNWRAP(session.train_program_step(program, batch, options));
        CHECK(result.parameters_updated && session.step_count() == index + 1 &&
              session.optimizer().state_step() == index + 1, "update after rebind advances Adam once");
    };

    const auto path = (scratch_dir() / filename).string();
    auto running = EX_UNWRAP(nn::TrainingSession::create(EX_UNWRAP(build(engine)), cfg));
    // The update plan must reject another optimizer family or decay before
    // the first parameter write, LR assignment or Adam counter change.
    auto wrong = cfg;
    if (adamw) wrong.weight_decay *= 2;
    else wrong.optimizer = "adamw";
    auto incompatible = EX_UNWRAP(nn::TrainingSession::create(EX_UNWRAP(build(engine)), wrong));
    auto input = make_tensor(engine, SEQ_LEN, 1, 0.f, 1.f);
    std::array<std::size_t, SEQ_LEN> labels{};
    const nn::UpdateProgram::Batch invalid{input, {}, labels, {}, {}};
    nn::TrainingStepOptions rejected;
    rejected.lr = 1.f;
    rejected.normalization_units = SEQ_LEN;
    CHECK(!incompatible.train_program_step(program, invalid, rejected) &&
          incompatible.current_lr() == cfg.lr && incompatible.step_count() == 0 &&
          !incompatible.state().accumulation_dirty, "incompatible recipe rejected before mutation");
    // Warm the frame ring before saving. Both sessions replay the final
    // batch with new bindings while the plan and its cached slots stay live.
    constexpr auto prefix = SEQ_LEN - 1;
    for (std::size_t i = 0; i < prefix; ++i) step(running, i);
    auto state = sample_domain_state();
    EX_UNWRAP(running.save_checkpoint(path, tiny_spec(), state));
    step(running, prefix);
    const auto expected = snapshot(engine, running.model());

    auto restored = EX_UNWRAP(nn::TrainingSession::create(EX_UNWRAP(build(engine)), cfg));
    auto saved = EX_UNWRAP(restored.resume(path, &state, nn::ResumePolicy::Strict));
    CHECK(saved->optimizer_step == prefix && restored.step_count() == prefix &&
          restored.optimizer().state_step() == prefix,
          "program resume restores Adam step");
    step(restored, prefix);
    CHECK(snapshot(engine, restored.model()) == expected, "resumed replay matches continuous weights");
    CHECK(snapshot(engine, running.model()) == expected, "old bindings remain independent");

    std::vector<nn::Tensor> original, loaded;
    EX_UNWRAP(running.optimizer().save_state(original));
    EX_UNWRAP(restored.optimizer().save_state(loaded));
    CHECK(!original.empty() && original.size() == loaded.size(), "Adam moment count after rebind");
    for (std::size_t i = 0; i < std::min(original.size(), loaded.size()); ++i)
    {
        CHECK(!original[i].same_storage(loaded[i]), "Adam bindings have distinct allocations");
        CHECK(EX_UNWRAP(nn::download_vector(engine, original[i])) ==
              EX_UNWRAP(nn::download_vector(engine, loaded[i])), "Adam moments match after replay");
    }
}

// ── [1][2][4][5] 保存 → 恢复 → 续训 ──────────────────────────────────────
void test_roundtrip()
{
    auto engine_r = nn::create_cpu_engine();
    auto& engine = *engine_r;
    const auto path = (scratch_dir() / "roundtrip.nnckpt").string();

    // ── 训 4 步（lr 固定），第 2 步后存断点，再训 2 步 ──
    auto model_r = nn::build_gpt_model_from_spec(engine, tiny_spec(), nn::PrecisionProfile{});
    CHECK(model_r.has_value(), "建模型 A");
    if (!model_r) return;
    nn::TrainingConfig cfg;
    cfg.optimizer = "adam";
    cfg.lr = 0.001f;
    cfg.weight_decay = 0.01f;
    cfg.clip_grad_norm = 1.0f;
    cfg.grad_accum_steps = 1;
    auto ses_r = nn::TrainingSession::create(std::move(*model_r), cfg);
    CHECK(ses_r.has_value(), "create session A");
    if (!ses_r) return;
    auto session = std::move(*ses_r);

    // GPT 输入 = token ids (seq, batch)：小整数 id（f32 存储）
    auto x = make_tensor(engine, SEQ_LEN, 1, 0.0f, 1.0f);
    auto s1 = one_step(session, x, 0.001f);
    CHECK(s1.has_value(), "step 1");
    if (!s1) std::printf("     step1: %s\n", s1.error().message.c_str());
    CHECK(one_step(session, x, 0.001f).has_value(), "step 2");
    CHECK(session.step_count() == 2, "step_count = 2");

    auto mid = snapshot(engine, session.model());

    // ── [1][2][5] 保存（域字段预填）──
    auto domain = sample_domain_state();
    CHECK(session.save_checkpoint(path, tiny_spec(), domain).has_value(), "[1] save_checkpoint");
    auto loaded_state = snapshot(engine, session.model());   // 保存不应改动参数
    CHECK(loaded_state == mid, "[1] save_checkpoint 不改动参数");

    // [2] blob 计数：peek 回读 = Adam 2×参数条数；fill_recipe 字段已派生
    auto peek_r = nn::peek_train_state(path);
    CHECK(peek_r.has_value(), "[2] peek_train_state");
    if (peek_r)
    {
        const nn::TrainState& ps = **peek_r;
        auto params = session.model().parameters();
        CHECK(ps.optimizer_blob_count == 2 * params.size(),
              "[2] blob 计数由 save_model 回填（2×参数条数）");
        CHECK(ps.recipe.optimizer == "adam", "[2] fill_recipe: optimizer");
        CHECK(std::fabs(ps.recipe.lr - 0.001) < 1e-9, "[2] fill_recipe: lr");
        CHECK(std::fabs(ps.recipe.weight_decay - 0.01) < 1e-9, "[2] fill_recipe: wd");
        CHECK(std::fabs(ps.recipe.max_norm - 1.0) < 1e-9, "[2] fill_recipe: max_norm");
        CHECK(ps.recipe.accum_steps == 1, "[2] fill_recipe: accum_steps");
        // [5] 域字段保留
        auto* ts = dynamic_cast<const nn::TextTrainState*>(&ps);
        CHECK(ts != nullptr, "[5] 状态为文本域子类");
        if (ts)
        {
            CHECK(ts->dataset.sha256 == "deadbeefcafe0123456789abcdef",
                  "[5] save_checkpoint 不覆盖域数据集身份");
            CHECK(ts->stride == 8, "[5] 域 stride 保留");
        }
        CHECK(ps.counters.global_step == 2, "[2] global_step 同步 = 2");
        CHECK(ps.optimizer_step == 1 || ps.optimizer_step > 0,
              "[2] 优化器 t 已同步（Adam 每 update 一步）");
    }

    // ── 继续训 2 步（会话内）──
    CHECK(one_step(session, x, 0.001f).has_value(), "step 3");
    CHECK(one_step(session, x, 0.001f).has_value(), "step 4");
    CHECK(session.step_count() == 4, "step_count = 4");

    // ── [1] 新会话 resume：权重应与断点时刻（mid）逐位一致 ──
    auto model2_r = nn::build_gpt_model_from_spec(engine, tiny_spec(), nn::PrecisionProfile{});
    CHECK(model2_r.has_value(), "建模型 B");
    if (!model2_r) return;
    auto ses2_r = nn::TrainingSession::create(std::move(*model2_r), cfg);
    CHECK(ses2_r.has_value(), "create session B");
    if (!ses2_r) return;
    auto session2 = std::move(*ses2_r);

    // 交叉校验：本次状态与断点一致 → 通过（配方经 fill_recipe 派生 = 真实用法）
    auto cur = sample_domain_state();
    session2.fill_recipe(cur.recipe);
    auto st_r = session2.resume(path, &cur, nn::ResumePolicy::Strict);
    CHECK(st_r.has_value(), "[1] resume（交叉校验通过）");
    if (!st_r)
    {
        std::printf("     %s\n", st_r.error().message.c_str());
        return;
    }
    auto resumed = snapshot(engine, session2.model());
    CHECK(resumed == mid, "[1] resume 后权重与断点时刻逐位一致");
    CHECK(session2.step_count() == 2, "[1] 会话计数器恢复 = 2");
    CHECK(session2.step_count() == session2.optimizer().state_step(),
          "[1] 会话镜像 = 优化器权威 t（issue #42）");

    // [3] 交叉校验：数据集身份变了 → Strict fail-fast；Relaxed 放行
    auto bad = sample_domain_state();
    session2.fill_recipe(bad.recipe);
    bad.dataset.sha256 = "0000000000000000000000000000";
    auto strict_r = session2.resume(path, &bad, nn::ResumePolicy::Strict);
    CHECK(!strict_r.has_value(), "[3] Strict：数据集身份不一致 fail-fast");
    // issue #43：校验在载权重之前 ⇒ 失败路径不得改写模型参数
    auto after_strict = snapshot(engine, session2.model());
    CHECK(after_strict == mid, "[3] Strict 失败后模型参数与调用前逐位一致（无半提交）");
    CHECK(session2.step_count() == 2, "[3] Strict 失败后会话计数器不变");
    auto relaxed_r = session2.resume(path, &bad, nn::ResumePolicy::Relaxed);
    CHECK(relaxed_r.has_value(), "[3] Relaxed：放行");
    if (!relaxed_r) std::printf("     %s\n", relaxed_r.error().message.c_str());

    // ── [4] resume 后继续训练：参数确实移动（优化器状态已接上）──
    auto before = snapshot(engine, session2.model());
    auto rep = one_step(session2, x, 0.001f);
    CHECK(rep.has_value(), "[4] resume 后 train_step");
    if (rep)
    {
        CHECK(rep->parameters_updated, "[4] update 发生");
        auto after = snapshot(engine, session2.model());
        CHECK(before != after, "[4] resume 后参数确实移动");
        CHECK(session2.step_count() == 3, "[4] 计数器继续累计 = 3");
    }

    // ── [6] 续训 → 再存档 → 再续训：优化器 t 不退化（issue #42）──
    const auto path2 = (scratch_dir() / "roundtrip2.nnckpt").string();
    auto domain2 = sample_domain_state();
    CHECK(session2.save_checkpoint(path2, tiny_spec(), domain2).has_value(), "[6] 再存档");
    auto peek2 = nn::peek_train_state(path2);
    CHECK(peek2.has_value(), "[6] peek 二次断点");
    if (peek2)
    {
        const nn::TrainState& ps = **peek2;
        CHECK(ps.optimizer_step == session2.optimizer().state_step(),
              "[6] 二次断点里的 optimizer_step = 优化器真实 t");
        CHECK(ps.optimizer_step == 3, "[6] t 连续累计（2 → 3），不退化成本段步数");
    }

    auto model3_r = nn::build_gpt_model_from_spec(engine, tiny_spec(), nn::PrecisionProfile{});
    CHECK(model3_r.has_value(), "建模型 C");
    if (!model3_r) return;
    auto ses3_r = nn::TrainingSession::create(std::move(*model3_r), cfg);
    CHECK(ses3_r.has_value(), "create session C");
    if (!ses3_r) return;
    auto session3 = std::move(*ses3_r);
    auto cur2 = sample_domain_state();
    session3.fill_recipe(cur2.recipe);
    auto st3_r = session3.resume(path2, &cur2, nn::ResumePolicy::Strict);
    CHECK(st3_r.has_value(), "[6] 二次续训成功");
    if (st3_r)
    {
        CHECK(session3.step_count() == 3, "[6] 二次续训后会话镜像 = 3");
        CHECK(session3.optimizer().state_step() == 3, "[6] 二次续训后 Adam 的 t = 3");
    }
}

// ── [3] 配方不一致（非域字段）也应 fail-fast ──────────────────────────────
void test_recipe_mismatch()
{
    auto engine_r = nn::create_cpu_engine();
    auto& engine = *engine_r;
    const auto path = (scratch_dir() / "recipe.nnckpt").string();

    auto model_r = nn::build_gpt_model_from_spec(engine, tiny_spec(), nn::PrecisionProfile{});
    CHECK(model_r.has_value(), "建模型");
    if (!model_r) return;
    nn::TrainingConfig cfg;
    cfg.optimizer = "adam";
    auto ses_r = nn::TrainingSession::create(std::move(*model_r), cfg);
    CHECK(ses_r.has_value(), "create");
    if (!ses_r) return;
    auto session = std::move(*ses_r);
    // GPT 输入 = token ids (seq, batch)：小整数 id（f32 存储）
    auto x = make_tensor(engine, SEQ_LEN, 1, 0.0f, 1.0f);
    CHECK(one_step(session, x, 0.001f).has_value(), "step");
    auto domain = sample_domain_state();
    CHECK(session.save_checkpoint(path, tiny_spec(), domain).has_value(), "save");

    // 新会话用不同优化器名 → Strict 下配方不一致 fail-fast
    auto model2_r = nn::build_gpt_model_from_spec(engine, tiny_spec(), nn::PrecisionProfile{});
    if (!model2_r)
    {
        CHECK(false, "建模型 B");
        return;
    }
    nn::TrainingConfig cfg2;
    cfg2.optimizer = "sgd";   // 与断点的 adam 不一致
    auto ses2_r = nn::TrainingSession::create(std::move(*model2_r), cfg2);
    if (!ses2_r)
    {
        CHECK(false, "create B");
        return;
    }
    auto session2 = std::move(*ses2_r);
    auto cur = sample_domain_state();
    session2.fill_recipe(cur.recipe);   // cfg2.optimizer = "sgd" ≠ 断点 "adam"
    auto before = snapshot(engine, session2.model());
    auto r = session2.resume(path, &cur, nn::ResumePolicy::Strict);
    CHECK(!r.has_value(), "[3] Strict：optimizer 配方不一致 fail-fast");
    // issue #43：校验先于载权重 ⇒ 失败后模型仍是这次的初始化参数
    auto after = snapshot(engine, session2.model());
    CHECK(after == before, "[3] Strict 配方不一致失败后模型参数未被改写");
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--update-gpu")
    {
#ifdef NN_GPU_ENGINE
        auto engine = nn::create_gpu_engine("");
        if (!engine) return 77;
        test_program_resume(*engine, "update-gpu.nnckpt");
        test_program_resume(*engine, "adamw-gpu.nnckpt", true);
        return g_fail ? 1 : 0;
#else
        return 77;
#endif
    }
    auto engine = nn::create_cpu_engine();
    test_program_resume(*engine, "update-cpu.nnckpt");
    test_program_resume(*engine, "adamw-cpu.nnckpt", true);
    test_roundtrip();
    test_recipe_mismatch();
    if (g_fail == 0) std::printf("session_checkpoint_test: ALL PASS\n");
    else std::printf("session_checkpoint_test: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
