// ── plan_parity_test — 计划执行 == 顺序执行（B03）───────────────────────────
//
// 待证命题（42 号 §6 B03）：
//   [1] **无偏置修正家族**（SGD / SGD+Momentum）由计划执行与顺序执行逐位一致
//       （B02 的端到端对拍只覆盖了 Adam/AdamW）。
//   [2] 计划不消费步号：`tracks_state_step() == false`、`state_step()` 恒 0、
//       会话计数照常推进；状态槽的数量与内容与顺序路径逐位一致。
//   [3] 损失是**声明**而不是菜单：MSE 走同一捕获入口，损失符号取自声明
//       （PositiveIsLoss），结果与顺序路径逐位一致——新增损失不改计划编译器。
//   [4] 声明与模型输出不符 / 非法组合必须在录制期被拒绝（不产生计划）。
//
// 判据：全部逐位（不做容差比较）——两条路径执行同一批算子，任何差异都是缺陷。
//
// 退出码：0 = 通过，1 = 失败，77 = 无 Vulkan 设备（GPU 变体 SKIP）。
// ─────────────────────────────────────────────────────────────────────────

#include <exstl/error_macros.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <string_view>
#include <vector>

#define NN_TEST_COUNTER g_fail
#include "test_common.hpp"

import nn.expr;
import nn.engine;
import nn.layer;
import nn.loss;
import nn.opt;
import nn.model;
import nn.train;
import nn.domain;

namespace
{
int g_fail = 0;
bool g_gpu = false;

constexpr std::size_t kFeatures = 6;
constexpr std::size_t kHidden = 8;
constexpr std::size_t kClasses = 5;
constexpr std::size_t kSamples = 4;
constexpr std::size_t kSteps = 3;

[[nodiscard]] std::shared_ptr<nn::ComputeEngine> make_engine()
{
    if (!g_gpu) return nn::create_cpu_engine();
    auto gpu = nn::create_gpu_engine("");
    if (!gpu)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", nn::last_error());
        std::exit(77);
    }
    return gpu;
}

// 两个模型必须从**同一份**初值出发：工厂初值若不确定，这里覆盖成全确定的整型
// LCG（与 `src/step_graph/cases.hpp` 同源的常系数）。
void seed_parameters(nn::Model& model)
{
    std::uint32_t state = 40;
    for (auto p : model.parameters())
    {
        auto& t = p.get();
        std::vector<float> data(t.size());
        for (auto& x : data)
        {
            state = 1664525u * state + 1013904223u;
            x = (static_cast<int>(state >> 22) - 512) / 8192.f;
        }
        EX_UNWRAP(model.engine().write(t, std::span(data)));
    }
}

template <class Build>
[[nodiscard]] nn::TrainingSession make_session(nn::ComputeEngine& engine, Build&& build,
                                               const nn::TrainingConfig& cfg)
{
    auto model = EX_UNWRAP(build(engine));
    seed_parameters(model);
    return EX_UNWRAP(nn::TrainingSession::create(std::move(model), cfg));
}

void require_same_bits(nn::ComputeEngine& engine, const nn::Tensor& a, const nn::Tensor& b,
                       const std::string& what)
{
    const auto left = download(engine, a), right = download(engine, b);
    if (matrices_bit_identical(left, right)) return;
    std::printf("[FAIL] %s：逐位不同\n", what.c_str());
    ++g_fail;
}

void require_same_parameters(nn::ComputeEngine& engine, nn::Model& a, nn::Model& b, const char* tag)
{
    const auto left = a.parameters(), right = b.parameters();
    if (left.size() != right.size())
    {
        std::printf("[FAIL] %s：参数个数不同（%zu vs %zu）\n", tag, left.size(), right.size());
        ++g_fail;
        return;
    }
    for (std::size_t i = 0; i < left.size(); ++i)
        require_same_bits(engine, left[i].get(), right[i].get(),
                          std::string(tag) + " 参数 " + std::to_string(i));
}

void require_same_state(nn::ComputeEngine& engine, nn::TrainingSession& a, nn::TrainingSession& b,
                        const char* tag)
{
    std::vector<nn::Tensor> left, right;
    EX_UNWRAP(a.optimizer().save_state(left));
    EX_UNWRAP(b.optimizer().save_state(right));
    if (left.size() != right.size())
    {
        std::printf("[FAIL] %s：状态槽数量不同（%zu vs %zu）\n", tag, left.size(), right.size());
        ++g_fail;
        return;
    }
    for (std::size_t i = 0; i < left.size(); ++i)
        require_same_bits(engine, left[i], right[i], std::string(tag) + " 槽 " + std::to_string(i));
}

// ── [1][2] 无偏置修正家族的逐位对拍 ───────────────────────────────────────
void test_state_free_optimizer(const char* optimizer, bool expect_state, float beta1)
{
    auto owner = make_engine();
    nn::ComputeEngine& engine = *owner;
    auto build = [](nn::ComputeEngine& e)
    { return nn::build_mnist_mlp_model(e, {kFeatures, kHidden, kClasses}); };

    nn::TrainingConfig cfg;
    cfg.optimizer = optimizer;
    cfg.lr = 0.02f;
    // β 故意不是默认值 0.9：工厂若忽略这个声明，捕获期的配方自检就会拒绝。
    cfg.beta1 = beta1;
    cfg.weight_decay = 0.f;
    cfg.clip_grad_norm = 0.f;
    cfg.grad_accum_steps = 1;

    auto sequential = make_session(engine, build, cfg);
    auto planned = make_session(engine, build, cfg);
    require_same_parameters(engine, sequential.model(), planned.model(), optimizer);

    nn::UpdateMath math;
    math.beta1 = cfg.beta1;
    math.beta2 = cfg.beta2;
    math.weight_decay = cfg.weight_decay;
    const nn::UpdateProgram::OptimizerSpec spec{cfg.optimizer, math, false};
    auto plan = EX_UNWRAP(
        nn::UpdateProgram::capture(build, kFeatures, kSamples, 0,
                                   nn::cross_entropy_math(nn::TargetFormat::DenseTargets), spec));

    // 声明判定：无状态算法不消费步号，计划不得要求会话与优化器计数同步。
    CHECK(!plan.tracks_state_step(), "无状态优化器的计划不追踪 state_step");

    const std::size_t units = kSamples;
    nn::Matrix input(kFeatures, kSamples), onehot(kClasses, kSamples, 0.f);
    for (std::size_t i = 0; i < input.size(); ++i)
        input.span()[i] = static_cast<float>((i * 37 + 11) % 61) / 64.f - 0.5f;
    for (std::size_t c = 0; c < kSamples; ++c)
        onehot.span()[(c % kClasses) * kSamples + c] = 1.f;
    auto x = EX_UNWRAP(engine.from_matrix(input));
    auto target = EX_UNWRAP(engine.from_matrix(onehot));
    nn::CrossEntropyLoss ce;

    for (std::size_t step = 0; step < kSteps; ++step)
    {
        // 每步换 lr：帧内系数必须**绑**，不能烘进计划。
        nn::TrainingStepOptions options;
        options.lr = 0.02f / static_cast<float>(step + 1);
        options.force_update = true;
        options.normalization_units = units;

        auto eager = EX_UNWRAP(sequential.train_step(
            x, options,
            [&](nn::Model& model, nn::ComputeEngine& eng,
                const nn::Tensor& in) -> exstl::Result<nn::TrainingStepOutput>
            {
                EX_TRY(logits, model.forward(in));
                EX_TRY_CHECK(ce.forward_dense_sum(eng, *logits, target));
                EX_TRY(grad, ce.backward());
                return nn::TrainingStepOutput{std::move(*grad), units, ce.objective()};
            }));

        const nn::UpdateProgram::Batch batch{x, {}, {}, {}, target};
        auto replay = EX_UNWRAP(planned.train_program_step(plan, batch, options));

        CHECK(eager.parameters_updated && replay.parameters_updated, "两条路径都在本步提交更新");
        require_same_parameters(engine, sequential.model(), planned.model(), optimizer);
        require_same_state(engine, sequential, planned, optimizer);
        const auto eager_loss = EX_UNWRAP(eager.loss.mean_value(engine));
        const auto replay_loss = EX_UNWRAP(replay.loss.mean_value(engine));
        if (eager_loss != replay_loss)
        {
            std::printf("[FAIL] %s：损失均值不同（%.9g vs %.9g）\n", optimizer,
                        static_cast<double>(eager_loss), static_cast<double>(replay_loss));
            ++g_fail;
        }
    }

    // [2] 步号语义：会话计数按 update 推进，无状态家族的优化器计数恒 0。
    CHECK(sequential.step_count() == kSteps && planned.step_count() == kSteps,
          "会话计数按 update 推进");
    CHECK(planned.optimizer().state_step() == 0 && sequential.optimizer().state_step() == 0,
          "无状态算法的 state_step 恒 0（计划路径不得推进它）");
    std::vector<nn::Tensor> slots;
    EX_UNWRAP(planned.optimizer().save_state(slots));
    const std::size_t per_param = expect_state ? 1 : 0;
    const std::size_t expected = per_param * planned.model().parameters().size();
    if (slots.size() != expected)
    {
        std::printf("[FAIL] %s：状态槽 %zu 个，声明应为 %zu\n", optimizer, slots.size(), expected);
        ++g_fail;
    }
    if (expect_state && !slots.empty())
    {
        const auto velocity = read_back(engine, slots.front());
        const bool moved = std::any_of(velocity.begin(), velocity.end(),
                                       [](nn::Scalar v) { return v != nn::Scalar{0}; });
        CHECK(moved, "动量槽在一步之后非零（计划确实写了状态）");
    }
    std::cout << "[ok] " << optimizer << "：计划执行 == 顺序执行（" << kSteps << " 步，逐位）\n";
}

// ── [3] 第二个损失走同一捕获入口 ──────────────────────────────────────────
void test_second_loss_declaration()
{
    auto owner = make_engine();
    nn::ComputeEngine& engine = *owner;
    auto build = [](nn::ComputeEngine& e) -> exstl::Result<nn::Model>
    {
        nn::Model model(e);
        EX_TRY_CHECK(model.add<nn::Linear>(kFeatures, kClasses));
        return model;
    };

    nn::TrainingConfig cfg;
    cfg.optimizer = "sgd";
    cfg.lr = 0.01f;
    cfg.weight_decay = 0.f;
    cfg.clip_grad_norm = 0.f;
    cfg.grad_accum_steps = 1;

    auto sequential = make_session(engine, build, cfg);
    auto planned = make_session(engine, build, cfg);

    nn::UpdateMath math;
    math.weight_decay = cfg.weight_decay;
    const nn::UpdateProgram::OptimizerSpec spec{cfg.optimizer, math, false};
    auto plan = EX_UNWRAP(
        nn::UpdateProgram::capture(build, kFeatures, kSamples, 0, nn::squared_error_math(), spec));

    CHECK(plan.definition().kind == nn::LossKind::SquaredError, "计划承载 MSE 声明");
    CHECK(plan.definition().sign == nn::NumeratorSign::PositiveIsLoss, "MSE 的分子符号为正");
    CHECK(plan.definition().classes == kClasses && plan.definition().columns == kSamples,
          "声明的形状由模型输出补齐（不是调用方自报）");

    // 任意有限目标（不是概率分布）：只有逐元素平方误差能表达。
    nn::Matrix input(kFeatures, kSamples), target(kClasses, kSamples);
    for (std::size_t i = 0; i < input.size(); ++i)
        input.span()[i] = static_cast<float>((i * 29 + 7) % 47) / 32.f - 0.7f;
    for (std::size_t i = 0; i < target.size(); ++i)
        target.span()[i] = static_cast<float>((i * 23 + 5) % 31) / 24.f - 0.6f;

    auto x = EX_UNWRAP(engine.from_matrix(input));
    auto y = EX_UNWRAP(engine.from_matrix(target));
    nn::MSELoss mse;
    const std::size_t units = kClasses * kSamples;

    for (std::size_t step = 0; step < 2; ++step)
    {
        nn::TrainingStepOptions options;
        options.lr = 0.01f;
        options.force_update = true;
        options.normalization_units = units;

        auto eager = EX_UNWRAP(sequential.train_step(
            x, options,
            [&](nn::Model& model, nn::ComputeEngine& eng,
                const nn::Tensor& in) -> exstl::Result<nn::TrainingStepOutput>
            {
                EX_TRY(logits, model.forward(in));
                EX_TRY(objective, mse.forward_sum(eng, *logits, y));
                EX_TRY(grad, mse.backward());
                return nn::TrainingStepOutput{std::move(*grad), objective->units(), *objective};
            }));
        const nn::UpdateProgram::Batch batch{x, {}, {}, {}, y};
        auto replay = EX_UNWRAP(planned.train_program_step(plan, batch, options));

        const auto eager_loss = EX_UNWRAP(eager.loss.mean_value(engine));
        const auto replay_loss = EX_UNWRAP(replay.loss.mean_value(engine));
        CHECK(eager_loss > 0, "MSE 的平均损失为正（符号取自声明）");
        if (eager_loss != replay_loss)
        {
            std::printf("[FAIL] mse：损失均值不同（%.9g vs %.9g）\n",
                        static_cast<double>(eager_loss), static_cast<double>(replay_loss));
            ++g_fail;
        }
        require_same_parameters(engine, sequential.model(), planned.model(), "mse");
    }
    std::cout << "[ok] MSE：同一捕获入口 + 符号取自声明（逐位一致）\n";
}

// ── [4] 声明与模型不符：录制期拒绝，不产生计划 ─────────────────────────────
void test_declaration_rejected()
{
    auto owner = make_engine();
    auto build = [](nn::ComputeEngine& e)
    { return nn::build_mnist_mlp_model(e, {kFeatures, kHidden, kClasses}); };
    const nn::UpdateProgram::OptimizerSpec spec{};

    // 形状自报错：类别轴与输出行数不符。
    auto wrong_shape =
        nn::cross_entropy_definition(nn::TargetFormat::DenseTargets, kClasses + 1, kSamples);
    CHECK(!nn::UpdateProgram::capture(build, kFeatures, kSamples, 0, wrong_shape, spec),
          "声明形状与输出不符 ⇒ 拒绝录制");

    // 非法组合：CE 的分母规则被改写。
    nn::LossDefinition illegal = nn::cross_entropy_math(nn::TargetFormat::DenseTargets);
    illegal.denominator = nn::DenominatorRule::Elements;
    CHECK(!nn::UpdateProgram::capture(build, kFeatures, kSamples, 0, illegal, spec),
          "非法 kind/format/denominator 组合 ⇒ 拒绝录制");

    // 稀疏词表上限：标签按 f32 打包，超出 2^24 不可精确表示。
    nn::LossDefinition huge = nn::cross_entropy_math(nn::TargetFormat::SparseLabels);
    huge.classes = (std::size_t{1} << 24) + 1;
    CHECK(!nn::UpdateProgram::capture(build, kFeatures, kSamples, kFeatures * kSamples, huge, spec),
          "稀疏声明的词表超上限 ⇒ 拒绝录制");
    std::cout << "[ok] 声明校验：形状 / 合法组合 / 词表上限都在录制期拦住\n";
}

// ── [5] 结构身份：同名同形的两个层不是同一个结构 ──────────────────────────
// 旧判据（层名 + 参数形状 + 精度 + 保留激活）在这种层上会放行，然后执行**别人的**
// 录制结果：计划里烘死的是 `W·x`，这一层的数学却是 `−W·x`。
class NegatedLinear final : public nn::Layer
{
    nn::Linear inner_;

public:
    NegatedLinear(std::size_t in, std::size_t out) : inner_(in, out) {}

    // 刻意沿用内层的名字：只有结构身份能区分它们。
    [[nodiscard]] const char* layer_name() const noexcept override { return inner_.layer_name(); }

    [[nodiscard]] exstl::Result<void> init_impl(nn::ComputeEngine& engine) override
    {
        EX_TRY_CHECK(inner_.init(engine));
        return {};
    }
    [[nodiscard]] std::vector<nn::TensorRef> parameters() override { return inner_.parameters(); }
    [[nodiscard]] std::vector<nn::TensorRef> param_gradients() override
    { return inner_.param_gradients(); }
    [[nodiscard]] exstl::Result<nn::Tensor> forward(const nn::Tensor& input) override
    {
        EX_TRY(y, inner_.forward(input));
        EX_TRY_CHECK(engine_ref().scale_inplace(*y, -1.0f));
        return y;
    }
    [[nodiscard]] exstl::Result<nn::Tensor> backward(const nn::Tensor& grad_output) override
    {
        // y = −(W·x + b) ⇒ dX = −Wᵀ·g、dW = −x·gᵀ：把 −g 交给内层一次得到两者。
        EX_TRY(negated, engine_ref().clone(grad_output));
        EX_TRY_CHECK(engine_ref().scale_inplace(*negated, -1.0f));
        return inner_.backward(*negated);
    }
};

[[nodiscard]] exstl::Result<nn::TensorTape::Value>
halved_projection(nn::TensorTape& tape, const nn::TensorTape::Value& input,
                  const nn::TensorTape::Value& weight)
{
    EX_TRY(y, tape.matmul(weight, input));
    return tape.scale(*y, 0.5f);
}

void test_structure_identity()
{
    auto owner = make_engine();
    nn::ComputeEngine& engine = *owner;
    auto projection = [](nn::ComputeEngine& e) -> exstl::Result<nn::Model>
    {
        nn::Model model(e);
        EX_TRY_CHECK(model.add<nn::Linear>(kFeatures, kClasses));
        return model;
    };
    auto negated = [](nn::ComputeEngine& e) -> exstl::Result<nn::Model>
    {
        nn::Model model(e);
        EX_TRY_CHECK(model.add_layer(std::make_unique<NegatedLinear>(kFeatures, kClasses)));
        return model;
    };

    nn::TrainingConfig cfg;
    cfg.optimizer = "sgd";
    cfg.lr = 0.01f;
    cfg.weight_decay = 0.f;
    cfg.grad_accum_steps = 1;
    nn::UpdateMath math;
    const nn::UpdateProgram::OptimizerSpec spec{cfg.optimizer, math, false};
    auto plan = EX_UNWRAP(nn::UpdateProgram::capture(projection, kFeatures, kSamples, 0,
                                                     nn::squared_error_math(), spec));

    nn::Matrix input(kFeatures, kSamples), target(kClasses, kSamples);
    for (std::size_t i = 0; i < input.size(); ++i)
        input.span()[i] = static_cast<float>((i * 13 + 3) % 41) / 32.f - 0.5f;
    for (std::size_t i = 0; i < target.size(); ++i)
        target.span()[i] = static_cast<float>((i * 17 + 9) % 29) / 16.f - 0.9f;
    auto x = EX_UNWRAP(engine.from_matrix(input));
    auto y = EX_UNWRAP(engine.from_matrix(target));
    const nn::UpdateProgram::Batch batch{x, {}, {}, {}, y};

    // 正例：同一结构 ⇒ 计划可执行。
    auto same = make_session(engine, projection, cfg);
    nn::TrainingStepOptions options;
    options.lr = 0.01f;
    options.force_update = true;
    options.normalization_units = kClasses * kSamples;
    CHECK(same.train_program_step(plan, batch, options), "同一结构的模型可以执行计划");

    // 反例：同名、同形状、同精度，但类不同（数学不同）⇒ 必须拒绝。
    auto different = make_session(engine, negated, cfg);
    CHECK(!different.train_program_step(plan, batch, options),
          "同名同形但数学不同的层 ⇒ 拒绝绑定计划");
    CHECK(different.step_count() == 0, "被拒绝的绑定不推进会话计数");

    // 令牌机制（单元级）：同一个类的两个实例，声明的数学不同 ⇒ 结构不同。
    nn::ExpressionLayer plain(kFeatures, kClasses), scaled(kFeatures, kClasses);
    EX_UNWRAP(scaled.set_declaration(halved_projection));
    EX_UNWRAP(plain.init(engine));
    EX_UNWRAP(scaled.init(engine));
    const auto plain_structure = nn::layer_structure(plain);
    const auto scaled_structure = nn::layer_structure(scaled);
    CHECK(plain_structure.name == scaled_structure.name,
          "两个声明式层同名同形（旧判据看不出差别）");
    CHECK(plain_structure.token != scaled_structure.token, "不同声明 ⇒ 不同结构令牌");
    CHECK(!plain_structure.same_as(scaled_structure), "结构身份必须区分不同的声明");
    std::cout << "[ok] 结构身份：同名同形的不同数学被拒绝（旧判据会放行）\n";
}
// ── [6] 两个真实产品入口共用同一编译器 / 同一身份 / 同一损失声明 ──────────
// `mnist_train`（稠密目标）与 `text_train`（稀疏标签）都经
// `RunDriver::train_update → CrossEntropyBatch::execute`；这里让两种批**都带上
// 计划**跑一遍，并断言与不带计划的同一事务逐位一致。差别只有损失声明的格式。
void test_product_entries_share_one_compiler()
{
    auto owner = make_engine();
    nn::ComputeEngine& engine = *owner;
    auto build = [](nn::ComputeEngine& e)
    { return nn::build_mnist_mlp_model(e, {kFeatures, kHidden, kClasses}); };

    for (const bool sparse : {false, true})
    {
        nn::TrainingConfig cfg;
        cfg.optimizer = "adamw";
        cfg.lr = 0.01f;
        cfg.weight_decay = 0.1f;
        cfg.grad_accum_steps = 1;

        auto eager = make_session(engine, build, cfg);
        auto planned = make_session(engine, build, cfg);
        // 捕获规格取自 live 优化器的声明 ⇒ 两个入口不会各拼一份超参。
        const auto spec = nn::optimizer_spec_of(planned.optimizer(), false);
        const auto math = sparse ? nn::cross_entropy_math(nn::TargetFormat::SparseLabels)
                                 : nn::cross_entropy_math(nn::TargetFormat::DenseTargets);
        auto plan =
            EX_UNWRAP(nn::UpdateProgram::capture(build, kFeatures, kSamples, 0, math, spec));

        nn::Matrix input(kFeatures, kSamples);
        for (std::size_t i = 0; i < input.size(); ++i)
            input.span()[i] = static_cast<float>((i * 31 + 5) % 53) / 64.f - 0.4f;
        std::vector<std::size_t> labels(kSamples);
        std::vector<float> mask(kSamples, 1.f);
        nn::Matrix dense_target(kClasses, kSamples, 0.f);
        std::size_t units = 0;
        for (std::size_t c = 0; c < kSamples; ++c)
        {
            labels[c] = (2 * c + 1) % kClasses;
            dense_target.span()[labels[c] * kSamples + c] = 1.f;
            if (c == 1) mask[c] = 0.f;   // 一个被掩掉的位置：稀疏分母随批变化
            else ++units;
        }

        nn::CrossEntropyLoss ce;
        // `CrossEntropyBatch` 只持有 span ⇒ 宿主容器必须活过批（三元表达式会
        // 产生临时 vector，span 立刻悬垂）。
        const std::vector<std::size_t> batch_labels = sparse ? labels : std::vector<std::size_t>{};
        const std::vector<float> batch_mask = sparse ? mask : std::vector<float>{};
        for (std::size_t step = 0; step < 2; ++step)
        {
            nn::TrainingStepOptions options;
            options.lr = 0.01f;
            options.normalization_units = sparse ? units : kSamples;
            // 同一个装配函数：计划与非计划只差 `program` 这一个字段。
            auto prepare =
                [&](std::size_t,
                    const nn::UpdateProgram* program) -> exstl::Result<nn::CrossEntropyBatch>
            {
                EX_TRY(x, engine.from_matrix(input));
                nn::Tensor dense;
                if (!sparse) dense = EX_UNWRAP(engine.from_matrix(dense_target));
                return nn::CrossEntropyBatch{ce,       std::move(*x), std::move(dense),
                                             {},       batch_labels,  batch_mask,
                                             kClasses, program};
            };
            std::ignore = EX_UNWRAP(nn::RunDriver::train_update(
                eager, 1, options, [&](std::size_t i) { return prepare(i, nullptr); }));
            std::ignore = EX_UNWRAP(nn::RunDriver::train_update(
                planned, 1, options, [&](std::size_t i) { return prepare(i, &plan); }));
            require_same_parameters(engine, eager.model(), planned.model(),
                                    sparse ? "text-entry" : "mnist-entry");
        }
        std::cout << "[ok] "
                  << (sparse ? "稀疏标签（text_train 形态）" : "稠密目标（mnist_train 形态）")
                  << "：同一计划编译器 + 同一事务对象，逐位一致\n";
    }
}

} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--gpu") g_gpu = true;
        else return 2;
    }
    std::cout << "plan_parity_test（B03：计划执行 == 顺序执行 / 损失声明）"
              << (g_gpu ? " [gpu]" : " [cpu]") << "\n";
    test_state_free_optimizer("sgd", false, 0.9f);
    test_state_free_optimizer("sgd_momentum", true, 0.8f);
    test_second_loss_declaration();
    test_declaration_rejected();
    test_structure_identity();
    test_product_entries_share_one_compiler();
    if (g_fail == 0)
    {
        std::cout << "[结果] 全部通过\n";
        return 0;
    }
    std::cout << "[结果] " << g_fail << " 项失败\n";
    return 1;
}
