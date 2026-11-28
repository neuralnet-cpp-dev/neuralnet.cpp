// ── lifetime_contract_test — P0 生命周期契约（CPU 可跑的负例）───────────────
//
// 覆盖 docs/internal/28-lifecycle-v3.md §5 P0 的三处安全修复（不破坏 API）：
//   [1] ExprSegment 持 shared_ptr<ComputeEngine>：录制段内丢掉外部最后一个
//       引擎句柄，end() 仍然安全（原实现持裸引用 = 析构 UAF）
//   [2] ActivationOffloader 状态机：未 import 的导出不能被下一次 export 静默
//       覆盖；discard() 是 forward 入口的作废通道
//   [3] offload 精度协议：f32/f16 激活按自身精度存储并可原样导回（#P8）；
//       bf16/f64/t1_58 仍 fail-fast
//   [4] optimizer 先于 Model 析构（契约要求的顺序）下 step 正常
// ─────────────────────────────────────────────────────────────────────────

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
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

void test_expr_segment_holds_engine()
{
    auto engine = nn::create_cpu_engine();
    CHECK(engine != nullptr, "CpuEngine::create");

    auto begin = engine->begin_expr();
    CHECK(begin, "begin_expr");
    {
        nn::ExprSegment seg(engine);
        engine.reset();   // 外部最后一个句柄释放；守卫必须保活引擎
        auto end = seg.end();
        CHECK(end, "ExprSegment 强引用：外部句柄释放后 end() 仍安全");
    }
    CHECK(engine == nullptr, "外部引擎句柄确实已释放");
}

void test_offload_state_machine()
{
#ifdef NN_GPU_ENGINE
    auto engine = nn::create_gpu_engine("");
    if (!engine)
    {
        std::printf("[SKIP] offload 状态机：本机无可用 Vulkan 设备\n");
        return;
    }
    nn::Tensor a = engine->create_tensor(2, 3, nn::Precision::F32);
    nn::Tensor b = engine->create_tensor(4, 1, nn::Precision::F32);
    CHECK(a.valid() && b.valid(), "创建 F32 激活张量");

    nn::ActivationOffloader off;
    off.set_enabled(true);

    auto r1 = off.export_activations(*engine, {a, b});
    CHECK(r1, "首次 export 成功");
    CHECK(off.offloaded(), "export 后状态 = Offloaded");

    // 未 import 就再次 export：必须报错。原实现静默 return {} —— 下一次
    // backward 会把上一轮 slab 当成这一轮的激活导回（静默错值）。
    auto r2 = off.export_activations(*engine, {a, b});
    CHECK(!r2, "未 import 的重复 export 必须 fail-fast");
    if (!r2)
        CHECK(r2.error().message.find("尚未 import") != std::string::npos, "错误信息点明未 import");

    // forward 入口的作废通道：discard 后状态复位，可重新导出
    off.discard();
    CHECK(!off.offloaded(), "discard 后状态 = Idle");
    a = engine->create_tensor(2, 3, nn::Precision::F32);
    b = engine->create_tensor(4, 1, nn::Precision::F32);
    auto r3 = off.export_activations(*engine, {a, b});
    CHECK(r3 && off.offloaded(), "discard 后可重新 export");

    auto im = off.import_activations(*engine);
    CHECK(im, "import 成功");
    CHECK(!off.offloaded(), "import 后状态 = Idle");

    // 关闭开关 = 作废未消费的导出（成员缓存已置空，不能静默保留 Offloaded）
    CHECK(off.export_activations(*engine, {a, b}), "再次 export");
    off.set_enabled(false);
    CHECK(!off.offloaded(), "set_enabled(false) 复位状态");
#else
    std::printf("[SKIP] offload 状态机：构建未启用 Vulkan\n");
#endif
}

void test_offload_rejects_cpu_engine()
{
    // CPU 引擎的 offload 原语是 no-op（restore 返回 1×1）→ export 必须拒绝，
    // 否则成员缓存被置空、backward 拿到 1×1 张量（CLI 与 Session 也各自拒绝）。
    auto engine = nn::create_cpu_engine();
    nn::Tensor a = engine->create_tensor(2, 2, nn::Precision::F32);
    nn::ActivationOffloader off;
    off.set_enabled(true);
    auto r = off.export_activations(*engine, {a});
    CHECK(!r, "CPU 引擎 export 必须 fail-fast");
    if (!r) CHECK(r.error().message.find("仅支持") != std::string::npos, "错误信息说明仅支持 GPU");
    CHECK(!off.offloaded(), "失败后状态保持 Idle");
    CHECK(a.valid(), "失败路径不得改动激活张量");
}

void test_offload_f16_roundtrip()
{
#ifdef NN_GPU_ENGINE
    auto engine = nn::create_gpu_engine("");
    if (!engine)
    {
        std::printf("[SKIP] offload f16 协议：本机无可用 Vulkan 设备\n");
        return;
    }
    // #P8：slab 按激活自身精度存储 —— f32 4 B/元素、f16 2 B/元素，混排可用。
    nn::Tensor a = engine->create_tensor(2, 3, nn::Precision::F32);
    nn::Tensor h = engine->create_tensor(4, 1, nn::Precision::F16);
    CHECK(a.valid() && h.valid(), "创建 f32/f16 激活张量");

    // 数据保真：offload 是纯搬运，往返后内容必须一致。f16 原值取不可精确
    // 表示的数（0.1/-2.7/123.456/1e-4），先量化到 f16 再作为比较基准。
    std::array<nn::Scalar, 6> a_src{0.5f, -1.25f, 3.0f, 0.0f, 7.75f, -0.125f};
    const std::array<float, 4> h_orig{0.1f, -2.7f, 123.456f, 1.0e-4f};
    std::array<nn::f16, 4> h_src{};
    for (std::size_t i = 0; i < h_src.size(); ++i) h_src[i] = nn::f16{h_orig[i]};
    CHECK(engine->write(a, std::span<nn::Scalar>(a_src)), "写入 f32 激活数据");
    CHECK(engine->write(h, std::span<nn::f16>(h_src)), "写入 f16 激活数据");

    nn::ActivationOffloader off;
    off.set_enabled(true);
    auto r = off.export_activations(*engine, {a, h});
    CHECK(r, "f32/f16 混合激活 export 成功");
    CHECK(!a.valid() && !h.valid(), "export 后成员张量置空");
    // 2*3 个 f32 = 24 B；4*1 个 f16 = 8 B（8 B 对齐后共 32 B）
    CHECK(off.slab_bytes() >= 32, "slab 容量按各自精度记账");

    auto im = off.import_activations(*engine);
    CHECK(im, "import 成功");
    CHECK(a.valid() && a.precision() == nn::Precision::F32 && a.rows() == 2 && a.cols() == 3,
          "f32 激活形状/精度原样恢复");
    CHECK(h.valid() && h.precision() == nn::Precision::F16 && h.rows() == 4 && h.cols() == 1,
          "f16 激活形状/精度原样恢复（不再被抬成 f32）");

    std::array<nn::Scalar, 6> a_got{};
    std::array<nn::f16, 4> h_got{};
    CHECK(engine->read(a, std::span<nn::Scalar>(a_got)), "读回 f32 激活数据");
    CHECK(engine->read(h, std::span<nn::f16>(h_got)), "读回 f16 激活数据");

    bool a_same = true;
    for (std::size_t i = 0; i < a_src.size(); ++i)
        a_same &= std::bit_cast<std::uint32_t>(a_got[i]) == std::bit_cast<std::uint32_t>(a_src[i]);
    CHECK(a_same, "f32 激活内容逐位一致（offload 纯搬运）");

    bool h_bits_same = true, h_within_half_ulp = true;
    for (std::size_t i = 0; i < h_src.size(); ++i)
    {
        h_bits_same &= h_got[i].bits() == h_src[i].bits();
        // f16 表示精度判据：读回值与量化基准之差 ≤ 0.5 ulp（相邻 f16 间距）。
        const float q = static_cast<float>(h_src[i]);
        const float g = static_cast<float>(h_got[i]);
        const float up = static_cast<float>(nn::f16{static_cast<std::uint16_t>(h_src[i].bits() + 1u)});
        h_within_half_ulp &= std::fabs(g - q) <= 0.5f * std::fabs(up - q);
    }
    CHECK(h_bits_same, "f16 激活内容位级一致（按 f16 量化后比较）");
    CHECK(h_within_half_ulp, "f16 往返逐元素误差 ≤ 0.5 ulp");
#else
    std::printf("[SKIP] offload f16 协议：构建未启用 Vulkan\n");
#endif
}

void test_optimizer_before_model_order()
{
    auto engine = nn::create_cpu_engine();
    nn::Model model(*engine);
    CHECK(model.add<nn::Linear>(4, 3), "add Linear(4,3)");
    CHECK(model.add<nn::ReLU>(), "add ReLU");
    CHECK(model.add<nn::Linear>(3, 2), "add Linear(3,2)");

    {
        // 契约要求：优化器必须在参数所有者（Model）之前销毁
        auto opt_r = nn::create_optimizer("adam", *engine, model.parameters(),
                                          model.param_gradients(), 1e-3f);
        CHECK(opt_r.has_value(), "create_optimizer");
        if (!opt_r) return;
        std::unique_ptr<nn::Optimizer>& opt = *opt_r;
        auto zero = model.zero_grad();
        CHECK(zero, "zero_grad");
        auto step = opt->step();
        CHECK(step, "optimizer 先于 Model 析构时 step 正常");
    }   // opt 先析构 → 随后 model 析构，无悬垂引用
}

} // namespace

int main()
{
    std::printf("── P0 生命周期契约（ExprSegment / offload / optimizer 顺序）──\n");
    test_expr_segment_holds_engine();
    test_offload_state_machine();
    test_offload_rejects_cpu_engine();
    test_offload_f16_roundtrip();
    test_optimizer_before_model_order();

    if (g_fail == 0) std::printf("lifetime_contract_test: ALL PASS\n");
    else std::printf("lifetime_contract_test: %d failure(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
