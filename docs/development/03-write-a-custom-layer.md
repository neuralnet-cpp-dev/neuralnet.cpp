# 写一个自己的层（自定义 Layer 指南）

> **读者**：调用者（库使用者）。想在内置层之外加自己的结构时读本文。
> 背景实测报告（接入契约、7 个摩擦点的库外视角）见 [`09-custom-layer-ergonomics.md`](09-custom-layer-ergonomics.md)；
> 引擎原语清单见 [`../usage/03-compute-engine-usage.md`](../usage/03-compute-engine-usage.md)；
> 多精度语义契约见 [`05-mixed-precision.md`](05-mixed-precision.md)。
> **一句话结论**：本文的三步路径与示例层**经实测**——示例 `LowRankAdapter` 通过数值梯度检查
> （`max|num−an| = 4.7e-06`）并能训练收敛（`loss 0.0615 → 0.000116`，50 步 Adam）。
> **状态**：现行。

---

## 0. 最短路径（三步）

1. 写一个 `final : public nn::Layer` 的头文件，覆写 `init_impl` / `forward` / `backward`，
   需要可学习参数时再覆写 `parameters()` / `param_gradients()`。
2. `model.add<MyLayer>(args...)`（或 `model.add_layer(std::make_unique<MyLayer>(...))`）。
3. 训练循环、优化器、多精度、序列化**一并生效**——自定义层与内置层没有特殊分支。

---

## 1. 完整示例：`LowRankAdapter`

残差低秩适配器（LoRA 形态）：`out = x + B·(A·x)`，`A:(rank,dim)`、`B:(dim,rank)`，
`B` 零初始化 ⇒ 初始为恒等映射。选它是因为它同时压到五条契约：有可学习参数、
forward 需要缓存、backward 有转置 matmul、表达式受限（一个表达式至多一个 matmul）、
多精度免费。

```cpp
#include <neuralnet.cpp/nn.hpp>

namespace demo
{

class LowRankAdapter final : public nn::Layer
{
private:
    std::size_t dim_;
    std::size_t rank_;
    nn::Tensor a_;             // (rank, dim)
    nn::Tensor b_;             // (dim, rank)，零初始化 ⇒ 初始为恒等映射
    nn::Tensor grad_a_;
    nn::Tensor grad_b_;
    nn::Tensor x_cache_;       // forward 的输入（backward 用）
    nn::Tensor h_cache_;       // forward 的中间量 h = A·x（backward 用）

    // 梯度缓冲惰性分配：只推理的路径不该为梯度付存储。
    void ensure_grad_()
    {
        if (grad_a_.valid()) return;
        nn::ComputeEngine& engine = engine_ref();
        grad_a_ = engine.create_tensor(rank_, dim_, p_.param, nn::InitSpec::zero());
        grad_b_ = engine.create_tensor(dim_, rank_, p_.param, nn::InitSpec::zero());
        // 本函数返回 void → 用 EX_UNWRAP（终止式），不能用 EX_FAIL（返回语义）
        EX_UNWRAP(grad_a_.valid() && grad_b_.valid(),
                 "LowRankAdapter: 梯度缓冲初始化失败");
    }

public:
    // 构造函数只存形状；权重在 init_impl 里创建（那里才有引擎）
    LowRankAdapter(std::size_t dim, std::size_t rank) : dim_(dim), rank_(rank) {}

    [[nodiscard]] const char* layer_name() const noexcept override { return "LowRankAdapter"; }

    // ⚠ 覆写的是 init_impl（不是 init）：init 是 NVI 公共入口，先绑定引擎、
    //   再做精度能力校验，最后才转到 init_impl
    [[nodiscard]] nn::Result<void> init_impl(nn::ComputeEngine& engine) override
    {
        const nn::Scalar limit =
            std::sqrt(6.0f / static_cast<nn::Scalar>(dim_ + rank_));
        a_ = engine.create_tensor(rank_, dim_, p_.param,           // 精度用 p_.param
                                  nn::InitSpec::uniform(-limit, limit, nn::kInitSeed));
        if (!a_.valid()) EX_FAIL("LowRankAdapter: a 初始化失败");
        b_ = engine.create_tensor(dim_, rank_, p_.param, nn::InitSpec::zero());
        if (!b_.valid()) EX_FAIL("LowRankAdapter: b 初始化失败");
        return {};
    }

    [[nodiscard]] std::vector<nn::TensorRef> parameters() override { return {a_, b_}; }

    [[nodiscard]] std::vector<nn::TensorRef> param_gradients() override
    {
        ensure_grad_();
        return {grad_a_, grad_b_};
    }

    [[nodiscard]] bool grad_buffers_allocated() const noexcept override
    {
        return grad_a_.valid();
    }

    void clear_cache() override { x_cache_ = nn::Tensor{}; h_cache_ = nn::Tensor{}; }

    [[nodiscard]] std::vector<nn::TensorRef> activation_cache() override
    {
        std::vector<nn::TensorRef> r;
        if (x_cache_.valid()) r.emplace_back(x_cache_);
        if (h_cache_.valid()) r.emplace_back(h_cache_);
        return r;
    }

    // 声明"可重算单元"：checkpoint 模式下由基类默认 forward_recompute 重建缓存
    [[nodiscard]] bool recompute_supported() const override { return true; }

    // ⚠ forward 不收 engine 形参（新签名）：engine 在 init 时已绑定，经 engine_ref() 取回
    [[nodiscard]] nn::Result<nn::Tensor> forward(const nn::Tensor& input) override
    {
        nn::ComputeEngine& engine = engine_ref();
        if (input.rows() != dim_) EX_FAIL("LowRankAdapter: input 形状不匹配");
        // checkpoint 模式：不得保留中间激活（否则梯度检查点白开）
        if (!checkpoint_mode_) x_cache_ = input;

        // 表达式①：h = A·x —— 一个表达式至多一个 matmul，故必须分两次 compute
        auto h = nn::dsl::compute(engine, nn::dsl::matmul(a_, input, false, false),
                                  rank_, input.cols(), p_.compute);
        EX_TRY_CHECK(h);
        if (!checkpoint_mode_) h_cache_ = *h;

        // 表达式②：out = x + B·h（残差恒等路径）
        return nn::dsl::compute(engine,
            nn::dsl::leaf(input) + nn::dsl::matmul(b_, *h, false, false),
            dim_, input.cols(), p_.compute);
    }

    [[nodiscard]] nn::Result<nn::Tensor> backward(const nn::Tensor& grad_output) override
    {
        nn::ComputeEngine& engine = engine_ref();
        if (!x_cache_.valid() || !h_cache_.valid())
            EX_FAIL("LowRankAdapter: 缓存缺失（checkpoint 模式需先 forward_recompute）");
        ensure_grad_();

        // gb = B^T·g → (rank, B)
        EX_TRY(gb, nn::dsl::compute(engine, nn::dsl::matmul(b_, grad_output, true, false),
                                    rank_, grad_output.cols(), p_.compute));
        // grad_a += gb·x^T → (rank, dim)
        auto acc_a = nn::dsl::compute_into(engine,
            nn::dsl::leaf(grad_a_) + nn::dsl::matmul(*gb, x_cache_, false, true), grad_a_);
        EX_TRY_CHECK(acc_a);
        // grad_b += g·h^T → (dim, rank)
        auto acc_b = nn::dsl::compute_into(engine,
            nn::dsl::leaf(grad_b_) + nn::dsl::matmul(grad_output, h_cache_, false, true), grad_b_);
        EX_TRY_CHECK(acc_b);
        // grad_x = g + A^T·gb → (dim, B)
        return nn::dsl::compute(engine,
            nn::dsl::leaf(grad_output) + nn::dsl::matmul(a_, *gb, true, false),
            dim_, grad_output.cols(), p_.compute);
    }
};

} // namespace demo
```

> **输出形状可省**：上例的 `dsl::compute(engine, expr, rows, cols, P)` 可写成
> `dsl::compute(engine, expr, P)` —— 输出网格由表达式推导（逐元素/广播/归约视图/
> matmul 段各按广播规则合并，口径见 [`02-cpp-api-manual.md`](02-cpp-api-manual.md) §6）。
> 推导不出的网格（如裸广播向量）会返回错误并提示改用显式形式，不会猜形状；
> 两种写法在同一表达式上**结果逐位一致**（库内 6 处调用点已改为省略形式）。

### 接入与训练（与内置层逐字一致）

```cpp
auto engine_owner = nn::create_cpu_engine();   // 工厂（实现编在 libnn-cpu.so，经工厂拿）
nn::ComputeEngine& engine = *engine_owner;
nn::Model model(engine);
EX_UNWRAP(model.add<nn::Linear>(28, 3));
EX_UNWRAP(model.add<demo::LowRankAdapter>(3, 2));   // dim=3, rank=2

auto opt = nn::create_optimizer("adam", engine, model.parameters(),
                                model.param_gradients(), 1e-2f);
// 循环体与内置层完全一样：zero_grad → forward → loss → backward → step
```

---

## 2. 接入契约（逐条）

这些点**编译器兜不住**（写了才对、不写也能过编译），是本指南的核心。

| # | 契约 | 不遵守的后果 |
|---|---|---|
| 1 | 覆写 **`init_impl(engine)`**，不是 `init` | `init` 是 NVI（绑定引擎 + 精度能力校验），覆写它 = 绕过校验 |
| 2 | `forward` / `backward` **不带 engine 形参**；用 `engine_ref()` 取引擎 | 旧签名编译失败（这是有意的） |
| 3 | `checkpoint_mode_ == true` 时 forward **不得**保留中间激活 | 编译通过、普通训练正常，**只有开梯度检查点才崩** |
| 4 | 覆写 `clear_cache()` / `activation_cache()` | 不报错，但 activation offload 与本层缓存释放**静默失效**（显存泄漏） |
| 5 | 参数精度用 `p_.param`、算子输出精度用 `p_.compute`、数值敏感链用 `p_.stable` | 硬编码 F32 = 编译过、测试过、**静默失去 f16 收益** |
| 6 | `parameters()` 与 `param_gradients()` **同序同数量** | 优化器把梯度写到错的参数上 |
| 7 | `p_` 在 `init` 之后不可变（`set_precision_profile` 已 init 时 fail-fast） | 触发 fail-fast；只要保证 profile 在 add 之前设好即可 |
| 8 | 层内若有训练/推理**双态行为**（Dropout、BatchNorm 等），覆写 `set_training(bool)`：先调基类（基类按 `param_children()` 广播），再记本地标志 | 编译过、训练过；只在 `model.set_training(false)` 推理时行为错（Dropout 仍生效 / BN 仍用批统计） |
| 9 | 非可学习但需随模型落盘的状态（BN 的 running mean/var 等）覆写 `extra_state()`，与 `parameters()` 分开 | 权重能存、这类状态**静默丢失**（推理精度错且无报错） |

> 第 8/9 条只有持"非参数状态"的层才需要：`Model::set_training` 逐层转发、序列化按
> `parameters()` + `extra_state()` 两批落盘（见 `model_container.hpp` / `model_serialization.hpp`）。
> 普通层用基类默认（`set_training` 空广播、`extra_state` 返回空）即可。

### 2.1 复合层（持子层）额外两条

如果层内部持有别的 `Layer`：

- 覆写**受保护的** `param_children()` 按顺序返回子层指针——参数的**下标转发**（`export_param` /
  `import_param`）靠它，序列化才认得你的子层参数；
- 覆写 `set_precision_profile`：先调基类（先校验），再逐个把 profile 下传给子层与辅助对象
  （RoPE / 位置编码器），否则子层内的 DSL 求值退回 F32；
- 覆写 `set_training` 时同样先调基类（基类只广播 `param_children()`），再把开关下传给**非参数子层**
  （无参数的 Dropout 之类不会被基类广播到）；子层若有 `extra_state()`，父层的 `extra_state()`
  要按需汇总（序列化只认父层返回的那一批）。

### 2.2 精度能力声明（可选）

默认声明 `PrecisionSupport::rounding_all_slots()` = `{f16, f32}` × 四槽，所以普通层**一行不用写**。
只有当你的层需要**别的**精度（例如像 `BitLinear` 那样只接受 `param=T1_58`）时才覆写：

```cpp
[[nodiscard]] nn::PrecisionSupport precision_support() const override
{
    nn::PrecisionSupport s = nn::PrecisionSupport::rounding_all_slots();
    // s.param = nn::PrecisionSet::of({nn::Precision::T1_58});   // 例：只接受三值权重槽
    return s;
}
```

`nn::Layer::init` 会在初始化期把不兼容组合拦下，报错含层名 + 槽位 + 取值 + 允许集合。
若层同时持线性子层又想支持三值权重，用 `nn::split_ternary_profile(layer_name, profile, ternary)`
分流（自身拿 `param` 归一化为 f32 的那份，线性子层拿 `param=T1_58` 的那份）。

### 2.3 层内辅助数据（索引/位置/掩码/斜率等）

层自算的小规模辅助数据经**正式宿主桥** `nn::upload_span` / `nn::download_span` /
`nn::download_vector` 进出（定义在 `compute_engine.hpp`）。库外代码只依赖 `nn::`；
`nn::detail` 是内部实现细节与禁用后门，不承诺兼容性：

```cpp
// 上传：(rows, cols, P) 新建张量；f16 目标按 RNE 舍入，与 from_matrix 同口径
nn::Tensor pos = EX_UNWRAP(nn::upload_span(engine, seq, d_model, p_.param, std::span(enc)));
// 下载：张量 → 既有标量缓冲；f16 先升 f32（无损）
EX_UNWRAP(nn::download_span(engine, *t, std::span(out)));
```

适用范围只限**层自算的小规模辅助数据**；数据集、预训练权重、落盘等大批量 I/O 走 I/O 层的
`from_matrix` / `to_matrix`（铁律 #12 禁止层内出现 `Matrix`，这两者是留给 I/O 载体的）。

---

## 3. 数值梯度自检（backward 写错时唯一的兜底）

新层的转置标志最容易写错，而库**不提供**公共梯度检查工具——把下面这段抄进你的测试
（自包含，约 40 行）。它遍历 `model.parameters()` / `model.param_gradients()`，
对每个参数抽样若干元素做中心差分：

```cpp
auto engine_owner = nn::create_cpu_engine();   // 工厂（实现编在 libnn-cpu.so，经工厂拿）
nn::ComputeEngine& engine = *engine_owner;
nn::Model model(engine);
EX_UNWRAP(model.add<nn::Linear>(4, 3));
EX_UNWRAP(model.add<demo::LowRankAdapter>(3, 2));   // 换成你的层

const std::size_t in_dim = 4, dim = 3, batch = 4;
nn::Tensor x = EX_UNWRAP(engine.try_create_tensor(in_dim, batch, nn::Precision::F32,
                                                 nn::InitSpec::uniform(-1.f, 1.f, 7)));
nn::Tensor zero = EX_UNWRAP(engine.try_create_tensor(dim, batch, nn::Precision::F32,
                                                    nn::InitSpec::zero()));
nn::MSELoss mse;
auto loss_once = [&]() -> double {
    nn::Tensor out = EX_UNWRAP(model.forward(x));
    return static_cast<double>(EX_UNWRAP(mse.forward(engine, out, zero)));
};

// 1. 解析梯度：一次 forward + backward
EX_UNWRAP(model.zero_grad());
nn::Tensor out = EX_UNWRAP(model.forward(x));
(void)EX_UNWRAP(mse.forward(engine, out, zero));
nn::Tensor gout = EX_UNWRAP(mse.backward());
(void)EX_UNWRAP(model.backward(gout));

// 2. 逐参数抽样做中心差分
auto params = model.parameters();
auto grads  = model.param_gradients();
const double eps = 1e-3;
double max_err = 0.0;
for (std::size_t pi = 0; pi < params.size(); ++pi)
{
    nn::Tensor& P = params[pi].get();
    nn::Tensor& G = grads[pi].get();
    std::vector<nn::Scalar> pv(P.size()), gv(G.size());
    EX_UNWRAP(engine.read(P, std::span(pv)));
    EX_UNWRAP(engine.read(G, std::span(gv)));
    for (std::size_t k = 0; k < std::min<std::size_t>(P.size(), 4); ++k)
    {
        const std::size_t idx = (k * 5 + 1) % P.size();
        const nn::Scalar orig = pv[idx];
        pv[idx] = nn::Scalar(static_cast<double>(orig) + eps);
        EX_UNWRAP(engine.write(P, std::span(pv)));
        const double lp = loss_once();
        pv[idx] = nn::Scalar(static_cast<double>(orig) - eps);
        EX_UNWRAP(engine.write(P, std::span(pv)));
        const double lm = loss_once();
        pv[idx] = orig;
        EX_UNWRAP(engine.write(P, std::span(pv)));
        const double num = (lp - lm) / (2.0 * eps);
        max_err = std::max(max_err, std::fabs(num - static_cast<double>(gv[idx])));
    }
}
std::printf("gradcheck: max|num-an| = %.3e\n", max_err);   // 应 << 1e-3
```

实测（上面这个层、CPU、f32）：`max|num-an| = 4.7e-06`。
把 `model.add<demo::LowRankAdapter>` 换成你的层、`target` 换成真实标签即可复用。

---

## 4. GPU 检查清单（CPU 通过 ≠ GPU 通过）

自定义层的新结构**不需要任何构建期登记**：表达式执行全程运行期 JIT。把它跑到 GPU 上：

1. **先保证 CPU 上通过**（含上面的数值梯度检查）；
2. **GPU 执行（运行期 JIT，无需 CMake）**：结构在 GPU `eval_expr` miss 时按
   `expr_spec_key` 懒加载 `libnn-kernelgen` 现编 SPIR-V 并持久化进 `.nnk` 缓存；
   首次有一次性编译延迟（可用 `nn::model_warmup()` 提前预热）。
3. 训练/推理时用 `engine.begin_batch()` / `engine.end_batch()` 包住 forward（可选，消提交开销）——
   注意**录制期引用的张量必须活到 `end_batch()` 之后**（铁律 #6）。

### 4.1 GPU 表达式验证 demo 编写要点（正向清单）

写一个"自定义表达式在 GPU 上对拍 CPU"的验证/演示程序时，按这些点写可一次通过：

1. **引擎以 `shared_ptr` 持有，传给 `dsl::compute` 时解引用**：`auto gpu = nn::create_gpu_engine("850M");`（设备名子串，空串 = 自动选卡；失败返回 `nullptr`，用 `nn::last_error()` 说明）
   然后 `nn::dsl::compute(*gpu, expr, rows, cols)`（`dsl::compute` 收 `ComputeEngine&`，不是 `shared_ptr`）。
   同理 `gpu->from_matrix(...)` / `gpu->to_matrix(...)` 用箭头。
2. **Tensor 一律经引擎创建**（铁律 #11）：输入用 `auto xg = gpu->from_matrix(m);`，不要用
   `Tensor::from_matrix(m)` 静态构造（那是库内 I/O 层的内部通道，demo 里不可用）。
3. **取结果数据走引擎下载**：`auto gm = gpu->to_matrix(*result);` 得到 `Matrix`，再读
   `gm->span()` 逐元素对比；`result` 本身是 `Tensor`，不能当 `Matrix` 用。
4. **表达式直接内联传给 `dsl::compute`**，输出形状 `rows/cols` 显式给出（无形状重载依赖
   表达式能推导网格，验证 demo 显式给最稳）。表达式不要包进 lambda 再返回——`compute` 的
   模板推导对直接内联的表达式最可靠；从函数返回的表达式类型可能不满足 `DslExpr` 约束。
5. **要验证 JIT 路径时**：用一个还不在 `.nnk` 缓存里的新结构（如 `leaf(x)*leaf(y)+3`），
   并设 `NN_KERNELGEN_PATH` 指向 `libnn-kernelgen`、`NN_KERNEL_CACHE_PATH` 指向
   **独立的临时缓存文件**做干净起点（运行前删除该文件）——这样"首次现编 → 落盘 → 命中"
   全过程可复现；跑完读缓存文件里的 `kernel.*` 字段确认落盘。
6. **计时口径**：首次 GPU 执行耗时**包含引擎初始化 + 一次性 JIT 编译 + 首次提交**，
   不是该 kernel 的纯执行性能。要测执行性能，用**缓存命中后的多次执行取均值**（此时走
   纯执行路径）。`model_warmup()` 的目的正是把编译延迟挪到启动期、让首次真实推理命中。
7. **CPU 参考与 GPU 同表达式**：同一表达式在 `CpuEngine` 上求值，再 `to_matrix` 逐元素
   比 `max_err`（容差按 1e-4 量级）。CPU/GPU 同表达式保证对拍语义一致。

> 以上 1–4 点在 `src/jit_demo.cpp`（GPU 表达式验证演示）中已按此写法固化；5–6 点是演示
> JIT 能力时的可复现口径（环境变量控制 + 独立缓存起点 + 命中后测执行性能）。

---

## 5. 常见编译错误与正确写法

| 你写的 | 报错 | 正确写法 |
|---|---|---|
| `if (!ok) EX_FAIL("...")` 在 `void` 函数 / `main` 里 | `-Wreturn-mismatch`（`EX_FAIL` = `return std::unexpected`） | `EX_UNWRAP(ok, "...")` 或 `EX_FATAL("...")` |
| `auto x = EX_UNWRAP(engine.from_matrix(m)); *x;` | `member reference type 'Tensor' is not a pointer` | `EX_UNWRAP` **已解包**，`x` 就是 `Tensor` |
| `EX_UNWRAP(model.backward(g));`（丢弃 `[[nodiscard]]`） | `ignoring return value ... nodiscard` | `(void)EX_UNWRAP(model.backward(g));` |
| `opt->zero_grad();` 忽略返回值 | `-Wunused-result` | `EX_UNWRAP(opt->zero_grad());` |
| 覆写 `init(engine)` 而不是 `init_impl` | 行为异常（绕过 NVI 校验） | 覆写 `init_impl` |
| 一个表达式里写两个 `dsl::matmul` | 折叠失败（不是清晰断言） | 拆成两次 `dsl::compute` |
| forward 无条件 `x_cache_ = input;` | 梯度检查点下崩 | 加 `if (!checkpoint_mode_)` |

---

## 6. 免费获得的四件事（无需写代码）

1. **优化器接入**：`parameters()` / `param_gradients()` 各返回一个列表，
   `create_optimizer` / `zero_grad` / `clip_grad_norm` 全部自动生效。
2. **多精度**：全程用 `p_.param` / `p_.compute`，`--f16` 配置下自动获得 f16 存储 + f32 计算。
3. **序列化**：默认按 `Dense` 形态导出/导入（`export_param` / `import_param` 基类已实现）；
   复合层只要正确实现 `param_children()` 就能整树落盘。
4. **剖析**：`NN_PROFILE=1` 时，`Model` 的逐层 scope 已包含你的层（无需额外插桩）。

> 相关样例：`src/jit_demo.cpp`（自定义表达式在 GPU 上对拍 CPU + JIT 缓存可见性）。
