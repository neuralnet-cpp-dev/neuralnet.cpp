// ── text_train_config.hpp — text_train 的配置与 CLI 参数解析层 ───────────────
//
// 本头是 text_train 唯一允许**直接终止进程**的地方（`std::exit`）：参数错误属于
// 用户输入错误，用退出码表达最直接（与 mnist_train 的 parse_args 同口径）。
// 训练循环 / 恢复 / 断点保存三个模块一律返回 `Result`，不终止进程——见
// docs/internal/18-roadmap.md §4.2 P1-1 的"std::exit 只在 CLI 参数解析层出现"。
//
// 内容：
//   * `TrainConfig`（train_loop / recovery / checkpoint 三模块的输入）
//   * `print_text_train_usage`（--help 排版，走 nn::cli::Help）
//   * `parse_text_train_args`（argv → TrainConfig，错误即 exit(1)/exit(0)）
//
// 注：`--help` 的**文案与排版**属于对外契约（gui_cli_audit / 文档审计会比对选项
// 名单），改动前先跑 `python bench/gui_cli_audit.py`。
// ─────────────────────────────────────────────────────────────────────────

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "neuralnet.cpp/core_config.hpp"        // nn::Scalar
#include <exstl/errors.hpp>        // exstl::parse_number
#include "neuralnet.cpp/compute_optimizer.hpp"  // nn::find_optimizer / optimizer_names
#include "neuralnet.cpp/domain_gpt.hpp"         // GPT_* 默认形状
#include "neuralnet.cpp/lr_scheduler.hpp"       // nn::is_known_lr_schedule / lr_schedule_names
#include "neuralnet.cpp/model_spec.hpp"         // PosEncodingType / ActivationType / NormType
#include "neuralnet.cpp/precision.hpp"          // nn::Precision / PrecisionProfile
#include "neuralnet.cpp/text_train_config.hpp"  // nn::TextTrainConfig（配方唯一真源）
#include "neuralnet.cpp/cli/cli_gpu_option.hpp"    // nn::cli::parse_gpu_option
#include "neuralnet.cpp/cli/cli_help.hpp"          // nn::cli::Help
#include "neuralnet.cpp/cli/cli_precision.hpp"     // nn::cli::parse_precision

namespace nn::cli
{
using nn::Scalar;

// 精度解析统一走 cli_precision.hpp 的 nn::cli::parse_precision（#R8）。

// ==================== 帮助信息 ====================
inline void print_text_train_usage(const char* prog)  // inline：同 parse_text_train_args（P5 模块化）
{
    nn::cli::Help help(std::cout, prog, "GPT 文本生成训练程序");

    help.usage("<dataset.nndataset> [选项]");

    help.section("参数");
    help.item("<dataset.nndataset>", "数据集文件路径 (.nndataset，由 dataset_gen 生成；\n词表/loss "
                                     "掩码/test 子集都在生成期定好)");

    help.section("选项");
    help.opt("--save <path>",
             "推理模型保存路径 (默认: "
             "gpt_model.nnmodel；\n只含推理所需参数——三值层写打包形态，不含训练参数)");
    help.opt("--resume <path>",
             "从模型文件恢复训练：\n断点 .nnckpt = "
             "断点续训（形状/配方/计数器由断点决定，二者不得再由命令行给出）；\n推理模型 .nnmodel "
             "= warm start（SFT：CLI 全权、优化器冷启动；\n三值模型的打包权重按文件 τ 反量化成 f32 "
             "latent 后可继续训练）");
    help.opt("--resume-epoch <n>", "从第 n 个 epoch 继续 (0-based，需配合 --resume；默认 0)");
    help.opt("--resume-step <n>", "从本 epoch 内第 n 步继续 (0-based，需配合 --resume；默认 0)");
    help.opt("--epochs <n>", "训练轮数 (默认: 10)");
    help.opt("--lr <lr>", "学习率 (默认: 0.001)");
    help.opt("--batch-size <n>", "理论 global batch / 每次参数更新的样本数 (默认: 32)");
    help.opt("--accum-steps <n>",
             "梯度累积次数 (默认: 1)\n实际 micro-batch = batch-size / accum-steps；必须整除");
    help.opt("--seq-len <n>", "序列长度 (默认: 256)");
    help.opt("--stride <n>",
             "滑动窗口步长 (默认: 等于 --seq-len，即不重叠)\n设小可产生重叠窗口，增加训练样本数");
    // RV-04：名单文本由 nn::optimizer_table()（唯一真源）生成，不再手抄
    help.opt("--optimizer <name>", "优化器: " + nn::optimizer_names("/") +
                                       " (默认: adam)\nadamwquant: 量化状态的 AdamW（状态 4 B/权重 "
                                       "vs 8 B；见 docs/internal/21 §4.13）");
    help.opt("--weight-decay <w>", "AdamW 权重衰减系数 (默认: 0.01)");
    help.opt("--beta1 <b>", "Adam/AdamW 一阶动量衰减 β1 (默认: 0.9，sgd/muon 忽略)");
    help.opt("--beta2 <b>", "Adam/AdamW 二阶动量衰减 β2 (默认: 0.999，sgd/muon 忽略)\nLLM "
                            "预训练惯例常取 0.95 (GPT-3/LLaMA 配方)");
    help.opt("--max-norm <f>", "梯度裁剪最大全局 L2 范数 (默认: 0=不裁剪)");
    help.opt("--log-interval <n>", "每隔多少 step 显示进度 (默认: 50)");
    help.opt("--save-interval <n>", "每隔多少 update step 保存训练断点 .nnckpt (默认: "
                                    "100；\n文件名 = --save 的路径换 .nnckpt 扩展名)");
    help.opt("--max-steps <n>",
             "本次运行最多执行多少 update step (默认: 0=不限)\n按本进程参数更新次数计，可与 "
             "--resume 组合分段跑；用于吞吐实测/分段训练");
    help.opt("--grad-log", "显示梯度统计 (范数/最大值/均值)");
    help.opt("--gpu [索引|名称]",
             "启用 GPU 加速 (需要 Vulkan SDK)\n空格形式只收枚举索引；名称子串用 --gpu=<名称>，如 "
             "--gpu=NVIDIA / --gpu=40HX");
    help.opt("--help, -h", "显示此帮助信息");

    help.section("数据加载 (docs/internal/39 流式加载)");
    help.opt("--data-mode <mapped|materialize>",
             "语料取数后端 (默认: mapped)\nmapped: 只读映射直读——打开 O(1)、不整段物化、"
             "常驻交给页缓存\nmaterialize: 整段读进堆（映射不可用的环境：网络盘 / 加密或压缩卷；"
             "也是排障与对拍口径）");
    help.opt("--prefetch-lookahead <n>",
             "后台预取的步数 (默认: 4)\n装配未来 n 步的 micro-batch，训练线程只取不算；"
             "0 = 关闭（每步同步装配，便于逐位对照/排障）");

    help.section("模型结构");
    help.opt("--model <type>",
             "旧脚本兼容参数：gpt = 默认全注意力；rapt 展开为全 rla 排布并使用 RoPE"
             "（不能与显式 --positional-encoding 同用）；新配置请用 --arch-layout");
    help.opt("--positional-encoding <type>",
             "位置编码类型: learned/sinusoidal/alibi/rope (默认: learned)\nlearned: 可学习位置嵌入 "
             "(GPT 原版)\nsinusoidal: 正弦波固定位置编码 (不参与训练)\nalibi: 线性偏置注意力 "
             "(无位置嵌入，支持长度外推)\nrope: 旋转位置编码 (现代方案，在注意力 Q/K 上施加)");
    help.opt("--activation <type>",
             "FFN 激活: gelu/swiglu/relu2 (默认: gelu)\ngelu: QuickGeLU (GPT-2 风格)\nswiglu: "
             "SwiGLU (LLaMA/Mistral 风格，每参数效率更高)\nrelu2: 门控平方 ReLU (BitNet b1.58 2B4T "
             "的 hidden_act)");
    help.opt("--norm <type>", "归一化层: layernorm/rmsnorm (默认: layernorm)\nlayernorm: LayerNorm "
                              "(GPT-2 风格)\nrmsnorm: RMSNorm (LLaMA/Mistral 风格，更快更稳)");
    help.opt("--d-model <n>", "模型维度 (默认: 128)");
    help.opt("--num-heads <n>", "注意力头数 (默认: 4)");
    help.opt("--num-layers <n>", "Transformer 层数 (默认: 4)");
    help.opt("--d-ff <n>", "FFN 中间维度 (默认: 512)");
    help.opt(
        "--arch-layout <text|file>",
        "自定义逐层排布：逗号分隔的 own:<n_head_kv> / share / rla（需 rope），可追加 @窗口 或 "
        "@窗口:前缀:锚点间隔\n如 "
        "own:4,share,share,own:2,share（5 层：两个共享组；share 复用最近 own 层的 "
        "K/V）\nown 的 <n_head_kv> 可逐层不同（逐层 GQA），0 = 全部头（MHA）；"
        "参数是文件路径时读文件内容。\n与 --cla-group 互斥；含 share 时与 --checkpoint-every 互斥");
    help.opt("--cla-group <n>",
             "CLA 跨层 KV 共享的分组大小 (默认: 1=关闭)\n每 N 个相邻 block 共用一组 K/V"
             "（Cross-Layer Attention）：\n组内首块持 K/V 投影，其余块不建 K/V 投影、反向只反向一次；\n"
             "KV cache 减少为 1/N。与 --checkpoint-every 互斥（检查点下无法保证组长的\n"
             "缓存重建顺序）");

    help.section("学习率调度");
    help.opt("--lr-schedule <type>",
             "学习率调度: fixed/cosine/multistep/step_cosine (默认: fixed)\ncosine: 余弦退火 (epoch 级)，lr "
             "从初始值衰减到 min-lr\nmultistep: 每过一个 milestone 乘一次 gamma\nstep_cosine: 余弦退火 (step "
             "级)，按单个训练步预热+退火，\n适合每 epoch 步数很多的场景 (如大语料)");
    help.opt("--warmup-epochs <n>", "线性预热轮数 (默认: 0，仅 cosine)");
    help.opt("--warmup-steps <n>", "线性预热步数 (默认: 0，仅 step_cosine)");
    help.opt("--min-lr <lr>", "余弦退火最低学习率 (默认: 1e-6)");
    help.opt("--lr-per-epoch <v1,v2,...>", "手动指定每轮学习率 (逗号分隔，优先级最高)");

    help.section("显存优化");
    help.opt(
        "--checkpoint-every <n>",
        "每 N 个 Transformer block 重算一次 forward (激活重计算，默认: "
        "0=不启用)\n1=每块都重算，显存收益最大，以约 1 次额外前向\nFLOPs 为代价省去整层激活驻留");
    help.opt("--activation-offload",
             "把每块激活搬 host-visible，backward 拷回\n不重算，FLOPs 保持 1.0×，代价是 PCIe "
             "传输；可与\n--checkpoint-every 混合使用：checkpoint 块重算、其余块 offload；仅 GPU "
             "有效；\n与 --t1_58 / bf16 / f64 精度不兼容（slab 只存 f32/f16，f16 激活按 2B 存）；"
             "\n与 --cla-group>1 或含 share 的 --arch-layout 互斥");
    help.note("GPU 训练每 step 末尾自动归还完全空闲的内存池底材 (L2 整块释放)。");

    help.section("Batch 录制粒度");
    help.opt("--flush-interval <n>", "每 N 个 Transformer block flush 一次 (默认: 1)");
    help.opt("--no-warmup",
             "跳过 JIT 预热（GPU 默认开训前跑一遍代表性 forward，\n"
             "表达式预编进 kernels.nnk，消除首步 JIT 冷启动）");
    help.note("按层切 batch 缩短 D1 延迟销毁锁窗、拆分大提交防 TDR；\n非阻塞提交后细粒度 flush "
              "的额外 submit 代价不在关键路径，\n不影响 batch_size 和训练质量");

    help.section("混合精度 (docs/development/05-mixed-precision.md)");
    help.opt("--f16", "快捷方式: f16 存储 (param/compute=F16，stable/optimizer=F32)");
    help.opt("--t1_58", "快捷方式: 精度预设 t1_58 = f16 存储 + "
                        "三值权重\n(param=T1_58，compute=F16，stable/optimizer=F32；等价于 --f16 "
                        "再把 param 换成 t1_58)。\n范围与前置拒绝同 --precision-param "
                        "t1_58（docs/internal/21-quantized-weights.md §4.10）");
    help.opt("--precision-param <f16|f32|t1_58>",
             "权重/参数精度 (默认: f32)；t1_58 = 三值权重（1.58-bit）——\n"
             "GPT 已支持（注意力 4 投影 + fc1/fc2 + 未 tie 的 LM head 全部换成\n"
             "BitLinear；P1.5 落地）；--model rapt 选它会被前置拒绝\n"
             "(docs/internal/21-quantized-weights.md §4.8.3)");
    help.opt("--precision-compute <f16|f32>", "常规算子计算精度 (matmul/逐元素/gather，默认: f32)");
    help.opt("--precision-stable <f16|f32>",
             "数值敏感算子精度 (softmax/LayerNorm/loss，默认: f32)");
    help.opt("--precision-optimizer <f16|f32>", "优化器状态精度 (Adam m/v，默认: f32)");
}
struct TrainConfig : nn::TextTrainConfig
{
    // ── 入口相关（不属于训练配方）────────────────────────────────────────
    std::string text_path;
    // JIT 预热（P3/D5）：GPU 上开训前跑一遍代表性 forward（表达式现编进
    // .nnk 缓存）。--no-warmup 逃生；CPU 路径本就跳过。
    bool jit_warmup = true;
    // 推理模型（.nnmodel，Model 角色）：只含推理所需参数（三值层写打包形态）。
    std::string save_path = "gpt_model.nnmodel";
    std::string resume_path;
    std::size_t d_model = nn::GPT_D_MODEL;
    std::size_t num_heads = nn::GPT_NUM_HEADS;
    std::size_t num_layers = nn::GPT_NUM_LAYERS;
    std::size_t d_ff = nn::GPT_D_FF;
    bool legacy_all_rla = false;
    bool load_existing = false;
    bool gpu_enabled = false;
    std::string gpu_device;         // --gpu 的可选设备选择子（空 = 自动选卡）
    nn::PosEncodingType pos_encoding = nn::PosEncodingType::Learned;
    bool pos_encoding_set = false;   // 显式给了 --positional-encoding（与 --model rapt 冲突校验用）
    nn::ActivationType activation = nn::ActivationType::GeLU;  // FFN 激活
    nn::NormType norm_type = nn::NormType::LayerNorm;           // 归一化层类型
    std::size_t cla_group = 1;                                  // CLA 分组（1=关闭）
    std::string arch_layout;                                     // 逐层排布（空=同构）

    // batch 录制粒度：在 Transformer block 间按间隔 flush，拆分大提交。
    // 探针实测：flush 粒度是显存与速度的双重杠杆——
    // 帧越细，"已析构但等帧 reap"的死内存越少（中途 reap 更早生效）。
    //   flush1 = 3914MiB/4.6s，flush2 = 4170MiB/4.8s，flush4 = 5488MiB/6.2s
    // 故默认 flush_interval = 1（更省显存且更快；TDR 拆分粒度也更细）。
    std::size_t flush_interval = 1;          // 0=不间断，>0=每 N 个 block flush

    // 梯度检查点（激活重计算 L1）：每 N 个 GPTBlock 重算一次
    std::size_t checkpoint_every = 0;        // 0=不启用（默认），>0=每 N 个 block 重算

    // activation offload（L1-offload）：把每块内部激活搬 host-visible，backward 拷回
    bool activation_offload = false;         // false=不启用（默认）

    // ── 本进程**显式给出**的 A/B 类旗标（P1-2；按旗标名登记，不含值）──────
    // 断点续训（role=Checkpoint 且带训练状态段）时，这些旗标一律禁止输入
    // （docs/internal/23 §2.1.1），续训路径据此报错；`role=Model`（SFT warm start）
    // 时它们才是合法的配方来源。
    std::vector<std::string> explicit_train_flags;
};

// ── 断点续训禁列（P1-2，docs/internal/18 §4.2 / docs/internal/23 §2.1.1）──────────
// A 类（计数器/状态）+ B 类（形状/配方）：断点是**训练的可续点**，这些值由
// 断点自带的状态段提供，续训时再显式给 = 把轨迹掰弯（lr 曲线形状、step 网格、
// 精度路径都会跟着变），故一律报错。
// C 类（允许，见下）只留"完全不改变训练"的参数：`--save` / `--save-interval` /
// `--log-interval` / `--max-steps` / `--gpu`（+ 设备）/ `--grad-log` /
// `--checkpoint-every` / `--activation-offload` / `--flush-interval` / `--resume`
// 本身（含数据集路径 = 位置）、以及探针环境变量。
inline constexpr std::string_view kForbiddenResumeFlags[] = {
    "--resume-epoch",
    "--resume-step",
    "--epochs",
    "--lr",
    "--batch-size",
    "--accum-steps",
    "--seq-len",
    "--stride",
    "--optimizer",
    "--weight-decay",
    "--beta1",
    "--beta2",
    "--d-model",
    "--num-heads",
    "--num-layers",
    "--d-ff",
    "--cla-group",
    "--arch-layout",
    "--model",
    "--f16",
    "--t1_58",
    "--precision-param",
    "--precision-compute",
    "--precision-stable",
    "--precision-optimizer",
    "--lr-schedule",
    "--warmup-epochs",
    "--warmup-steps",
    "--min-lr",
    "--lr-per-epoch",
    "--max-norm",
    "--positional-encoding",
    "--activation",
    "--norm",
};

[[nodiscard]] constexpr std::span<const std::string_view> forbidden_resume_flags() noexcept
{ return kForbiddenResumeFlags; }

[[nodiscard]] inline bool is_forbidden_resume_flag(std::string_view arg) noexcept
{
    for (std::string_view f : forbidden_resume_flags())
        if (arg == f) return true;
    return false;
}

// 禁列清单（一行式，报错文案/帮助/审计脚本共用同一口径）
[[nodiscard]] inline std::string forbidden_resume_flags_text()
{
    std::string s;
    for (std::string_view f : forbidden_resume_flags())
    {
        if (!s.empty()) s += " ";
        s += f;
    }
    return s;
}

// ── 精度 × activation offload 组合校验（D4，2026-10-20；#P8 放宽到 f16）──
// slab 现在按激活**自身精度**存储（f32 = 4 B/元素、f16 = 2 B/元素），restore 用
// 同一精度重建张量 ⇒ f16 激活 export/import 后精度不再漂移，故 f16 组合放行
// （宿主内存与 PCIe 流量各减半）。仍拒绝三值（t1_58）与 bf16/f64：Phase 1 不建
// 这些精度的 Tensor。库内 ActivationOffloader 另有同口径 fail-fast，覆盖非 CLI
// 调用方。需要省显存也可用 --checkpoint-every。
//
// **必须在两处校验**：① argparse 结束；② `--resume` 的 adopt_resume_state 之后
// （adopt 会用断点状态段覆盖 cfg.precision，只看解析后的默认值会被绕开 ⇒ 变成
// 运行期才在首个 block 失败）。返回空 = 合法；否则返回用户可见文案，由调用方
// 决定出口（argparse 层 `std::exit`；`run_text_train` 经 `EX_FAIL` 走 `Result`，
// 保持"三模块不终止进程"不变量）。
[[nodiscard]] inline std::optional<std::string>
precision_offload_combo_error(const TrainConfig& cfg)
{
    if (!cfg.activation_offload || !cfg.gpu_enabled) return std::nullopt;
    const auto storable = [](nn::Precision p)
    { return p == nn::Precision::F16 || p == nn::Precision::F32; };
    if (storable(cfg.precision.param) && storable(cfg.precision.compute) &&
        storable(cfg.precision.stable) && storable(cfg.precision.optimizer))
        return std::nullopt;
    return std::string("--activation-offload 仅支持 f16/f32 精度组合（offload slab 只存这两种）：\n"
                       "  三值（--t1_58）与 bf16/f64 激活无法进 slab。\n"
                       "  请改用 --checkpoint-every，或把精度改回 f16/f32。\n");
}

// ══ 取值与解析子例程 ══════════════════════════════════════════════════════
// 各族的解析分支由 `parse_text_train_*_flags` 承载，主函数只做「登记 → 分发 →
// 收尾校验」。族间 flag 名互不重叠，故分发顺序不改变语义；每族返回 true 表示
// 已消费（i 已递增到本次消费的最后一个 argv 索引）。
//
// 取值一律经下面两个 helper：缺值与「未知参数」分开报，免得「--save 后面没跟
// 路径」被说成「未知参数」而误导排错。
//
// 这些子例程是本头的解析内部件，不进模块导出面（对外入口只有
// `parse_text_train_args` 与 `print_text_train_usage`）。

// 取 flag 的取值。缺值即报错退出（不动 i —— 缺值时本就没有可消费的下一个 token）。
[[nodiscard]] inline std::string_view text_train_take_value(int argc, char* argv[], int& i,
                                                            std::string_view flag)
{
    if (i + 1 >= argc)
    {
        std::cerr << "参数 " << flag << " 缺少取值\n使用 --help 查看用法\n";
        std::exit(1);
    }
    return argv[++i];
}

// 数值取值 + 解析。invalid_token = true 时解析失败回显原始 token，否则回显解析器
// 消息（两种文案都在用：前者是早期写法，脚本按文案匹配时不能变）。
template <typename T>
[[nodiscard]] inline T text_train_number(int argc, char* argv[], int& i, std::string_view flag,
                                         bool invalid_token = false)
{
    const std::string_view raw = text_train_take_value(argc, argv, i, flag);
    auto v = exstl::parse_number<T>(raw);
    if (!v)
    {
        std::cerr << "无效 " << flag << ": "
                  << (invalid_token ? std::string(raw) : v.error().message) << "\n";
        std::exit(1);
    }
    return *v;
}

// ── 入口 / 模型文件（保存路径、恢复路径、恢复起点）─────────────────────
inline bool parse_text_train_entry_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--save")
    {
        cfg.save_path = std::string(text_train_take_value(argc, argv, i, arg));
        return true;
    }
    if (arg == "--resume")
    {
        cfg.resume_path = std::string(text_train_take_value(argc, argv, i, arg));
        cfg.load_existing = true;
        return true;
    }
    if (arg == "--resume-epoch")
    {
        const int v = text_train_number<int>(argc, argv, i, arg, /*invalid_token=*/true);
        if (v < 0)
        {
            std::cerr << "无效 --resume-epoch: " << argv[i] << "\n";
            std::exit(1);
        }
        cfg.start_epoch = v;
        return true;
    }
    if (arg == "--resume-step")
    {
        cfg.start_step =
            text_train_number<std::size_t>(argc, argv, i, arg, /*invalid_token=*/true);
        return true;
    }
    return false;
}

// ── 数据 / 批次（batch 与窗口网格）──────────────────────────────────────
inline bool parse_text_train_data_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--batch-size")
    {
        const std::size_t v = text_train_number<std::size_t>(argc, argv, i, arg);
        if (v == 0)
        {
            std::cerr << "--batch-size 必须 >= 1\n";
            std::exit(1);
        }
        cfg.batch_size = v;
        return true;
    }
    if (arg == "--accum-steps")
    {
        const std::size_t v = text_train_number<std::size_t>(argc, argv, i, arg);
        if (v == 0)
        {
            std::cerr << "--accum-steps 必须 >= 1\n";
            std::exit(1);
        }
        cfg.accum_steps = v;
        return true;
    }
    if (arg == "--seq-len")
    {
        cfg.seq_len = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--stride")
    {
        cfg.stride = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    return false;
}

// ── 数据加载（流式后端与预取；docs/internal/39）──────────────────────────
inline bool parse_text_train_loading_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--data-mode")
    {
        const std::string v(text_train_take_value(argc, argv, i, arg));
        if (v == "mapped") cfg.corpus_mode = nn::TextCorpusMode::Mapped;
        else if (v == "materialize") cfg.corpus_mode = nn::TextCorpusMode::Materialized;
        else
        {
            std::cerr << "未知数据加载模式: " << v << "，可选: mapped, materialize\n";
            std::exit(1);
        }
        return true;
    }
    if (arg == "--prefetch-lookahead")
    {
        cfg.prefetch_lookahead = text_train_number<std::size_t>(argc, argv, i, arg);  // 0 = 关
        return true;
    }
    return false;
}

// ── 优化器与超参 ───────────────────────────────────────────────────────
inline bool parse_text_train_optimizer_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--lr")
    {
        cfg.lr = text_train_number<Scalar>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--optimizer")
    {
        cfg.optimizer_name = std::string(text_train_take_value(argc, argv, i, arg));
        // RV-04：校验查表（唯一真源）——不再维护第二份硬编码白名单
        if (nn::find_optimizer(cfg.optimizer_name) == nullptr)
        {
            std::cerr << "未知优化器: " << cfg.optimizer_name
                      << "，可选: " << nn::optimizer_names(", ") << "\n";
            std::exit(1);
        }
        return true;
    }
    if (arg == "--weight-decay")
    {
        cfg.weight_decay = text_train_number<Scalar>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--beta1" || arg == "--beta2")
    {
        // 解析失败与越界共用同一条文案（sgd 家族与 muon 不看这两个值，越界即用户误用）
        const auto v = exstl::parse_number<Scalar>(text_train_take_value(argc, argv, i, arg));
        if (!v || *v <= 0 || *v >= 1)
        {
            std::cerr << arg << " 须在 (0, 1) 区间内\n";
            std::exit(1);
        }
        (arg == "--beta1" ? cfg.beta1 : cfg.beta2) = *v;
        return true;
    }
    if (arg == "--max-norm")
    {
        cfg.max_norm = text_train_number<Scalar>(argc, argv, i, arg);
        return true;
    }
    return false;
}

// ── 模型结构（架构 / 形状 / 位置编码 / 激活 / 归一化）────────────────────
inline bool parse_text_train_model_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--model")
    {
        const auto preset = std::string_view(text_train_take_value(argc, argv, i, arg));
        if (preset != "gpt" && preset != "rapt")
        {
            std::cerr << "未知旧版预设，请使用 --arch-layout\n";
            std::exit(1);
        }
        cfg.legacy_all_rla = preset == "rapt";
        return true;
    }
    if (arg == "--d-model")
    {
        cfg.d_model = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--num-heads")
    {
        cfg.num_heads = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--num-layers")
    {
        cfg.num_layers = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--d-ff")
    {
        cfg.d_ff = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--cla-group")
    {
        cfg.cla_group = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--arch-layout")
    {
        if (i + 1 >= argc)
        {
            std::fprintf(stderr, "--arch-layout 缺少参数\n");
            std::exit(1);
        }
        std::string v = argv[++i];
        // 文件路径形式：读入内容（首尾空白裁剪）；否则当作内联文本
        std::error_code ec;
        if (std::filesystem::is_regular_file(v, ec))
        {
            std::ifstream in(v);
            if (!in)
            {
                std::fprintf(stderr, "无法读取 --arch-layout 文件: %s\n", v.c_str());
                std::exit(1);
            }
            std::string content((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
            const auto b = content.find_first_not_of(" \t\r\n");
            const auto e = content.find_last_not_of(" \t\r\n");
            v = (b == std::string::npos) ? std::string{} : content.substr(b, e - b + 1);
        }
        // 语法校验与规范化（层数校验留到建模型时按 num_layers 做）
        auto parsed = nn::parse_gpt_layout(v);
        if (!parsed)
        {
            std::fprintf(stderr, "--arch-layout 无效: %s\n", parsed.error().message.c_str());
            std::exit(1);
        }
        cfg.arch_layout = nn::format_gpt_layout(*parsed);
        return true;
    }
    if (arg == "--positional-encoding")
    {
        const std::string v(text_train_take_value(argc, argv, i, arg));
        if (v == "learned") cfg.pos_encoding = nn::PosEncodingType::Learned;
        else if (v == "sinusoidal") cfg.pos_encoding = nn::PosEncodingType::Sinusoidal;
        else if (v == "alibi") cfg.pos_encoding = nn::PosEncodingType::ALiBi;
        else if (v == "rope") cfg.pos_encoding = nn::PosEncodingType::RoPE;
        else
        {
            std::cerr << "未知位置编码类型: " << v << "，可选: learned, sinusoidal, alibi, rope\n";
            std::exit(1);
        }
        cfg.pos_encoding_set = true;
        return true;
    }
    if (arg == "--activation")
    {
        const std::string v(text_train_take_value(argc, argv, i, arg));
        if (v == "gelu") cfg.activation = nn::ActivationType::GeLU;
        else if (v == "swiglu") cfg.activation = nn::ActivationType::SwiGLU;
        else if (v == "relu2") cfg.activation = nn::ActivationType::ReLU2;
        else
        {
            std::cerr << "未知激活类型: " << v << "，可选: gelu, swiglu, relu2\n";
            std::exit(1);
        }
        return true;
    }
    if (arg == "--norm")
    {
        const std::string v(text_train_take_value(argc, argv, i, arg));
        if (v == "layernorm") cfg.norm_type = nn::NormType::LayerNorm;
        else if (v == "rmsnorm") cfg.norm_type = nn::NormType::RMSNorm;
        else
        {
            std::cerr << "未知归一化层类型: " << v << "，可选: layernorm, rmsnorm\n";
            std::exit(1);
        }
        return true;
    }
    return false;
}

// ── 精度（预设 + 四槽）──────────────────────────────────────────────────
inline bool parse_text_train_precision_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--f16")
    {
        // 快捷方式：**f16 存储**（param=F16 + compute=F16；stable/optimizer
        // 留 F32）。与 profile_master_weights()（f32 主权重混合）的区别正是
        // param 由 F32 变 F16。stable/optimizer 留 f32 有实测依据（f16 的
        // softmax/loss 链 ~200 步 NaN、Adam 的 m/v f16 下溢发散）：见
        // precision.hpp profile_f16() 注释。
        // 想要四字段全 f16（实验性）：--f16 --precision-stable f16
        //                                  --precision-optimizer f16
        cfg.precision = nn::profile_f16();
        return true;
    }
    if (arg == "--t1_58")
    {
        // 精度预设 t1_58 = **三值权重 + f16 存储**（profile_t1_58()：
        // param=T1_58, compute=F16, stable/optimizer=F32）——就是 --f16 再
        // 把 param 换成 t1_58，故三条命令等价：
        //   --t1_58 / --f16 --precision-param t1_58 / --precision-param t1_58
        //   --precision-compute f16
        // 与 --f16 同理，想要字面四槽全 f16 再追加 --precision-stable f16
        // --precision-optimizer f16（数值上不可用于训练，见 precision.hpp）。
        cfg.precision = nn::profile_t1_58();
        return true;
    }
    if (arg == "--precision-param")
    {
        cfg.precision.param = parse_precision(
            std::string(text_train_take_value(argc, argv, i, arg)), "precision-param",
            /*allow_t1_58=*/true);
        return true;
    }
    if (arg == "--precision-compute")
    {
        cfg.precision.compute = parse_precision(
            std::string(text_train_take_value(argc, argv, i, arg)), "precision-compute");
        return true;
    }
    if (arg == "--precision-stable")
    {
        cfg.precision.stable = parse_precision(
            std::string(text_train_take_value(argc, argv, i, arg)), "precision-stable");
        return true;
    }
    if (arg == "--precision-optimizer")
    {
        cfg.precision.optimizer = parse_precision(
            std::string(text_train_take_value(argc, argv, i, arg)), "precision-optimizer");
        return true;
    }
    return false;
}

// ── 轮数 / 学习率调度 ───────────────────────────────────────────────────
inline bool parse_text_train_schedule_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--epochs")
    {
        cfg.epochs = text_train_number<int>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--lr-schedule")
    {
        cfg.lr_schedule = std::string(text_train_take_value(argc, argv, i, arg));
        if (!nn::is_known_lr_schedule(cfg.lr_schedule))
        {
            std::cerr << "未知 --lr-schedule: " << cfg.lr_schedule
                      << "，可选: " << nn::lr_schedule_names(", ") << "\n";
            std::exit(1);
        }
        return true;
    }
    if (arg == "--warmup-epochs")
    {
        cfg.warmup_epochs = text_train_number<int>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--warmup-steps")
    {
        cfg.warmup_steps = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--min-lr")
    {
        cfg.min_lr = text_train_number<Scalar>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--lr-per-epoch")
    {
        const std::string dims_str(text_train_take_value(argc, argv, i, arg));
        std::stringstream ss(dims_str);
        std::string token;
        while (std::getline(ss, token, ','))
        {
            auto v = exstl::parse_number<Scalar>(token);
            if (!v)
            {
                std::cerr << "无效 --lr-per-epoch 值: " << v.error().message << "\n";
                std::exit(1);
            }
            cfg.lr_per_epoch.push_back(*v);
        }
        return true;
    }
    return false;
}

// ── 运行时 / 日志 / 硬件（含显存优化与断点间隔）──────────────────────────
inline bool parse_text_train_runtime_flags(int argc, char* argv[], int& i, TrainConfig& cfg)
{
    const std::string_view arg = argv[i];
    if (arg == "--log-interval")
    {
        // 0 → 1，避免步进 % 0 除零
        cfg.log_interval =
            std::max<std::size_t>(1, text_train_number<std::size_t>(argc, argv, i, arg));
        return true;
    }
    if (arg == "--save-interval")
    {
        cfg.save_interval = text_train_number<std::size_t>(argc, argv, i, arg);  // 0 = 禁用保存
        return true;
    }
    if (arg == "--max-steps")
    {
        cfg.max_steps = text_train_number<std::size_t>(argc, argv, i, arg);  // 0 = 不限步数
        return true;
    }
    if (auto gpu_dev = nn::cli::parse_gpu_option(argc, argv, i))
    {
        cfg.gpu_enabled = true;
        if (!gpu_dev->empty()) cfg.gpu_device = *gpu_dev;
        return true;
    }
    if (arg == "--grad-log")
    {
        cfg.grad_log = true;
        return true;
    }
    if (arg == "--no-warmup")
    {
        cfg.jit_warmup = false;
        return true;
    }
    if (arg == "--flush-interval")
    {
        cfg.flush_interval = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--checkpoint-every")
    {
        cfg.checkpoint_every = text_train_number<std::size_t>(argc, argv, i, arg);
        return true;
    }
    if (arg == "--activation-offload")
    {
        cfg.activation_offload = true;
        return true;
    }
    return false;
}

inline TrainConfig parse_text_train_args(int argc, char* argv[])  // inline：模块化后消费方无文本包含，需可由 BMI 发射定义（P5）
{
    TrainConfig cfg;
    // 配方默认值继承自 nn::TextTrainConfig；seq_len 的 CLI 默认是 GPT 序列长度，
    // 这里显式对齐一次（库层配方不反向依赖 domain_gpt）。
    cfg.seq_len = nn::GPT_SEQ_LEN;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        // ── A/B 类旗标登记（P1-2 断点续训禁列；按**旗标名**判定、不看值）──
        // 解析层的默认值与用户输入无法区分，故必须在解析期记录"本进程真出现过"
        // 的旗标；续训路径在断点带训练状态段时发现列表非空即报错。
        if (nn::cli::is_forbidden_resume_flag(arg)) cfg.explicit_train_flags.push_back(arg);
        if (arg == "--help" || arg == "-h")
        {
            print_text_train_usage(argv[0]);
            std::exit(0);
        }
        if (parse_text_train_entry_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_data_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_loading_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_optimizer_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_model_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_precision_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_schedule_flags(argc, argv, i, cfg)) continue;
        if (parse_text_train_runtime_flags(argc, argv, i, cfg)) continue;

        // 位置参数只有数据集路径一个；重复给出即报错，不静默丢弃前一个
        if (!arg.starts_with("--"))
        {
            if (!cfg.text_path.empty())
            {
                std::cerr << "重复的位置参数: " << arg << "（数据集已给出 " << cfg.text_path
                          << "）\n使用 --help 查看用法\n";
                std::exit(1);
            }
            cfg.text_path = arg;
            continue;
        }
        std::cerr << "未知参数: " << arg << "\n使用 --help 查看用法\n";
        std::exit(1);
    }

    if (cfg.text_path.empty())
    {
        std::cerr << "请指定数据集文件 (.nndataset)\n使用 --help 查看用法\n";
        std::exit(1);
    }

    // ── 精度 × activation offload 组合校验（D4，2026-10-20）────────────
    // 见 precision_offload_combo_error 的注释；adopt_resume_state 之后需再校验一次。
    if (auto combo_err = precision_offload_combo_error(cfg))
    {
        std::cerr << *combo_err;
        std::exit(1);
    }

    // ── 逐层排布组合校验（fail-fast 前移到命令行层，报错好读）──────────
    if (cfg.legacy_all_rla)
    {
        if (!cfg.arch_layout.empty() || cfg.cla_group > 1)
        {
            std::cerr << "--model rapt 不能与 --arch-layout / --cla-group 同用\n";
            std::exit(1);
        }
        if (cfg.pos_encoding_set && cfg.pos_encoding != nn::PosEncodingType::RoPE)
        {
            std::cerr << "--model rapt 需要 RoPE，不能与显式 --positional-encoding 同用"
                         "（自定义逐层排布请改用 --arch-layout）\n";
            std::exit(1);
        }
        cfg.pos_encoding = nn::PosEncodingType::RoPE;
        cfg.arch_layout = nn::format_gpt_layout(
            std::vector<nn::GptLayerEntry>(cfg.num_layers, {false, 0, nn::AttentionKind::RLA}));
    }
    if (!cfg.arch_layout.empty())
    {
        auto parsed = nn::parse_gpt_layout(cfg.arch_layout);
        if (!parsed)
        {
            std::cerr << "--arch-layout 无效: " << parsed.error().message << "\n";
            std::exit(1);
        }
        if (parsed->size() != cfg.num_layers)
        {
            std::cerr << "--arch-layout 层数（" << parsed->size() << "）必须等于 --num-layers（"
                      << cfg.num_layers << "）\n";
            std::exit(1);
        }
        if (cfg.cla_group > 1)
        {
            std::cerr << "--arch-layout 与 --cla-group 互斥（layout 自带 share 语义）\n";
            std::exit(1);
        }
        const bool any_share =
            std::any_of(parsed->begin(), parsed->end(),
                        [](const nn::GptLayerEntry& e) { return e.share_kv; });
        if (any_share && cfg.checkpoint_every > 0)
        {
            std::cerr << "--arch-layout 含 share 层时不能与 --checkpoint-every 同用"
                         "（共享 K/V 的组长缓存无法随检查点重算顺序重建）\n";
            std::exit(1);
        }
        if (any_share && cfg.activation_offload && cfg.gpu_enabled)
        {
            std::cerr << "--arch-layout share is incompatible with --activation-offload\n";
            std::exit(1);
        }
        cfg.arch_layout = nn::format_gpt_layout(*parsed);
    }
    else if (cfg.cla_group > 1 && cfg.checkpoint_every > 0)
    {
        std::cerr << "--cla-group>1 不能与 --checkpoint-every 同用\n";
        std::exit(1);
    }

    if (cfg.cla_group > 1 && cfg.activation_offload && cfg.gpu_enabled)
    {
        std::cerr << "--cla-group>1 is incompatible with --activation-offload\n";
        std::exit(1);
    }

    return cfg;
}
} // namespace nn::cli
