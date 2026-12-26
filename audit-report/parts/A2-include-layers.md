# 分片 A2：include/ 神经网络层实现（compute_layer_*.hpp）

- 覆盖声明：应审 11 个文件 / 7693 行；实审 11 个文件 / 7693 行；全部逐行通读（长文件分段读到最后一行）。
  （行数 = 工作区当前文件实测行数：attention 1510、bitlinear 677、bundle 468、conv 462、
  embedding 180、feedforward 245、gpt 866、mlp 1114、rapt 1422、softmax 88、transformer 565；
  合计 7693）
- 文件清单核对：应审 11，实审 11，遗漏 0。

## 一、逐文件结论

| 文件 | 行数 | 结论 | 发现（P0/P1/P2/豁免） |
|---|---|---|---|
| include/neuralnet.cpp/compute_layer_softmax.hpp | 88 | 有发现 | 0/0/1/1 |
| include/neuralnet.cpp/compute_layer_embedding.hpp | 180 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/compute_layer_feedforward.hpp | 245 | 有发现 | 0/1/2/0 |
| include/neuralnet.cpp/compute_layer_conv.hpp | 462 | 有发现 | 0/0/2/1 |
| include/neuralnet.cpp/compute_layer_transformer.hpp | 565 | 有发现 | 0/2/5/0 |
| include/neuralnet.cpp/compute_layer_bundle.hpp | 468 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/compute_layer_mlp.hpp | 1114 | 有发现 | 0/0/4/1 |
| include/neuralnet.cpp/compute_layer_bitlinear.hpp | 677 | 逐行审查通过 | 0/0/0/1 |
| include/neuralnet.cpp/compute_layer_attention.hpp | 1510 | 有发现 | 0/1/2/1 |
| include/neuralnet.cpp/compute_layer_gpt.hpp | 866 | 有发现 | 0/0/3/1 |
| include/neuralnet.cpp/compute_layer_rapt.hpp | 1422 | 有发现 | 0/2/5/1 |
| **合计** | **7693** | — | **0/6/24/9** |

> 全区共性（11 个文件全部核对，不再逐条列）：错误处理一律走 `exstl` 的 `EX_*` 宏族
> （`EX_TRY`/`EX_TRY_CHECK`/`EX_TRY_MSG`/`EX_UNWRAP`/`EX_FAIL`/`EX_ASSERT_ALWAYS`/`EX_EXIT`，
> 定义在 `exstl/error_macros.hpp`；AGENTS.md 以 `NN_*` 记载同族语义，代码内实名为 `EX_*`，
> 全部 include/ 层头 1671 处一致使用 `EX_*`，无混用）；0 处 throw/try/catch、0 处 new/delete/
> 裸指针所有权、0 处 `Matrix`/`MatrixT` 或 Matrix 型 I/O 动词（`from_matrix`/`to_matrix`）、
> 0 处 TODO/FIXME/WIP 残留、0 处 `//` 注释行尾反斜杠（铁律 #10）。凡层内辅助数据上桥一律走
> `upload_span`/`download_vector`/`download_span` 宿主桥或 `create_tensor`+`InitSpec`
> （铁律 #12 口径），无一例外。以下只列差异项。

## 二、发现明细

### [P1] include/neuralnet.cpp/compute_layer_transformer.hpp:440-441, 495-518, 538-561 — PatchEmbedding 手写 CPU patch 提取/散射循环，"无对应 op-level 原语"的前提与事实不符
事实：`PatchEmbedding::forward`（:498-518）与 `backward`（:538-561）各有一段 4 层嵌套宿主循环做 patch 像素收集/散射；类注释（:440-441）称"此处用 to_matrix/from_matrix 在 CPU 端完成"，内联注释（:495-497）称"无对应 op-level 原语；此处为 batch 边界的合法 CPU 预处理"。→ 为什么违反：引擎已有 `im2col`/`col2im` 原语覆盖"窗口展开/伴随散射"（同仓 `compute_layer_conv.hpp:191`、`:251` 的 Conv2D/MaxPool2D 即用它做 k×k 窗口，不重叠 patch = `k=patch, stride=patch` 的特例，列序差异用 `rearrange_3d`/`transpose` 一步校正），《通用规范》一.4"禁止手写具体底层算子、必须用引擎/表达式系统编排"；铁律 #12 对宿主桥的豁免限于"**没有**引擎侧生成原语的那类"辅助数据，此处前提不成立。另 :440-441 注释仍写 `to_matrix/from_matrix`（L2+ 禁用 API），与实际实现（`download_vector`/`upload_span` 宿主桥）矛盾，会误导后来者。→ 建议：改用 `im2col`/`col2im`（+ 一次布局重排）重写提取/散射、删 CPU 循环；同步修正类注释。

### [P1] include/neuralnet.cpp/compute_layer_feedforward.hpp:31-35, 62-63, 75-82, 186-200, 219-230 — 激活子层三选一用双布尔 if-else 分派，三个激活对象全部构造/init
事实：`FeedForward` 同时持有 `GeLU gelu_`/`SwiGLU swiglu_`/`ReLU2GLU relu2glu_` 三个具体成员（:31-33），用 `use_swiglu_`/`use_relu2_` 双布尔（:34-35）在 forward（:186-200）与 backward（:219-230）里三路 if-else 分派；`init_impl`（:75-82）、`set_precision_profile`、`set_checkpoint_mode`、`clear_cache`、`activation_cache` 都要对三者逐一转发，未用的两个也照常构造 + init。→ 为什么违反：与同文件线性子层的既有模式自相矛盾——`fc1_`/`fc2_` 已经走 `make_linear_layer` 工厂收敛为单个 `std::unique_ptr<Layer>`（:25-28 注释自述"与 norm1_/sub_norm_ 同一形态"），激活却退回具体类型 + 散落分支（《通用规范》一.3/一.4：可插拔、禁散落 if-else 分派）。→ 建议：加 `make_activation_layer(ActivationType, d_ff)` 工厂返回 `std::unique_ptr<Layer>`（与 `make_linear_layer`（compute_layer_mlp.hpp:1088）/`make_norm_layer`（:1085）同一先例），forward/backward 退化为单路径。

### [P1] include/neuralnet.cpp/compute_layer_transformer.hpp:108, 239, 443；include/neuralnet.cpp/compute_layer_rapt.hpp:52, 866, 1036 — 六个复合层未覆写 param_children()，参数形态协议与基类广播契约落空
事实：`TransformerEncoderLayer`（transformer.hpp:108，持有 self_attn_/norm1_/ff_/norm2_）、`TransformerEncoder`（:239，持有 layers_/ln_f_）、`PatchEmbedding`（:443，持有 projection_）、`ReLULinearAttention`（rapt.hpp:52，持有 w_q_/w_k_/w_v_/w_o_）、`RAPTBlock`（:866，持有 norm1_/attn_/norm2_/ff_）、`RAPTModel`（:1036，持有 blocks_/ln_f_/lm_head_）都覆写了 `parameters()` 汇集子层参数，却**没有**覆写受保护的 `param_children()`；同族对照：GPTBlock（gpt.hpp:96）、GPTModel（gpt.hpp:424）、FeedForward（feedforward.hpp:99）、AttentionBase（attention.hpp:625）、OutputBundleLayer（bundle.hpp:458）均正确覆写。→ 为什么违反：`compute_layer_base.hpp:421-433` 明文契约"复合层覆盖 `param_children()`……顺序 = `parameters()` 里子层参数的出现顺序"，它是参数形态协议（铁律 #14：`export_param`/`import_param` 按下标转发给子层）与基类 `set_training`/`clear_cache`/`set_precision_profile` 默认逐子层广播（base :628-633、:752-757）的共同基础。缺了它：(a) export/import 走叶子 Dense 直取路径——今天只因 ViT/RAPT 明确拒绝 T1_58（全 Dense）而未出错，一旦子层出现特殊 `ParamKind`（如 BitLinear 的打包形态）就会按 Dense 误落盘/误载入；(b) RAPT 三类完全没有 `set_training` 覆写，基类默认广播又因 `param_children()` 为空而落空——`norm_type=BatchNorm` 时 running 统计双态永远收不到开关（mlp.hpp BatchNorm 类注释 :775-776 自己也承认"GPT/RAPT 复合层不转发 set_training"；GPT 侧因 GPTBlock/GPTModel 有 param_children 实际可传播，RAPT 侧是真缺口）。→ 建议：六类各补一行 `param_children()`（顺序对齐各自 `parameters()` 拼接序）；顺手给 RAPTBlock/RAPTModel 补 `set_training` 转发或直接吃基类默认广播。

### [P1] include/neuralnet.cpp/compute_layer_attention.hpp:830-987 — AttentionBase::backward 长 158 行，超 150 行阈值
事实：`AttentionBase::backward` 从 :830 到 :987 共 158 行（含注释），单函数内完成 SubLN/输出投影反向 → 布局变换 → R/X 反向分解 → GQA 折叠 → 三路梯度累加，共 5 个阶段。→ 《通用规范》一.7"函数短小只做一件事"（任务书口径：forward/backward >150 行标 P1）。结构本身是清晰的线性管线，且 :856-948 的 R/X 段已用内层作用域圈出。→ 建议：把 R/X 分解段（:856-948，产出 grad_Q_re/grad_K_re/grad_V_re）抽成 `attention_backward_rx_()` 私有方法，与已抽出的 `recompute_W_`（:1103）同一粒度；不建议硬拆更多层。

### [P1] include/neuralnet.cpp/compute_layer_rapt.hpp:552-767 — ReLULinearAttention::backward 长 216 行，超 150 行阈值
事实：`ReLULinearAttention::backward` 从 :552 到 :767 共 216 行，是本分片最长函数；内含边界向量构建、z-scan、主扫描、gnum/scale/gQ 融合、causal/双向两条 gK/gV 分支、ReLU 反向、RoPE 反向、逐头 RMSNorm 反向、布局还原、三路累加。→ 同上（一.7 + 任务书 >150 行口径）；其中 causal/双向分支（:632-700）与扫描段可分离。→ 建议：至少把"扫描求 gV/gK"（:611-700）与"逐头 RMSNorm 反向编排"（:731-742）抽成私有 helper；forward（:405-537，133 行）在线内。

### [P2] include/neuralnet.cpp/compute_layer_feedforward.hpp:234-243 — 文件尾部孤立的 TransformerEncoderLayer 类头注释（该类不在本文件）
事实：`}` 之前有一整块 "TransformerEncoderLayer — Pre-Norm 编码器层（批量化）" 类头注释，本文件并无该类（真身在 compute_layer_transformer.hpp:99-107，注释逐字相同）。→ 死注释/错位文档块。→ 建议：删除。

### [P2] include/neuralnet.cpp/compute_layer_mlp.hpp:123、compute_layer_conv.hpp:247、compute_layer_transformer.hpp:401-402、compute_layer_attention.hpp:869, 1079、compute_layer_rapt.hpp:804, 820 — 注释把已删除的 AOT scan/dry-run 登记机制当作现役机制描述（陈旧）
事实：Linear::backward "（scan 的 Linear backward dry-run 自动登记该结构）"（mlp.hpp:123）；Conv2D::backward "（scan 的 Conv2D backward dry-run 自动登记）"（conv.hpp:247）；TransformerEncoder::backward "结构经 scan 的 TransformerEncoderLayer dry-run 登记；…scan 的 enc dry-run 覆盖 forward/backward"（transformer.hpp:401-402）；AttentionBase::backward "（结构经 scan 的 CSA/MHA backward dry-run 登记）"（attention.hpp:869）；forward_step "（attention backward 已登记同 key）"（attention.hpp:1079）；RAPT forward_step "（attention backward 已登记同 key）"（:804）、"（scan 手工登记同 key）"（:820）。→ AGENTS.md §7 明载 scan_exprs/dry-run/构建期登记已于 2026-11-08（P3/D4）整体删除，现行路径是"运行期 JIT 按结构 key 现编 + `.nnk` 缓存"（同文件 attention.hpp:56、mlp.hpp:216 等处的新注释已写对，这批漏改）；项目文档规范要求注释只记当前状态。→ 建议：统一改为"结构由运行期 JIT 按 key 现编并缓存"或删句。

### [P2] include/neuralnet.cpp/compute_layer_mlp.hpp:455-459（LayerNorm）与 :621-625（RMSNorm）— grad_gamma 算法注释公式与实现不一致（注释多乘了 γ）
事实：LayerNorm 类头注释写 "gy = grad_out * gamma"、"grad_gamma += Σ_b gy_norm"（gy_norm = gy*normalized），即 dγ = Σ_b grad_out·γ·n；RMSNorm 同样写 "grad_gamma += row_reduce_sum(gy_norm)"。实现（:587-588、:735-736）算的是 `row_reduce_sum(grad_output * normalized_cache_)` = Σ_b grad_out·n。→ 实现正确（out = γ·n + β ⇒ ∂L/∂γ = Σ_b grad_out·n，不含 γ），类头公式错（多乘 γ）；:587/:735 的行内注释"（∂L/∂γ_f = Σ_b gy·n：γ 是 out 的线性因子，导数不含 γ）"沿用 gy 符号又声明不含 γ，措辞自相矛盾。→ 建议：类头公式改为 `grad_gamma += Σ_b grad_out ⊙ normalized`，行内注释统一符号。

### [P2] include/neuralnet.cpp/compute_layer_mlp.hpp:859 — BatchNorm::set_training 不调用基类实现，违背基类注释约定
事实：`void set_training(bool training) override { training_ = training; }`；`compute_layer_base.hpp:628-633` 注释约定"自身需记录开关的层（BatchNorm 等）override 时**先调本函数**再记状态"。→ 当前 BatchNorm 是叶子层（无 param_children），不调基类无行为差异；但违背明文约定，未来持子层时静默漏广播。→ 建议：补 `Layer::set_training(training);`。

### [P2] include/neuralnet.cpp/compute_layer_transformer.hpp:25-97 — PositionalEncoding 未覆写 layer_name()，且与 compute_position_encoding.hpp 的 PositionEncoder 族命名易混
事实：`PositionalEncoding : public Layer` 未覆写 `layer_name()`（基类默认 "Layer"，compute_layer_base.hpp:325），报错/剖析信息里显示 "Layer"；同仓 `compute_position_encoding.hpp` 另有 `PositionEncoder` 族（Learned/Sinusoidal/RoPE/ALiBi/None，注入点策略对象、非 Layer），两名只差后缀、职责不同。→ 诊断退化 + 命名易混（一.7）。→ 建议：补 `layer_name()` 覆写；类注释首行标注与 PositionEncoder 的分工（或改名）。

### [P2] include/neuralnet.cpp/compute_layer_gpt.hpp:123-129、compute_layer_transformer.hpp:172-179、compute_layer_rapt.hpp:946-952 — forward_recompute 把 checkpoint 模式恢复硬编码为 true，不保存前值
事实：三处均 `set_checkpoint_mode(false); auto r = forward(...); set_checkpoint_mode(true); return r;`（gpt.hpp:124/126、transformer.hpp:175/177、rapt.hpp:948/950），而基类默认实现（compute_layer_base.hpp:774-781）是"存 prev → 关 → 重跑 → 恢复 prev"。→ checkpoint_mode_ 本为 false 时被调用会把它置 true（状态漂移）；forward 失败路径同样钉在 true。当前只在检查点场景进入、无实际错值，但偏离契约。对照：BatchNorm::forward_recompute（mlp.hpp:978-988）是正确写法。→ 建议：照基类保存/恢复前值。

### [P2] include/neuralnet.cpp/compute_layer_transformer.hpp:452, 461；include/neuralnet.cpp/compute_layer_rapt.hpp:62, 1049 — 线性子层硬编码 `Linear` 具体类型，未走 make_linear_layer 工厂
事实：`PatchEmbedding` 的 `Linear projection_`（transformer.hpp:452/:461）；`ReLULinearAttention` 的 `Linear w_q_, w_k_, w_v_, w_o_`（rapt.hpp:62）；`RAPTModel` 的 `Linear lm_head_`（rapt.hpp:1049）。同仓 AttentionBase/FeedForward/GPTModel 的线性子层一律 `make_linear_layer(...)` → `std::unique_ptr<Layer>`（mlp.hpp:1088-1102）。→ 今天无功能差异（ViT/RAPT 明确拒绝 T1_58，WeightQuant 恒 None），但硬编码具体类型使量化开关无法接入、与工厂先例不一致（一.3 依赖注入）。→ 建议：改 `make_linear_layer`，或在成员处注释写明"ViT/RAPT 拒绝 T1_58，故固定 Linear"的裁定依据。

### [P2] include/neuralnet.cpp/compute_layer_rapt.hpp:1295-1297 — 手写 Result 错误检查，未用 EX_TRY_MSG 宏族
事实：`auto br = blocks_[idx].backward(grad_x); if (!br) EX_FAIL("RAPTModel::backward: block " + std::to_string(idx) + " failed: " + br.error().message);`。→ 铁律 #1 口径"手写错误检查一律改用宏族"，此处语义 = 传播 + 附加上下文，正是 `EX_TRY_MSG(decl, ctx, expr)` 的形态（宏族三种语义见 exstl/error_macros.hpp:93）。全分片仅此一处手写 `.error()` 检查。→ 建议：改 `EX_TRY_MSG(br, "RAPTModel::backward block " + std::to_string(idx), blocks_[idx].backward(grad_x))`。

### [P2] include/neuralnet.cpp/compute_layer_softmax.hpp:3-10、compute_layer_feedforward.hpp:3-10、compute_layer_conv.hpp:3-10、compute_layer_mlp.hpp:3-10、compute_layer_transformer.hpp:8-15、compute_layer_attention.hpp:8-15、compute_layer_gpt.hpp:10-17、compute_layer_rapt.hpp:10-17 — 拷贝式 include 块含未使用标准头
事实：8 个文件共用同一块 `<algorithm> <cmath> <cstdio> <iostream> <limits> <memory> <random> <vector>` 头清单；实际使用核对：`<cstdio>`/`<iostream>` 在这 8 个文件内零引用（fprintf 只在 compute_layer_base.hpp:42/52）；`<random>` 仅 gpt.hpp:751-755 与 rapt.hpp:1386-1390（generate 播种）用到，其余 6 个文件未用。（对照：embedding.hpp / bitlinear.hpp / bundle.hpp 的 include 是按需清单，干净。）→ 一.7 整洁：无用头拖慢 parse、掩盖真实依赖。→ 建议：逐文件删未用头（保守可只删 cstdio/iostream）。

### [P2] include/neuralnet.cpp/compute_layer_gpt.hpp:262 — 注释成员名笔误 "ls_head_"（应为 lm_head_）
事实："false（默认）：ls_head_ 是独立 Linear —— 既有路径逐位不变。"，成员实名 `lm_head_`（:255）。→ 注释笔误。→ 建议：改名。

### [豁免] include/neuralnet.cpp/compute_layer_softmax.hpp:53-85 — 算法（数值稳定 softmax）只在 Layer 的 dsl::compute 表达式内，引擎只提供 exp/reduce 原语（铁律 #3/#7 授权模式）；output_cache() 供 AttentionBase 复用输出属同族正当协作。
### [豁免] include/neuralnet.cpp/compute_layer_embedding.hpp:70-71, 150, 173-176 — 索引/零行经 upload_span 宿主桥与 create_tensor+InitSpec 建张量（铁律 #12 列明的"无原语辅助数据"），forward/backward 本体 = gather_rows/scatter_add_rows/transpose/insert_rows 原语组合；构造期 EX_ASSERT_ALWAYS 前置校验（:80-83）符合 RV-01 口径。
### [豁免] include/neuralnet.cpp/compute_layer_conv.hpp:29-71, 307-314 — conv_engine 助手与 expand 索引属"形状相关、与数据无关"的索引表（注释自标"宿主桥（17 §3 D11）"）；卷积/池化算法本体 = im2col/col2im/grouped_reduce_max/gather_rows/rearrange_3d + DSL，并列均分梯度用 select+分组归约表达式而非手写内核。
### [豁免] include/neuralnet.cpp/compute_layer_bundle.hpp:52-165, 167-466 — RowBandPacking/OutputBundleLayer：子层恒 unique_ptr<Layer>、param_children()（:458）按端口序转发（铁律 #14 样板）、pack/unpack 只用 insert_rows/slice_rows/try_create_tensor 原语、schema/端口/形状 fail-fast 守卫齐全。
### [豁免] include/neuralnet.cpp/compute_layer_mlp.hpp:84-156, 225-245, 1085-1102 — Linear/ReLU/GeLU/SwiGLU/ReLU2GLU/LayerNorm/RMSNorm/BatchNorm 算法全部拆为 DSL 表达式组合（注释逐层给出原语分解），make_norm_layer/make_linear_layer 工厂是全仓层组装的可插拔先例；nn_dbg_scan 探针走 NN_ENABLE_PROBES 编译门（项目授权）。
### [豁免] include/neuralnet.cpp/compute_layer_bitlinear.hpp:288-333, 435-565, 589-615 — 参数形态协议（铁律 #14）样板：export_param/import_param 按 ParamKind 分派、形态不接受即 fail-fast、packed_only_/inference_only_ 只读守卫；量化全程引擎原语 + DSL（trit_pack_into/matmul_q/_t/quantize_i8/compute_reduce_into），自标"铁律 #12：L2+ 不得把权重读回宿主"（:589-591）；void 函数用 EX_UNWRAP 而非 EX_FAIL（:562-566、:645-649）；forward/backward 约 55/70 行。
### [豁免] include/neuralnet.cpp/compute_layer_attention.hpp:247-333, 436-660 — AttnScoreMask/PositionEncoder 双策略对象 + make_score_mask_()/install_position_encoder() 配置期工厂，热路径零变体分支（一.3 的正面样板）；X 宏 NN_ATTN_MASK_KIND_LIST 单一真源（:52-57）；投影层走 make_linear_layer、SubLN 走 make_norm_layer；fold 构造 make_fold_attn_o 表达式文本只在 Layer（铁律 #3）。
### [豁免] include/neuralnet.cpp/compute_layer_gpt.hpp:25-240, 445-560 — GPTBlock/GPTModel：param_children()（:96、:424）契约完整，tied embedding 的 dW 累加经 dsl::compute_into 原地融合；generate 的 host 侧采样（sample_next_token_）是项目明确授权的 host 路径（AGENTS §12 推理采样条）；token 查表/散射全程引擎原语。
### [豁免] include/neuralnet.cpp/compute_layer_rapt.hpp:120-220, 405-537 — RLA-2 扫描算法 = scan_prefix_outer/scan_suffix_outer/outer_col 引擎原语 + DSL 组合（铁律 #3）；逐头 RMSNorm 的 per-head 循环只发设备原语（P4-2a 设备侧拼装的既有裁定）、边界/索引表经宿主桥（铁律 #12 豁免类）；rms_norm_forward_/backward_ 归约与后处理分两步有明确注释依据（归约融合 shader 不支持归约后后处理）。

## 三、区域小结

整体符合度高：11 个文件 7693 行零 P0——错误处理宏族（EX_*）使用完全一致，无 throw/new/Matrix/穿透引擎内部，算法普遍以"引擎原语 + DSL 表达式"分层书写（softmax/LayerNorm/BitLinear/注意力 fold 是教科书级样板），可插拔性以 AttentionBase 的双策略对象 + make_linear_layer/make_norm_layer 工厂为最佳实践。最重的问题是两类契约性缺口：① transformer/rapt 六个复合层缺 param_children()（铁律 #14 参数形态协议与基类广播的共同基础，今天靠"ViT/RAPT 拒绝 T1_58"侥幸无错）；② PatchEmbedding 手写 CPU patch 循环（引擎已有 im2col/col2im，"无原语"注释失实）。其余为超长函数（AttentionBase::backward 158 行、ReLULinearAttention::backward 216 行）、注释陈旧（AOT/scan 登记残留 7 处、grad_gamma 公式笔误）与整洁类小项。值得推广的优点：策略对象消热路径分支、rparam 承载运行时值不进 key、缓存前置校验 fail-fast（conv/rapt 的 backward 都明确拒绝陈旧缓存而非静默错值）、BitLinear 的参数形态协议实现可作其余层的模板。
