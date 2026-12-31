// ── nn.loss — C++ 模块：损失函数 ──────────
// 薄接口模块：GMF 文本包含域头（实体挂全局模块，与 #include 消费方可混链）；
// 导出 = `export namespace nn { … }` 逐符号（D7 命名空间级导出已证伪）。
// ⚠ 嵌套名（nn::cli::X / nn::dsl::X / nn::detail::X）必须**镜像原命名空间**
// 导出——`using nn::cli::X;` 写在 nn 块里会被 clang 扁平引入为 nn::X，原限定
// 路径不可见（实测）。宏不可导出（消费方 include <exstl/error_macros.hpp>）。
module;
#include <neuralnet.cpp/compute_loss.hpp>
#include <neuralnet.cpp/tensor_tape.hpp>
export module nn.loss;
export import nn.core;
export namespace nn {
using nn::CrossEntropyLoss;
using nn::DenominatorRule;
using nn::LossDefinition;
using nn::LossKind;
using nn::LossObjective;
using nn::LossTargets;
using nn::MSELoss;
using nn::NumeratorSign;
using nn::TargetFormat;
using nn::TensorTape;
using nn::cross_entropy_definition;
using nn::cross_entropy_math;
using nn::squared_error_definition;
using nn::squared_error_math;
}
