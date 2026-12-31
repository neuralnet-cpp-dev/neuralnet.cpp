// ── nn.layer — C++ 模块：层家族 + 位置编码 ──────────
// 薄接口模块：GMF 文本包含域头（实体挂全局模块，与 #include 消费方可混链）；
// 导出 = `export namespace nn { … }` 逐符号（D7 命名空间级导出已证伪）。
// ⚠ 嵌套名（nn::cli::X / nn::dsl::X / nn::detail::X）必须**镜像原命名空间**
// 导出——`using nn::cli::X;` 写在 nn 块里会被 clang 扁平引入为 nn::X，原限定
// 路径不可见（实测）。宏不可导出（消费方 include <exstl/error_macros.hpp>）。
module;
#include <neuralnet.cpp/compute_layer.hpp>
export module nn.layer;
export import nn.core;
export namespace nn {
    using nn::ActivationOffloader;
    using nn::ActivationType;
    using nn::AttentionKind;
    using nn::BatchNorm;
    using nn::BitLinear;
    using nn::CausalSelfAttention;
    using nn::CnnSpec;
    using nn::context_anchor_batch;
    using nn::context_anchor_flags;
    using nn::context_anchor_rows;
    using nn::context_query_rows;
    using nn::ContextDecodePlan;
    using nn::ContextPolicy;
    using nn::Conv2D;
    using nn::CrossAttention;
    using nn::DecoderAttention;
    using nn::Embedding;
    using nn::ExpressionLayer;
    using nn::FeedForward;
    using nn::format_gpt_layout;
    using nn::GeLU;
    using nn::GPTBlock;
    using nn::GptLayerEntry;
    using nn::GPTModel;
    using nn::GptSpec;
    using nn::Layer;
    using nn::LayerNorm;
    using nn::Linear;
    using nn::make_context_decode_plan;
    using nn::make_norm_layer;
    using nn::MaxPool2D;
    using nn::MlpSpec;
    using nn::model_role_name;
    using nn::ModelRegistry;
    using nn::ModelRole;
    using nn::ModelSpec;
    using nn::ModelSpecBase;
    using nn::ModelType;
    using nn::MultiHeadAttention;
    using nn::norm_place_name;
    using nn::NormPlace;
    using nn::NormType;
    using nn::OutputBundleLayer;
    using nn::parse_gpt_layout;
    using nn::PosEncodingType;
    using nn::PrecisionSet;
    using nn::PrecisionSupport;
    using nn::RAPTModel;
    using nn::RaptSpec;
    using nn::ReLU;
    using nn::ReLU2GLU;
    using nn::ReLULinearAttention;
    using nn::RMSNorm;
    using nn::RotaryEmbedding;
    using nn::rounding_precision_set;
    using nn::RowBandPacking;
    using nn::sample_next_token_;
    using nn::SamplingConfig;
    using nn::Softmax;
    using nn::spec_matches;
    using nn::spec_summary;
    using nn::SwiGLU;
    using nn::TransformerEncoderLayer;
    using nn::TransformerSpec;
    using nn::WeightLoadIntent;
    using nn::WeightQuant;
    namespace dsl {
        using nn::dsl::rsqrt;
    }
    namespace expr {
        using nn::expr::AttnMaskKind;
        using nn::expr::make_fold_attn_o;
    }
}
