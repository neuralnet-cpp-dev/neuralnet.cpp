// SPDX-License-Identifier: MIT
#pragma once
#include "model_container.hpp"
#include "model_program.hpp"
#include "plan_identity.hpp"
#include <limits>
#include <optional>

namespace nn
{
// Fixed-shape, single-output training. Build the shadow with the same
// deterministic architecture factory used to construct the session model.
//
// 计划身份 = **结构摘要**（`plan_identity.hpp`），不是层名 + 形状：录制时取一次，
// 绑定时对 live 模型取一次，逐字段比较。同名同形但数学不同的层（自定义层、
// 不同的声明式前向）会在这里被拒绝，而不是执行别人的计划。
class TrainingProgram
{
    std::shared_ptr<const ModelProgram> program_;
    std::vector<ModelRecorder::Stream> streams_;
    ModelStructure structure_;
    std::size_t doc_count_ = 0;
    std::size_t rows_ = 0, cols_ = 0;

    TrainingProgram() = default;

    // 录制前提（不是身份）：全 f32 且保留训练激活，否则录不出可复现的反向。
    [[nodiscard]] static exstl::Result<void> require_capturable(Model& model)
    {
        for (std::size_t i = 0; i < model.num_layers(); ++i)
        {
            const auto& layer = model.layer_at(i);
            if (!layer.retains_training_activations() ||
                !detail::capture_f32(layer.precision_profile()))
                EX_FAIL("training program: unsupported layer configuration（第 " +
                        std::to_string(i) + " 层 " + layer.layer_name() + "）");
        }
        return {};
    }

public:
    [[nodiscard]] exstl::Result<void> check(Model& model) const
    {
        const ModelStructure live = model_structure(model, rows_, cols_, doc_count_);
        if (structure_.same_as(live)) return {};
        EX_FAIL("training program: architecture mismatch（" +
                describe_structure_mismatch(structure_, live) + "）");
    }

    [[nodiscard]] const ModelStructure& structure() const noexcept { return structure_; }

private:
    friend class UpdateProgram;
    static exstl::Result<TrainingProgram> record_(ModelRecorder& recorder, Model& shadow,
                                                 std::size_t rows, std::size_t cols, std::size_t doc_count)
    {
        if (!rows || !cols || rows > std::numeric_limits<std::size_t>::max() / cols ||
            (doc_count && doc_count != rows * cols))
            EX_FAIL("training program: invalid input or document shape");
        if (!shadow.engine_bound() || &shadow.engine() != &recorder)
            EX_FAIL("training program: use the supplied engine to build a detached model");
        TrainingProgram result;
        result.doc_count_ = doc_count;
        result.rows_ = rows;
        result.cols_ = cols;
        EX_TRY_CHECK(require_capturable(shadow));
        result.structure_ = model_structure(shadow, rows, cols, doc_count);
        std::vector<std::size_t> docs(doc_count);
        shadow.set_doc_ids(docs);
        EX_TRY(x, recorder.try_create_tensor(rows, cols, Precision::F32));
        EX_TRY_CHECK(recorder.begin(*x, shadow.parameters(), shadow.param_gradients()));
        EX_TRY(y, shadow.forward(*x));
        EX_TRY(dy, recorder.split(*y));
        EX_TRY(dx, shadow.backward(*dy));
        EX_TRY(plan, recorder.seal(*dx));
        result.program_ = std::move(*plan);
        for (const auto& stream : recorder.streams())
        {
            if (stream.rows * stream.cols != doc_count)
                EX_FAIL("training program: document shape mismatch");
            result.streams_.push_back(stream);
        }
        return result;
    }


public:
    const ModelProgram& graph() const { return *program_; }

    template <class Factory>
    static exstl::Result<TrainingProgram> capture(Factory&& factory, std::size_t rows,
                                                  std::size_t cols, std::size_t doc_count)
    {
        auto recorder = std::make_shared<ModelRecorder>();
        EX_TRY(shadow, factory(*recorder));
        return record_(*recorder, *shadow, rows, cols, doc_count);
    }

    bool accepts_shape(const Tensor& input, std::size_t doc_count) const noexcept
    {
        return input.rows() == rows_ && input.cols() == cols_ && doc_count == doc_count_;
    }

    exstl::Result<ModelFrame> bind(Model& model, const Tensor& input,
                                   std::span<const std::size_t> docs) const
    {
        EX_TRY_CHECK(check(model));
        if (!accepts_shape(input, docs.size()))
            EX_FAIL("training program: input shape or document count changed");
        if (!model.engine_bound()) EX_FAIL("training program: model has no engine");
        auto& engine = model.engine();
        std::vector<Tensor> bindings{input};
        for (auto param : model.parameters())
            bindings.push_back(param.get());
        for (auto grad : model.param_gradients())
            bindings.push_back(grad.get());
        for (const auto& stream : streams_)
        {
            const auto rows = stream.rows, copies = stream.copies, cols = stream.cols;
            std::vector<Scalar> ids;
            ids.reserve(rows * copies * cols);
            for (std::size_t b = 0; b < rows; ++b)
                for (std::size_t h = 0; h < copies; ++h)
                    for (auto id : docs.subspan(b * cols, cols))
                        ids.push_back(static_cast<Scalar>(id));
            EX_TRY(t, upload_span(engine, 1, ids.size(), Precision::F32, ids));
            bindings.push_back(std::move(*t));
        }
        return ModelFrame::bind(program_, engine, bindings);
    }
};
} // namespace nn
