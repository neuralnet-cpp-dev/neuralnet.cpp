// SPDX-License-Identifier: MIT
#pragma once
#include "training_program.hpp"
#include "compute_optimizer.hpp"
#include "compute_loss.hpp"
#include <cmath>
#include <typeinfo>

namespace nn
{
// One fixed-shape update, separated at existing host callbacks and batch fences.
// The compiled regions own no optimizer, tensors, or per-step coefficients.
class UpdateProgram
{
public:
    enum class Targets { Sparse, Dense };
    struct Batch
    {
        const Tensor& input;
        std::span<const std::size_t> documents;
        std::span<const std::size_t> labels;
        std::span<const Scalar> mask;
        const Tensor& dense;
    };
    struct Frame
    {
        ModelFrame model;
        ModelFrame adam;
        ModelFrame clear;
        std::vector<Tensor> targets;
        std::size_t units;

        static exstl::Result<void> submit(ModelFrame& region, const char* name)
        {
            prof::Scope scope(name);
            EX_TRY(outputs, region.execute());
            if (!outputs->empty()) EX_FAIL("update program: unexpected update output");
            return {};
        }
    };

private:
    using Region = std::shared_ptr<const ModelProgram>;
    TrainingProgram model_;
    Targets kind_;
    Scalar beta1_, beta2_;
    Region loss_, update_, clear_;

    UpdateProgram(TrainingProgram program, Targets targets, Scalar beta1, Scalar beta2)
        : model_(std::move(program)), kind_(targets), beta1_(beta1), beta2_(beta2) {}

    exstl::Result<Region> record_loss_() const
    {
        auto rec = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        const auto [classes, count] = model_.graph().output_shape();
        if (kind_ == Targets::Sparse && classes > (std::size_t{1} << 24))
            EX_FAIL("update program: vocabulary exceeds FP32 label range");
        EX_TRY(y, rec->try_create_tensor(classes, count, Precision::F32));
        CrossEntropyLoss ce;
        if (kind_ == Targets::Sparse)
        {
            EX_TRY(ids, rec->try_create_tensor(1, count, Precision::F32));
            EX_TRY(mask, rec->try_create_tensor(1, count, Precision::F32));
            const Tensor inputs[]{*ids, *mask};
            EX_TRY_CHECK(rec->begin_kernel(inputs, {&*y, 1}, 1));
            EX_TRY(sum, ce.sparse_log_sum_(*rec, *y, *ids, *mask, rec->argument(0), &*y));
            EX_TRY(grad, ce.backward());
            const Tensor outputs[]{*sum, *grad};
            return rec->seal_kernel(outputs);
        }
        EX_TRY(target, rec->try_create_tensor(classes, count, Precision::F32));
        const Tensor inputs[]{*target, *y};
        EX_TRY_CHECK(rec->begin_kernel(inputs, {}, 0));
        EX_TRY(sum, ce.dense_log_sum_(*rec, *y, *target));
        EX_TRY(grad, ce.backward());
        const Tensor outputs[]{*sum, *grad};
        return rec->seal_kernel(outputs);
    }

    exstl::Result<void> record_optimizer_(Model& shadow)
    {
        // Reuse only FP32 shape witnesses from the model visit. A fresh
        // recorder gives Adam its own region and independent slot namespace.
        auto rec = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        auto& engine = *rec;
        auto params = shadow.parameters();
        auto grads = shadow.param_gradients();
        Adam detached(engine, params, grads, 0, beta1_, beta2_);
        std::vector<Tensor> sources, destinations;
        for (auto g : grads) sources.push_back(g.get());
        for (auto p : params) destinations.push_back(p.get());
        EX_TRY_CHECK(detached.save_state(destinations));
        EX_TRY_CHECK(rec->begin_kernel(sources, destinations, 3));
        EX_TRY_CHECK(detached.emit_update_(rec->argument(0), rec->argument(1), rec->argument(2)));
        EX_TRY(plan, rec->seal_kernel({}));
        update_ = std::move(*plan);

        auto zero = std::make_shared<ModelRecorder>(model_.graph().scratch_policy());
        std::vector<Tensor> slots;
        for (const auto& g : sources)
        {
            EX_TRY(x, zero->try_create_tensor(g.rows(), g.cols(), Precision::F32));
            slots.push_back(std::move(*x));
        }
        EX_TRY_CHECK(zero->begin_kernel({}, slots, 0));
        for (auto& g : slots) EX_TRY_CHECK(zero->zero(g));
        EX_TRY(clear, zero->seal_kernel({}));
        clear_ = std::move(*clear);
        return {};
    }

public:
    const TrainingProgram& model_program() const noexcept { return model_; }
    bool accepts_text_batch(const Tensor& input, std::size_t docs, std::size_t vocab) const
    {
        return kind_ == Targets::Sparse && model_.accepts_shape(input, docs) &&
               model_.graph().output_shape().first == vocab;
    }

    template <class Factory>
    static exstl::Result<UpdateProgram> capture(Factory&& factory, std::size_t rows,
        std::size_t cols, std::size_t doc_count, Targets targets,
        Scalar beta1 = 0.9f, Scalar beta2 = 0.999f,
        ModelProgram::Scratch scratch = ModelProgram::Scratch::Reuse)
    {
        auto rec = std::make_shared<ModelRecorder>(scratch);
        EX_TRY(shadow, factory(*rec));
        EX_TRY(program, TrainingProgram::record_(*rec, *shadow, rows, cols, doc_count));
        UpdateProgram result(std::move(*program), targets, beta1, beta2);
        EX_TRY(ce, result.record_loss_());
        result.loss_ = std::move(*ce);
        EX_TRY_CHECK(result.record_optimizer_(*shadow));
        return result;
    }

    exstl::Result<Frame> bind(Model& model, Optimizer& optimizer, const Batch& batch, Scalar lr,
                              std::size_t normalization_units) const
    {
        if (!model.engine_bound()) EX_FAIL("update program: model has no engine");
        auto* adam = dynamic_cast<Adam*>(&optimizer);
        if (!adam || typeid(optimizer) != typeid(Adam) || adam->beta1_ != beta1_ ||
            adam->beta2_ != beta2_ || adam->eps_ != Scalar{1e-8} || !std::isfinite(lr))
            EX_FAIL("update program: incompatible optimizer");
        const auto [classes, count] = model_.graph().output_shape();
        EX_TRY(frame, model_.bind(model, batch.input, batch.documents));
        auto& e = model.engine();
        std::vector<Tensor> targets;
        std::size_t units = count;
        if (kind_ == Targets::Sparse)
        {
            if (batch.labels.size() != count || batch.dense.valid())
                EX_FAIL("update program: sparse target shape mismatch");
            EX_TRY(t, CrossEntropyLoss::prepare_sparse_(e, batch.labels, batch.mask, classes));
            targets = {t->labels, t->mask};
            units = t->units;
        }
        else
        {
            if (!batch.labels.empty() || !batch.mask.empty() || !batch.dense.valid() ||
                batch.dense.rows() != classes || batch.dense.cols() != count ||
                batch.dense.precision() != Precision::F32 || batch.dense.device() != e.device())
                EX_FAIL("update program: dense target mismatch");
            targets.push_back(batch.dense);
        }
        if (!units || units != normalization_units)
            EX_FAIL("update program: expected one nonempty normalized microbatch");

        std::vector<Tensor> gradients;
        for (auto g : model.param_gradients()) gradients.push_back(g.get());
        EX_TRY(clear, ModelFrame::bind(clear_, e, gradients));
        for (auto p : model.parameters()) gradients.push_back(p.get());
        EX_TRY_CHECK(optimizer.save_state(gradients));
        if (adam->state_step() >= std::numeric_limits<std::size_t>::max())
            EX_FAIL("update program: Adam step overflow");
        const auto [first, second] = adam->bias_correction_(adam->state_step() + 1);
        const Scalar args[]{lr, first, second};
        EX_TRY(update, ModelFrame::bind(update_, e, gradients, args));
        return Frame{std::move(*frame), std::move(*update), std::move(*clear),
                     std::move(targets), units};
    }

    // A negative sum of log probabilities is returned on device. The session
    // owns the denominator and the existing deferred scalar readback queue.
    exstl::Result<std::pair<Tensor, Tensor>> loss(ComputeEngine& e, Frame& frame, Tensor& logits) const
    {
        NN_PROF_SCOPE("program.loss");
        frame.targets.push_back(logits);
        const Scalar inv[]{Scalar{1} / static_cast<Scalar>(frame.units)};
        const auto args = kind_ == Targets::Sparse ? std::span<const Scalar>(inv)
                                                   : std::span<const Scalar>{};
        EX_TRY(ce, ModelFrame::bind(loss_, e, frame.targets, args));
        EX_TRY(outputs, ce->execute());
        return std::pair{std::move((*outputs)[0]), std::move((*outputs)[1])};
    }
};
} // namespace nn
