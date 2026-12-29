#pragma once

#include "references.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <deque>
#include <limits>
#include <optional>
#include <thread>

namespace g0
{
// As in TextTrainer, readback slots retain their source until the device is done.
// Dense CE returns its scalar synchronously and does not use the queue.
class LossQueue
{
    struct Pending
    {
        std::size_t slot, units;
        nn::Tensor source;
    };
    nn::ComputeEngine& engine_;
    std::deque<Pending> pending_;
    std::size_t slot_ = 0;
    float latest_ = 0;

    bool harvest()
    {
        if (pending_.empty()) return false;
        auto& p = pending_.front();
        float sum = 0;
        if (!EX_UNWRAP(engine_.poll_scalar_readback(p.slot, sum))) return false;
        latest_ = -sum * (1.f / static_cast<float>(p.units));
        EX_UNWRAP(std::isfinite(latest_));
        pending_.pop_front();
        return true;
    }

public:
    explicit LossQueue(nn::ComputeEngine& engine) : engine_(engine) {}

    void submit(const nn::TrainingStepReport& report, float synchronous)
    {
        if (!report.loss_sum.valid())
        {
            EX_UNWRAP(std::isfinite(synchronous));
            latest_ = synchronous;
            return;
        }
        const auto capacity = engine_.scalar_readback_slots();
        EX_UNWRAP(capacity && report.loss_units);
        while (harvest()) {}
        if (pending_.size() == capacity) drain();
        auto t = EX_UNWRAP(engine_.cast(report.loss_sum, nn::Precision::F32));
        EX_UNWRAP(engine_.submit_scalar_readback(slot_, t));
        pending_.push_back({slot_, report.loss_units, std::move(t)});
        slot_ = (slot_ + 1) % capacity;
    }

    float drain()
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!pending_.empty())
        {
            if (harvest()) continue;
            EX_UNWRAP(std::chrono::steady_clock::now() < deadline, "scalar readback timeout");
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return latest_;
    }
};

class Run
{
    const TrainingCase& fixture_;
    nn::TrainingSession session_;
    std::array<Batch, 2> batches_;
    LossQueue losses_;
    std::optional<nn::TrainingProgram> program_;
    std::optional<nn::UpdateProgram> update_plan_;
    float dense_loss_sum_ = 0;

    static nn::TrainingSession create(const TrainingCase& fixture, nn::ComputeEngine& engine,
                                      bool adamw, bool clip, bool accumulate)
    {
        auto model = EX_UNWRAP(fixture.model(engine));
        initialize(model);
        nn::TrainingConfig config;
        config.optimizer = adamw ? "adamw" : "adam";
        config.weight_decay = adamw ? 0.125f : 0.f;
        config.clip_grad_norm = clip ? 0.01f : 0.f;
        config.grad_accum_steps = accumulate ? 3 : 1;
        return EX_UNWRAP(nn::TrainingSession::create(std::move(model), config));
    }

public:
    Run(const TrainingCase& fixture, nn::ComputeEngine& engine, bool adamw, bool clip,
        bool accumulate)
        : fixture_(fixture), session_(create(fixture, engine, adamw, clip, accumulate)),
          batches_{fixture.batch(false), fixture.batch(true)}, losses_(engine)
    {
    }

    void capture_update(nn::ModelProgram::Scratch scratch)
    {
        const auto& b = batches_[0];
        using Targets = nn::UpdateProgram::Targets;
        const auto targets = b.target.size() ? Targets::Dense : Targets::Sparse;
        const auto& cfg = session_.config();
        unsigned visits = 0;
        nn::UpdateProgram::OptimizerSpec spec{std::nullopt, cfg.clip_grad_norm > 0};
        if (cfg.optimizer == "adamw") spec.adamw_decay = cfg.weight_decay;
        update_plan_.emplace(EX_UNWRAP(nn::UpdateProgram::capture(
            [&](nn::ComputeEngine& e) { ++visits; return fixture_.model(e); },
            b.input.rows(), b.input.cols(), b.docs.size(), targets, cfg.beta1, cfg.beta2, scratch, spec)));
        const auto& memory = update_plan_->model_program().graph().workspace();
        std::printf("workspace peak_bytes=%zu reuses=%zu reused_bytes=%zu "
                    "frame_slots=%zu frame_bytes=%zu\n",
                    memory.peak_live_bytes, memory.reuses, memory.reused_bytes,
                    memory.frame_slots, memory.frame_bytes);
        // Reject an invalid batch before any LR change or gradient write.
        const auto& next = batches_[1];
        auto x = EX_UNWRAP(session_.engine().from_matrix(next.input));
        nn::Tensor y;
        if (next.target.size()) y = EX_UNWRAP(session_.engine().from_matrix(next.target));
        const nn::UpdateProgram::Batch invalid{x, next.docs, {}, {}, y};
        nn::TrainingStepOptions options;
        options.lr = next.lr;
        options.normalization_units = next.units + 1;
        options.force_update = true;
        const auto lr0 = session_.current_lr();
        EX_UNWRAP(!session_.train_program_step(*update_plan_, invalid, std::move(options)));
        EX_UNWRAP(!session_.state().accumulation_dirty && session_.current_lr() == lr0 &&
                  session_.step_count() == 0 && session_.optimizer().state_step() == 0);
        if (!y.valid())
        {
            // An entirely masked update has no denominator. Reject it before
            // touching the session, unlike a masked microbatch inside a group.
            std::vector<float> mask(next.labels.size(), 0.f);
            const nn::UpdateProgram::Batch empty{x, next.docs, next.labels, mask, {}};
            nn::TrainingStepOptions zero;
            zero.lr = next.lr;
            zero.force_update = true;
            EX_UNWRAP(!session_.train_program_step(*update_plan_, empty, zero));
            EX_UNWRAP(!session_.state().accumulation_dirty && session_.current_lr() == lr0 &&
                      session_.step_count() == 0 && session_.state().microsteps_in_update == 0);
        }
        EX_UNWRAP(visits == 1);
        std::puts("captured update");
    }

    // A post-update error must block automatic retry even with a valid plan.
    void check_failed_update()
    {
        const auto& b = batches_[session_.step_count() % 2];
        auto& e = session_.engine();
        auto x = EX_UNWRAP(e.from_matrix(b.input));
        nn::Tensor y;
        if (b.target.size()) y = EX_UNWRAP(e.from_matrix(b.target));
        const nn::UpdateProgram::Batch batch{
            x, b.docs, y.valid() ? std::span<const std::size_t>{} : std::span(b.labels),
            y.valid() ? std::span<const float>{} : std::span(b.mask), y};
        const auto before = session_.step_count();
        unsigned hooks = 0;
        nn::TrainingStepOptions opts;
        opts.normalization_units = b.units;
        opts.force_update = true;
        opts.lr = b.lr;
        opts.after_update = [&]() -> exstl::Result<void>
        {
            ++hooks;
            EX_FAIL("injected post-update hook error");
        };
        EX_UNWRAP(!session_.train_program_step(*update_plan_, batch, opts));
        EX_UNWRAP(session_.state().accumulation_dirty && session_.step_count() == before + 1);
        EX_UNWRAP(!session_.train_program_step(*update_plan_, batch, opts));
        EX_UNWRAP(hooks == 1 && session_.step_count() == before + 1 &&
                  session_.optimizer().state_step() == before + 1);
        EX_UNWRAP(session_.reset_accumulation());
        EX_UNWRAP(!session_.state().accumulation_dirty);
    }

    void capture()
    {
        const auto& b = batches_[0];
        program_.emplace(EX_UNWRAP(nn::TrainingProgram::capture(
            [&](nn::ComputeEngine& e) { return fixture_.model(e); },
            b.input.rows(), b.input.cols(), b.docs.size())));
        const auto& plan = program_->graph();
        auto& model = session_.model();
        auto bad_input = session_.engine().create_tensor(1, 1);
        EX_UNWRAP(!program_->bind(model, bad_input, b.docs));
        fixture_.check_replay(*program_, model, b, batches_[1]);
        EX_UNWRAP(plan.forward_count() > 0 && plan.backward_count() > 0 &&
                  !plan.saved_slots().empty());
        std::printf("captured forward=%zu backward=%zu saved=%zu scatter=%zu\n",
                    plan.forward_count(), plan.backward_count(), plan.saved_slots().size(),
                    plan.scatter_count());
    }

    // Separate markers outside the measured update identify persistent slots.
    // Same-domain import is a read-only alias. No extra transfers or copies.
    void mark_bindings()
    {
        auto& engine = session_.engine();
        auto bind = [&](const char* kind, const nn::Tensor& t)
        {
            nn::prof::Scope scope(kind);
            const auto alias = EX_UNWRAP(engine.import(t, t.precision()));
            EX_UNWRAP(alias.same_storage(t));
        };
        for (auto p : session_.model().parameters())
            bind("bind.p", p.get());
        for (auto g : session_.model().param_gradients())
            bind("bind.grad", g.get());
        std::vector<nn::Tensor> state;
        EX_UNWRAP(session_.optimizer().save_state(state));
        for (std::size_t i = 0; i < state.size(); ++i)
            bind(i % 2 ? "bind.v" : "bind.m", state[i]);
    }

    static std::string step_key(std::size_t index)
    {
        if (index < 2) return index ? "B" : "A";
        return "step" + std::to_string(index + 1);
    }

    void update(References* refs = nullptr)
    {
        const auto& b = batches_[session_.step_count() % 2];
        // Alternate a three-microbatch window with a short forced update.
        // Sparse CE includes a fully masked middle window. Dense CE uses
        // the same column count per microbatch and a distinct target.
        const auto& first = batches_[1];
        if (session_.config().grad_accum_steps == 1 || session_.step_count() % 2)
        {
            micro(b, b.units, true, refs);
            return;
        }
        auto middle = first;
        if (!middle.target.size())
        {
            std::fill(middle.mask.begin(), middle.mask.end(), 0.f);
            middle.units = 0;
        }
        const auto total = first.units + middle.units + b.units;
        micro(first, total, false, refs);
        micro(middle, total, false, refs);
        micro(b, total, true, refs);
    }

    void micro(const Batch& b, std::size_t denominator, bool final, References* refs)
    {
        const auto index = session_.step_count();
        const auto& schedule = batches_[index % 2];
        auto key = step_key(index);
        if (!final) key += session_.state().microsteps_in_update ? "_middle" : "_first";
        auto& engine = session_.engine();
        if (!program_ && !update_plan_) session_.model().set_doc_ids(b.docs);
        auto input = EX_UNWRAP(engine.from_matrix(b.input));
        nn::Tensor target, logits_copy, loss_grad;
        if (b.target.size()) target = EX_UNWRAP(engine.from_matrix(b.target));

        nn::TrainingStepOptions options;
        options.normalization_units = denominator;
        options.force_update = final;
        options.lr = schedule.lr;
        options.clip_grad_norm = session_.config().clip_grad_norm;
        if (refs)
        {
            refs->batch(key, b);
            options.before_update = [&]() -> exstl::Result<bool>
            {
                refs->tensor(key + ".logits", logits_copy);
                refs->tensor(key + ".dlogits", loss_grad);
                refs->gradients(key, session_.model());
                return false;
            };
        }
        float synchronous = std::numeric_limits<float>::quiet_NaN();
        auto loss = [&](nn::ComputeEngine& e, nn::Tensor& logits) -> exstl::Result<nn::TrainingStepOutput>
        {
            if (refs) logits_copy = EX_UNWRAP(e.clone(logits));
            nn::prof::Scope scope("loss");
            EX_TRY(out, fixture_.loss(e, logits, b, target, synchronous));
            if (refs) loss_grad = out->grad;
            return std::move(*out);
        };
        auto step = [&](nn::Model& model, nn::ComputeEngine& e,
                        const nn::Tensor& x) -> exstl::Result<nn::TrainingStepOutput>
        {
            EX_TRY(logits, model.forward(x));
            return loss(e, *logits);
        };
        auto execute = [&]() -> exstl::Result<nn::TrainingStepReport>
        {
            if (update_plan_)
            {
                const bool dense = target.valid();
                const nn::UpdateProgram::Batch slots{input, b.docs,
                    dense ? std::span<const std::size_t>{} : std::span<const std::size_t>(b.labels),
                    dense ? std::span<const float>{} : std::span<const float>(b.mask), target};
                auto observe = [&](const nn::Tensor& tensor, bool gradient)
                {
                    if (!refs) return;
                    if (gradient) loss_grad = tensor;
                    else logits_copy = EX_UNWRAP(engine.clone(tensor));
                };
                return session_.train_program_step(*update_plan_, slots, std::move(options), observe);
            }
            if (program_)
                return session_.train_captured_step(*program_, input, b.docs, std::move(options), loss);
            return session_.train_step(input, std::move(options), step);
        };
        auto report = EX_UNWRAP(execute());
        if (std::isfinite(synchronous) && session_.config().grad_accum_steps > 1)
        {
            dense_loss_sum_ += synchronous * static_cast<float>(b.units);
            if (final)
            {
                synchronous = dense_loss_sum_ * (1.f / static_cast<float>(denominator));
                dense_loss_sum_ = 0;
            }
        }
        if (!final)
        {
            if (refs)
            {
                refs->tensor(key + ".logits", logits_copy);
                refs->tensor(key + ".dlogits", loss_grad);
            }
            EX_UNWRAP(!report.parameters_updated && !report.aborted &&
                      session_.optimizer().state_step() == index && session_.step_count() == index);
            return;
        }
        EX_UNWRAP(report.parameters_updated && !report.aborted &&
                  report.optimizer_step == index + 1);
        EX_UNWRAP(session_.optimizer().state_step() == index + 1 && session_.current_lr() == schedule.lr);
        EX_UNWRAP(engine.release_idle_pool_blocks());
        if (report.loss_sum.valid()) EX_UNWRAP(report.loss_units == denominator);
        losses_.submit(report, synchronous);
    }

    float synchronize()
    {
        const float loss = losses_.drain();
        // The last dense loss precedes backward. A read after the last optimizer
        // submission is the common end fence for both synchronous and async cases.
        const auto params = session_.model().parameters();
        const auto fence = EX_UNWRAP(nn::download_vector(session_.engine(), params.back().get()));
        EX_UNWRAP(!fence.empty() && std::isfinite(fence.front()));
        EX_UNWRAP(loss > 0 && std::isfinite(loss));
        return loss;
    }

    void reference(References& refs, std::size_t steps)
    {
        refs.state("initial", session_);
        for (std::size_t i = 0; i < steps; ++i)
        {
            const auto key = step_key(i);
            update(&refs);
            const float loss = synchronize();
            refs.scalar(key + ".loss", loss);
            refs.state(key, session_);
            std::printf("step %s loss %.9g\n", key.c_str(), loss);
        }
    }

    void trace()
    {
        mark_bindings();
        for (const char* phase : {"update.A", "update.B"})
        {
            {
                nn::prof::Scope marker("update.start");
            }
            {
                nn::prof::Scope scope(phase);
                update();
            }
            // Ensure the profiler reaps the final frame's timestamp queries.
            // Keep this diagnostic drain outside the update markers.
            EX_UNWRAP(session_.engine().begin_batch());
            const float loss = synchronize();
            EX_UNWRAP(session_.engine().end_batch());
            std::printf("%s loss %.9g\n", phase, loss);
        }
    }

    void benchmark()
    {
        using Clock = std::chrono::steady_clock;
        const auto cold = Clock::now();
        update();
        synchronize();
        const double cold_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - cold).count();
        for (int i = 1; i < 20; ++i)
            update();
        synchronize();
        std::array<double, 200> elapsed{};
        std::printf("pool.start %s\n", session_.engine().pool_stats().c_str());
        const auto start = Clock::now();
        for (auto& ms : elapsed)
        {
            const auto t = Clock::now();
            update();
            ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        }
        const auto loss = synchronize();
        const auto wall_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::printf("pool.end %s\n", session_.engine().pool_stats().c_str());
        std::ranges::sort(elapsed);
        const auto units = (batches_[0].units + batches_[1].units) * (elapsed.size() / 2);
        std::printf("bench %.6f %.6f %.6f %.6f %zu %.9g\n", cold_ms, wall_ms,
                    (elapsed[99] + elapsed[100]) / 2, elapsed[189], units, loss);
    }
};
} // namespace g0
