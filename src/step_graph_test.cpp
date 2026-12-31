// Document 40, G0. Real TrainingSession path; no replay or model-specific engine hooks.
#include "step_graph/expressions.hpp"
#include "step_graph/run.hpp"
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>

import nn.expr;
import nn.engine;
import nn.layer;
import nn.loss;
import nn.opt;
import nn.model;
import nn.domain;

int main(int argc, char** argv)
{
    bool gpu = false, adamw = false, clip = false, accumulate = false;
    bool captured = false;
    bool full_update = false;
    using Scratch = nn::ModelProgram::Scratch;
    auto scratch = Scratch::Reuse;
    std::size_t steps = 2;
    std::string path;
    std::string_view mode = "reference", selected = "all";
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--gpu") gpu = true;
        else if (arg == "--adamw") adamw = true;
        else if (arg == "--clip") clip = true;
        else if (arg == "--accumulate") accumulate = true;
        else if (arg == "--model-graph") captured = true;
        else if (arg == "--update-graph") full_update = true;
        else if (arg == "--separate-buffers" && scratch == Scratch::Reuse) scratch = Scratch::Separate;
        else if (arg == "--frame-buffers" && scratch == Scratch::Reuse) scratch = Scratch::FrameLocal;
        else if (arg == "--hundred") steps = 100;
        else if (arg == "--trace") mode = "trace";
        else if (arg == "--bench") mode = "bench";
        else if (arg == "--output" && i + 1 < argc) path = argv[++i];
        else if (arg == "--case" && i + 1 < argc) selected = argv[++i];
        else return 2;
    }
    if (scratch != Scratch::Reuse && !full_update) return 2;
    // MSE has no captured update region yet (B01-D2): the update plan captures CE targets.
    if ((captured || full_update) && (selected == "expressions" || selected == "mse")) return 2;
    if ((captured && full_update) || (steps > 2 && (mode != "reference" || path.empty())))
        return 2;
    if (selected != "all" && selected != "gpt" && selected != "mnist" && selected != "mse" &&
        selected != "expressions")
        return 2;
    if (mode != "reference" && (!path.empty() || selected == "all" || selected == "expressions"))
        return 2;
    if (mode == "bench" && nn::prof::enabled()) return 2;
    if (mode == "trace")
    {
#if defined(NN_ENABLE_PROBES) && NN_ENABLE_PROBES
        if (!gpu || !nn::prof::enabled() || exstl::env::str("NN_PROFILE_TRACE").empty() ||
            !exstl::env::flag("NN_STEP_TRACE"))
            return 2;
#else
        return 2;
#endif
    }
    if (!path.empty() && selected == "all") return 2;
    std::shared_ptr<nn::ComputeEngine> engine;
    if (gpu)
    {
#ifdef NN_GPU_ENGINE
        engine = nn::create_gpu_engine("");
#endif
        if (!engine)
        {
            std::fprintf(stderr, "SKIP: Vulkan unavailable\n");
            return 77;
        }
    }
    else engine = nn::create_cpu_engine();
    EX_UNWRAP(engine != nullptr);
    std::printf("device %s\n", engine->describe().text().c_str());
    auto run = [&](std::string_view name, const g0::TrainingCase& fixture)
    {
        if (selected != "all" && selected != name) return;
        g0::Run runner(fixture, *engine, adamw, clip, accumulate);
        if (captured) runner.capture();
        if (full_update) runner.capture_update(scratch);
        if (mode == "trace") runner.trace();
        else if (mode == "bench") runner.benchmark();
        else
        {
            g0::References refs(*engine, path);
            runner.reference(refs, steps);
            refs.finish();
            if (full_update && path.empty()) runner.check_failed_update();
        }
    };
    run("gpt", g0::GptCase{});
    run("mnist", g0::MnistCase{});
    if (!captured && !full_update) run("mse", g0::MseCase{});
    if (!captured && !full_update && (selected == "all" || selected == "expressions"))
    {
        g0::References refs(*engine, path);
        g0::projection(*engine, refs);
        g0::attention(*engine, refs);
        refs.finish();
    }
    if (mode == "trace") nn::prof::dump(stderr);
    return 0;
}
