#pragma once

#include "cases.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <vector>
import nn.opt;

namespace g0
{
// Test-only stream: ASCII "name rows cols" followed by exactly rows*cols little-endian
// float32s. Never serialize addresses or keep a Tensor alive across updates.
class References
{
    nn::ComputeEngine& engine_;
    std::ofstream file_;

public:
    References(nn::ComputeEngine& e, const std::string& path) : engine_(e)
    {
        if (!path.empty())
        {
            EX_UNWRAP(std::endian::native == std::endian::little);
            file_.open(path, std::ios::binary);
            EX_UNWRAP(file_.is_open(), "open reference stream");
        }
    }

    void save(const std::string& key, std::size_t rows, std::size_t cols,
              std::span<const float> data)
    {
        EX_UNWRAP(rows * cols == data.size());
        EX_UNWRAP(std::ranges::all_of(data, [](float x) { return std::isfinite(x); }), key.c_str());
        if (!file_.is_open()) return;
        file_ << key << ' ' << rows << ' ' << cols << '\n';
        file_.write(reinterpret_cast<const char*>(data.data()), data.size_bytes());
        EX_UNWRAP(file_.good(), "writing reference stream");
    }

    void scalar(const std::string& key, float value) { save(key, 1, 1, {&value, 1}); }

    void tensor(const std::string& key, const nn::Tensor& t, bool must_be_zero = false)
    {
        const auto data = EX_UNWRAP(nn::download_vector(engine_, t));
        save(key, t.rows(), t.cols(), data);
        if (must_be_zero)
            EX_UNWRAP(std::ranges::all_of(data, [](float x) { return x == 0; }), key.c_str());
    }

    void batch(const std::string& prefix, const Batch& batch)
    {
        save(prefix + ".input", batch.input.rows(), batch.input.cols(), batch.input.span());
        save(prefix + ".mask", 1, batch.mask.size(), batch.mask);
        const std::vector<float> labels(batch.labels.begin(), batch.labels.end());
        save(prefix + ".labels", 1, labels.size(), labels);
        if (!batch.docs.empty())
        {
            const std::vector<float> docs(batch.docs.begin(), batch.docs.end());
            save(prefix + ".docs", 1, docs.size(), docs);
        }
        scalar(prefix + ".lr", batch.lr);
        scalar(prefix + ".units", static_cast<float>(batch.units));
    }

    void gradients(const std::string& prefix, nn::Model& model)
    {
        std::size_t i = 0;
        for (auto g : model.param_gradients())
            tensor(prefix + ".grad." + std::to_string(i++), g.get());
    }

    void state(const std::string& prefix, nn::TrainingSession& session)
    {
        const auto params = session.model().parameters();
        const auto grads = session.model().param_gradients();
        std::vector<nn::Tensor> moments;
        EX_UNWRAP(session.optimizer().save_state(moments));
        EX_UNWRAP(!params.empty() && moments.size() == params.size() * 2 &&
                  grads.size() == params.size());
        EX_UNWRAP(session.step_count() == session.optimizer().state_step());
        scalar(prefix + ".step", static_cast<float>(session.step_count()));
        for (std::size_t i = 0; i < params.size(); ++i)
        {
            const std::string suffix = "." + std::to_string(i);
            tensor(prefix + ".p" + suffix, params[i].get());
            tensor(prefix + ".m" + suffix, moments[2 * i], session.step_count() == 0);
            tensor(prefix + ".v" + suffix, moments[2 * i + 1], session.step_count() == 0);
            tensor(prefix + ".cleared" + suffix, grads[i].get(), true);
        }
    }

    void finish()
    {
        if (!file_.is_open()) return;
        file_.close();
        EX_UNWRAP(file_.good(), "closing reference stream");
    }
};
} // namespace g0
