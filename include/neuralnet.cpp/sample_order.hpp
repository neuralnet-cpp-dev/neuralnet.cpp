#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <utility>

namespace nn
{
// The sampler version is checkpoint ABI. Version 0 denotes a legacy checkpoint
// with no stored sampler. Version 1 uses MT19937-64 seeded by (seed, epoch)
// and an explicit unbiased Fisher-Yates shuffle (no std::shuffle implementation
// dependency). The order and the step cursor can be reconstructed independently.
inline constexpr std::uint64_t TEXT_SAMPLER_VERSION = 1;

inline void reset_sample_order(std::span<std::size_t> order, std::uint64_t seed,
                               std::uint64_t epoch)
{
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::seed_seq seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
                      static_cast<std::uint32_t>(epoch), static_cast<std::uint32_t>(epoch >> 32)};
    std::mt19937_64 rng(seq);
    for (std::size_t n = order.size(); n > 1; --n)
    {
        const auto bound = static_cast<std::uint64_t>(n);
        // Unsigned wrap gives (2^64 mod bound); rejection makes each index equally likely.
        const std::uint64_t threshold = (std::uint64_t{0} - bound) % bound;
        std::uint64_t r;
        do { r = rng(); } while (r < threshold);
        std::swap(order[n - 1], order[static_cast<std::size_t>(r % bound)]);
    }
}
} // namespace nn
