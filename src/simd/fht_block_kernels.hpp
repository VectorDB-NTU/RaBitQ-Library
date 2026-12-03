#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace rabitqlib::simd {
namespace {

constexpr size_t kFhtBlockRounds = 3;

// out[i] = in[(i * stride) mod n] with the sign of out[i] flipped where bit i of `flip` is
// set (the next round's sign flip), for n a multiple of 32 and stride < n. Eight
// independent index chains, one per bit of a flip byte: a single chain of dependent
// additions would bound the loop.
inline void stride_gather(
    const float* in, float* out, size_t n, size_t stride, const uint8_t* flip
) {
    constexpr size_t kChains = 8;
    const size_t step = (kChains * stride) % n;
    size_t index[kChains];
    for (size_t chain = 0; chain < kChains; ++chain) {
        index[chain] = (chain * stride) % n;
    }
    for (size_t i = 0; i < n; i += kChains) {
        const uint32_t byte = flip[i / kChains];
        for (size_t chain = 0; chain < kChains; ++chain) {
            uint32_t bits;
            std::memcpy(&bits, in + index[chain], sizeof(bits));
            bits ^= ((byte >> chain) & 1U) << 31;
            std::memcpy(out + i + chain, &bits, sizeof(bits));
            index[chain] += step;
            index[chain] -= index[chain] >= n ? n : 0;
        }
    }
}

template <auto FlipSign, auto Fht, auto Gather = stride_gather>
void fht_block_rotate_impl(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip,
    float* scratch
) {
    std::memmove(rotated_data, data, sizeof(float) * dim);
    std::fill(rotated_data + dim, rotated_data + padded_dim, 0.0F);
    float* current = rotated_data;
    float* next = scratch;
    FlipSign(flip, current, padded_dim);
    for (size_t round = 0; round < kFhtBlockRounds; ++round) {
        size_t offset = 0;
        for (size_t block = size_t{1} << 16; block >= 32; block /= 2) {
            if ((padded_dim & block) != 0) {
                Fht(current + offset, block, 1.0F / std::sqrt(static_cast<float>(block)));
                offset += block;
            }
        }
        if (round + 1 < kFhtBlockRounds) {
            Gather(
                current, next, padded_dim, stride, flip + ((round + 1) * (padded_dim / 8))
            );
            std::swap(current, next);
        }
    }
    // An even number of gathers leaves the result in rotated_data.
    static_assert(kFhtBlockRounds % 2 == 1);
}

}  // namespace
}  // namespace rabitqlib::simd
