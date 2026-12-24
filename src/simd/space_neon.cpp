#include <arm_neon.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "space_backends.hpp"

namespace rabitqlib::simd {
namespace {
float32x4_t load(const float* p) { return vld1q_f32(p); }
// Reads exactly four bytes; uint8_t values convert exactly to float.
float32x4_t load(const uint8_t* p) {
    uint32_t word;
    std::memcpy(&word, p, sizeof(word));
    const uint16x8_t wide = vmovl_u8(vcreate_u8(word));
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide)));
}

// Four independent float accumulation chains, matching the x86 kernel strategy.
// Operand is float or uint8_t.
template <bool SquaredDistance, typename Operand>
float product(const float* a, const Operand* b, size_t dim) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    float32x4_t s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    auto step = [&](float32x4_t sum, size_t at) {
        const float32x4_t x = vld1q_f32(a + at);
        const float32x4_t y = load(b + at);
        if constexpr (SquaredDistance) {
            const float32x4_t diff = vsubq_f32(x, y);
            return vfmaq_f32(sum, diff, diff);
        } else {
            return vfmaq_f32(sum, x, y);
        }
    };
    size_t i = 0;
    for (; dim - i >= 16; i += 16) {
        s0 = step(s0, i);
        s1 = step(s1, i + 4);
        s2 = step(s2, i + 8);
        s3 = step(s3, i + 12);
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; dim - i >= 4; i += 4) {
        sum = step(sum, i);
    }
    float result = vaddvq_f32(sum);
    for (; i < dim; ++i) {
        if constexpr (SquaredDistance) {
            const float diff = a[i] - static_cast<float>(b[i]);
            result += diff * diff;
        } else {
            result += a[i] * static_cast<float>(b[i]);
        }
    }
    return result;
}
}  // namespace
float euclidean_sqr_neon(const float* a, const float* b, size_t dim) {
    return product<true>(a, b, dim);
}
float euclidean_sqr_fxu8_neon(const float* a, const uint8_t* b, size_t dim) {
    return product<true>(a, b, dim);
}
float dot_product_neon(const float* a, const float* b, size_t dim) {
    return product<false>(a, b, dim);
}
float dot_product_dis_neon(const float* a, const float* b, size_t dim) {
    return 1.0F - dot_product_neon(a, b, dim);
}
float l2norm_sqr_neon(const float* a, size_t dim) { return dot_product_neon(a, a, dim); }
}  // namespace rabitqlib::simd
