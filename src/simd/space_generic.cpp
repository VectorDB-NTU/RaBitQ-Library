#include <array>
#include <cstddef>
#include <cstdint>

#include "space_backends.hpp"

namespace rabitqlib::simd {
namespace {
// Independent float sums limit reduction depth without widening the arithmetic.
// Operand is float or uint8_t; uint8_t values convert exactly to float.
template <bool SquaredDistance, typename Operand>
float product(const float* a, const Operand* b, size_t dim) {
    std::array<float, 16> sums{};
    auto value = [&](size_t at) {
        if constexpr (SquaredDistance) {
            const float diff = a[at] - static_cast<float>(b[at]);
            return diff * diff;
        } else {
            return a[at] * static_cast<float>(b[at]);
        }
    };
    size_t i = 0;
    for (; dim - i >= sums.size(); i += sums.size()) {
        for (size_t lane = 0; lane < sums.size(); ++lane) {
            sums[lane] += value(i + lane);
        }
    }
    for (size_t stride = sums.size() / 2; stride != 0; stride /= 2) {
        for (size_t lane = 0; lane < stride; ++lane) {
            sums[lane] += sums[lane + stride];
        }
    }
    float result = sums[0];
    for (; i < dim; ++i) {
        result += value(i);
    }
    return result;
}
}  // namespace

float euclidean_sqr_generic(const float* a, const float* b, size_t dim) {
    return product<true>(a, b, dim);
}

float euclidean_sqr_fxu8_generic(const float* a, const uint8_t* b, size_t dim) {
    return product<true>(a, b, dim);
}

float dot_product_generic(const float* a, const float* b, size_t dim) {
    return product<false>(a, b, dim);
}

float dot_product_dis_generic(const float* a, const float* b, size_t dim) {
    return 1.0F - dot_product_generic(a, b, dim);
}

float l2norm_sqr_generic(const float* a, size_t dim) {
    return dot_product_generic(a, a, dim);
}

}  // namespace rabitqlib::simd
