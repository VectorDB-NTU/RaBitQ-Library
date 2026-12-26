#include "rabitqlib/utils/space.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep (configuration macros)
#include "rabitqlib/utils/tools.hpp"

// Eigen under a namespace of this file's own, as in src/core/rotator.cpp: a consumer that
// compiles Eigen with other ISA flags cannot emit a copy of the expressions below for the
// linker to pick. No header above may include Eigen under its own name.
#ifdef EIGEN_CORE_MODULE_H
#error "space.cpp must include Eigen only under its private namespace"
#endif
#define Eigen rabitqlib_eigen_space
#include "rabitqlib/third/Eigen/Core"
#undef Eigen

// The bodies below were inline in utils/space.hpp before 0.10 and keep their
// arithmetic unchanged.

namespace rabitqlib {
namespace {
namespace eigen = ::rabitqlib_eigen_space;
template <typename T>
using RowMajorArray = eigen::Array<T, eigen::Dynamic, eigen::Dynamic, eigen::RowMajor>;
template <typename T>
using RowMajorArrayMap = eigen::Map<RowMajorArray<T>>;
template <typename T>
using ConstRowMajorArrayMap = eigen::Map<const RowMajorArray<T>>;
template <typename T>
using ConstVectorMap = eigen::Map<const eigen::Matrix<T, eigen::Dynamic, 1>>;

template <typename T>
void scalar_quantize_normal_impl(
    T* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
) {
    if (delta == 0.0F) {
        std::fill_n(result, dim, T{0});
        return;
    }
    float one_over_delta = 1.0F / delta;

    ConstRowMajorArrayMap<float> v0(data, 1, static_cast<eigen::Index>(dim));
    RowMajorArrayMap<T> res(result, 1, static_cast<eigen::Index>(dim));

    // round to nearest integer, then cast to integer
    res = ((v0 - lo) * one_over_delta).round().template cast<T>();
}

template <typename T>
void pack_binary_to_bytes_impl(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
) {
    constexpr size_t kTypeBits = sizeof(T) * 8;

    for (size_t i = 0; i < length; i += kTypeBits) {
        const size_t width = std::min(kTypeBits, length - i);
        T cur = 0;
        for (size_t j = 0; j < width; j += 8) {
            uint8_t byte = 0;
            for (size_t bit = 0; bit < 8; ++bit) {
                byte |= static_cast<uint8_t>(binary_code[i + j + bit] << (7 - bit));
            }
            cur = static_cast<T>((cur << 8) | byte);
        }
        std::memcpy(compact_code, &cur, width / 8);
        compact_code += width / 8;
    }
}

template <typename T>
void data_range_impl(const T* __restrict__ vec0, size_t dim, T& lo, T& hi) {
    ConstRowMajorArrayMap<T> v0(vec0, 1, static_cast<eigen::Index>(dim));
    lo = v0.minCoeff();
    hi = v0.maxCoeff();
}

template <typename T>
std::vector<T> compute_centroid_impl(
    const T* data, size_t num_points, size_t dim, size_t num_threads
) {
    // Workers split the coordinates, not the points, and each sums its contiguous
    // range row by row in point order, so every worker count rounds as one worker
    // does. The ranges start at multiples of 16 coordinates in a 64-byte aligned
    // buffer, so no two workers write the same cache line while summing.
    constexpr size_t kBlock = 16;
    const size_t num_blocks = div_round_up(dim, kBlock);
    std::vector<T, memory::AlignedAllocator<T, 64>> sums(num_blocks * kBlock, 0);
#if RABITQ_USE_OPENMP
    const int thread_count = detail::openmp_team_size(num_threads, num_blocks);
#pragma omp parallel for schedule(static) num_threads(thread_count)
#else
    static_cast<void>(num_threads);
    constexpr int thread_count = 1;
#endif
    for (int worker = 0; worker < thread_count; ++worker) {
        const auto workers = static_cast<size_t>(thread_count);
        const auto index = static_cast<size_t>(worker);
        const size_t begin = std::min(dim, num_blocks * index / workers * kBlock);
        const size_t end = std::min(dim, num_blocks * (index + 1) / workers * kBlock);
        T* range = sums.data() + begin;
        for (size_t i = 0; i < num_points; ++i) {
            const T* cur_data = data + (dim * i) + begin;
            for (size_t k = 0; k < end - begin; ++k) {
                range[k] += cur_data[k];
            }
        }
    }
    std::vector<T> centroid(sums.begin(), sums.begin() + static_cast<std::ptrdiff_t>(dim));
    T inv_num_points = 1 / static_cast<T>(num_points);

    for (size_t i = 0; i < dim; ++i) {
        centroid[i] = centroid[i] * inv_num_points;
    }

    return centroid;
}

}  // namespace

namespace scalar_impl {
template <>
void scalar_quantize_normal<uint8_t>(
    uint8_t* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
) {
    scalar_quantize_normal_impl(result, data, dim, lo, delta);
}

template <>
void scalar_quantize_normal<uint16_t>(
    uint16_t* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
) {
    scalar_quantize_normal_impl(result, data, dim, lo, delta);
}

template <>
void scalar_quantize_normal<uint32_t>(
    uint32_t* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
) {
    scalar_quantize_normal_impl(result, data, dim, lo, delta);
}
}  // namespace scalar_impl

template <>
double euclidean_sqr<double>(
    const double* __restrict__ vec0, const double* __restrict__ vec1, size_t dim
) {
    ConstVectorMap<double> v0(vec0, static_cast<eigen::Index>(dim));
    ConstVectorMap<double> v1(vec1, static_cast<eigen::Index>(dim));
    return (v0 - v1).dot(v0 - v1);
}

template <>
double dot_product_dis<double>(
    const double* __restrict__ vec0, const double* __restrict__ vec1, size_t dim
) {
    ConstVectorMap<double> v0(vec0, static_cast<eigen::Index>(dim));
    ConstVectorMap<double> v1(vec1, static_cast<eigen::Index>(dim));
    return 1 - v0.dot(v1);
}

template <>
double l2norm_sqr<double>(const double* __restrict__ vec0, size_t dim) {
    ConstVectorMap<double> v0(vec0, static_cast<eigen::Index>(dim));
    return v0.dot(v0);
}

template <>
double dot_product<double>(
    const double* __restrict__ vec0, const double* __restrict__ vec1, size_t dim
) {
    ConstVectorMap<double> v0(vec0, static_cast<eigen::Index>(dim));
    ConstVectorMap<double> v1(vec1, static_cast<eigen::Index>(dim));
    return v0.dot(v1);
}

template <>
void pack_binary_to_bytes<uint8_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
) {
    pack_binary_to_bytes_impl<uint8_t>(binary_code, compact_code, length);
}

template <>
void pack_binary_to_bytes<uint16_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
) {
    pack_binary_to_bytes_impl<uint16_t>(binary_code, compact_code, length);
}

template <>
void pack_binary_to_bytes<uint32_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
) {
    pack_binary_to_bytes_impl<uint32_t>(binary_code, compact_code, length);
}

template <>
void pack_binary_to_bytes<uint64_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
) {
    pack_binary_to_bytes_impl<uint64_t>(binary_code, compact_code, length);
}

template <>
void data_range<float>(const float* __restrict__ vec0, size_t dim, float& lo, float& hi) {
    data_range_impl(vec0, dim, lo, hi);
}

template <>
void data_range<double>(
    const double* __restrict__ vec0, size_t dim, double& lo, double& hi
) {
    data_range_impl(vec0, dim, lo, hi);
}

template <>
std::vector<float> compute_centroid<float>(
    const float* data, size_t num_points, size_t dim, size_t num_threads
) {
    return compute_centroid_impl(data, num_points, dim, num_threads);
}

template <>
std::vector<double> compute_centroid<double>(
    const double* data, size_t num_points, size_t dim, size_t num_threads
) {
    return compute_centroid_impl(data, num_points, dim, num_threads);
}

}  // namespace rabitqlib
