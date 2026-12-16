#include "rabitqlib/utils/space.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "rabitqlib/utils/bitops.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep (configuration macros)
#include "rabitqlib/utils/tools.hpp"
#include "rabitqlib/utils/warmup_space.hpp"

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
void vec_rescale_impl(T* data, size_t dim, T val) {
    RowMajorArrayMap<T> data_arr(data, 1, static_cast<eigen::Index>(dim));
    data_arr *= val;
}

template <typename T>
T normalize_vec_impl(
    const T* __restrict__ vec, const T* __restrict__ centroid, T* res, T dist2c, size_t dim
) {
    const auto columns = static_cast<eigen::Index>(dim);
    RowMajorArrayMap<T> r(res, 1, columns);
    if (dist2c > 1e-5) {
        ConstRowMajorArrayMap<T> v(vec, 1, columns);
        ConstRowMajorArrayMap<T> c(centroid, 1, columns);
        r = (v - c) * (1 / dist2c);
        return r.sum();
    }
    T value = 1.0 / std::sqrt(static_cast<T>(dim));
    r = value;
    return static_cast<T>(dim) * value;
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

template <typename TF, typename TI>
TF ip_fxi_impl(const TF* __restrict__ vec0, const TI* __restrict__ vec1, size_t dim) {
    ConstVectorMap<TF> v0(vec0, static_cast<eigen::Index>(dim));
    ConstVectorMap<TI> v1(vec1, static_cast<eigen::Index>(dim));
    return v0.dot(v1.template cast<TF>());
}

uint32_t ip_bin_bin_impl(const uint64_t* q, const uint64_t* d, size_t padded_dim) {
    uint64_t ret = 0;
    const size_t words = padded_dim / 64;
    const auto* query = reinterpret_cast<const uint8_t*>(q);
    const auto* data = reinterpret_cast<const uint8_t*>(d);
    for (size_t i = 0; i < words; ++i) {
        ret += bitops::popcount64(
            bitops::load_word(data + i * 8, 8) & bitops::load_word(query + i * 8, 8)
        );
    }
    if (padded_dim % 64 != 0) {
        const size_t bytes = (padded_dim % 64) / 8;
        ret += bitops::popcount64(
            bitops::load_word(data + words * 8, bytes) &
            bitops::load_word(query + words * 8, bytes)
        );
    }
    return ret;
}

}  // namespace

uint64_t load_unaligned_u64(const void* data) {
    uint64_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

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
void vec_rescale<float>(float* data, size_t dim, float val) {
    vec_rescale_impl(data, dim, val);
}

template <>
void vec_rescale<double>(double* data, size_t dim, double val) {
    vec_rescale_impl(data, dim, val);
}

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
float normalize_vec<float>(
    const float* __restrict__ vec,
    const float* __restrict__ centroid,
    float* res,
    float dist2c,
    size_t dim
) {
    return normalize_vec_impl(vec, centroid, res, dist2c, dim);
}

template <>
double normalize_vec<double>(
    const double* __restrict__ vec,
    const double* __restrict__ centroid,
    double* res,
    double dist2c,
    size_t dim
) {
    return normalize_vec_impl(vec, centroid, res, dist2c, dim);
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

namespace excode_ipimpl {
template <>
float ip_fxi<float, uint8_t>(
    const float* __restrict__ vec0, const uint8_t* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
float ip_fxi<float, uint16_t>(
    const float* __restrict__ vec0, const uint16_t* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
float ip_fxi<float, uint32_t>(
    const float* __restrict__ vec0, const uint32_t* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
float ip_fxi<float, int>(
    const float* __restrict__ vec0, const int* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
double ip_fxi<double, uint8_t>(
    const double* __restrict__ vec0, const uint8_t* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
double ip_fxi<double, uint16_t>(
    const double* __restrict__ vec0, const uint16_t* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
double ip_fxi<double, uint32_t>(
    const double* __restrict__ vec0, const uint32_t* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}

template <>
double ip_fxi<double, int>(
    const double* __restrict__ vec0, const int* __restrict__ vec1, size_t dim
) {
    return ip_fxi_impl(vec0, vec1, dim);
}
}  // namespace excode_ipimpl

uint32_t reverse_bits(uint32_t n) {
    n = ((n >> 1) & 0x55555555) | ((n << 1) & 0xaaaaaaaa);
    n = ((n >> 2) & 0x33333333) | ((n << 2) & 0xcccccccc);
    n = ((n >> 4) & 0x0f0f0f0f) | ((n << 4) & 0xf0f0f0f0);
    n = ((n >> 8) & 0x00ff00ff) | ((n << 8) & 0xff00ff00);
    n = ((n >> 16) & 0x0000ffff) | ((n << 16) & 0xffff0000);
    return n;
}

uint64_t reverse_bits_u64(uint64_t n) {
    n = ((n >> 1) & 0x5555555555555555) | ((n << 1) & 0xaaaaaaaaaaaaaaaa);
    n = ((n >> 2) & 0x3333333333333333) | ((n << 2) & 0xcccccccccccccccc);
    n = ((n >> 4) & 0x0f0f0f0f0f0f0f0f) | ((n << 4) & 0xf0f0f0f0f0f0f0f0);
    n = ((n >> 8) & 0x00ff00ff00ff00ff) | ((n << 8) & 0xff00ff00ff00ff00);
    n = ((n >> 16) & 0x0000ffff0000ffff) | ((n << 16) & 0xffff0000ffff0000);
    n = ((n >> 32) & 0x00000000ffffffff) | ((n << 32) & 0xffffffff00000000);
    return n;
}

float mask_ip_x0_q_old(const float* query, const uint64_t* data, size_t padded_dim) {
    return mask_ip_x0_q(query, data, padded_dim);
}

float ip_x0_q(
    const uint64_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    size_t b_query
) {
    return detail::ip_x0_q_impl(data, query, delta, vl, padded_dim, b_query);
}

uint32_t ip_bin_bin(const uint64_t* q, const uint64_t* d, size_t padded_dim) {
    return ip_bin_bin_impl(q, d, padded_dim);
}

uint32_t ip_byte_bin(
    const uint64_t* q, const uint64_t* d, size_t padded_dim, size_t b_query
) {
    uint32_t ret = 0;
    size_t offset = (padded_dim + 63) / 64;
    for (size_t i = 0; i < b_query; ++i) {
        ret += (ip_bin_bin_impl(q, d, padded_dim) << i);
        q += offset;
    }
    return ret;
}

size_t popcount(const uint64_t* __restrict__ d, size_t length) {
    size_t ret = 0;
    const size_t words = length / 64;
    const auto* data = reinterpret_cast<const uint8_t*>(d);
    for (size_t i = 0; i < words; ++i) {
        ret += bitops::popcount64(bitops::load_word(data + i * 8, 8));
    }
    if (length % 64 != 0) {
        ret += bitops::popcount64(bitops::load_word(data + words * 8, (length % 64) / 8));
    }
    return ret;
}

}  // namespace rabitqlib
