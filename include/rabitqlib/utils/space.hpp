#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "rabitqlib/core/detail/simd/space_dispatch.hpp"
#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/utils/bitops.hpp"
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep (existing includers)
#include "rabitqlib/utils/tools.hpp"
#include "rabitqlib/utils/warmup_space.hpp"

// Functions whose bodies the compiler can vectorize are compiled once, in
// src/utils/space.cpp: a consumer file compiled with other ISA flags would otherwise
// emit its own weak copy, and the linker keeps one copy for every caller. Templates
// accept the listed types through explicit specializations; their primary templates
// only reject other types.

namespace rabitqlib {

[[deprecated("unused by RaBitQ-Library and scheduled for removal; use std::memcpy")]]
uint64_t load_unaligned_u64(const void* data);

namespace scalar_impl {
// Rounds half away from zero. T is uint8_t, uint16_t or uint32_t.
template <typename T>
void scalar_quantize_normal(
    T* __restrict__, const float* __restrict__, size_t, float, float
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "scalar_quantize_normal supports only uint8_t, uint16_t and uint32_t codes"
    );
}

template <>
void scalar_quantize_normal<uint8_t>(
    uint8_t* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
);
template <>
void scalar_quantize_normal<uint16_t>(
    uint16_t* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
);
template <>
void scalar_quantize_normal<uint32_t>(
    uint32_t* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
);

template <typename T>
void scalar_quantize_optimized(
    T* __restrict__ result,
    const float* __restrict__ data,
    size_t dim,
    float lo,
    float delta
) {
    if constexpr (std::is_same_v<T, uint8_t>) {
        simd::scalar_quantize_uint8(result, data, dim, lo, delta);
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        simd::scalar_quantize_uint16(result, data, dim, lo, delta);
    } else {
        scalar_quantize_normal(result, data, dim, lo, delta);
    }
}
}  // namespace scalar_impl

// T is float or double.
template <typename T>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] void vec_rescale(
    T*, size_t, T
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>, "vec_rescale supports only float and double"
    );
}

template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] void
vec_rescale<float>(float* data, size_t dim, float val);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] void
vec_rescale<double>(double* data, size_t dim, double val);

// float32 calls the runtime-selected kernels; double is compiled in the library.
template <typename T>
T euclidean_sqr(const T* __restrict__, const T* __restrict__, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "euclidean_sqr supports only float and double"
    );
    return T{};
}

template <>
inline float euclidean_sqr<float>(
    const float* __restrict__ vec0, const float* __restrict__ vec1, size_t dim
) {
    return simd::euclidean_sqr(vec0, vec1, dim);
}
template <>
double euclidean_sqr<double>(
    const double* __restrict__ vec0, const double* __restrict__ vec1, size_t dim
);

template <typename T>
T dot_product_dis(const T* __restrict__, const T* __restrict__, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "dot_product_dis supports only float and double"
    );
    return T{};
}

template <>
inline float dot_product_dis<float>(
    const float* __restrict__ vec0, const float* __restrict__ vec1, size_t dim
) {
    return simd::dot_product_dis(vec0, vec1, dim);
}
template <>
double dot_product_dis<double>(
    const double* __restrict__ vec0, const double* __restrict__ vec1, size_t dim
);

template <typename T>
T l2norm_sqr(const T* __restrict__, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>, "l2norm_sqr supports only float and double"
    );
    return T{};
}

template <>
inline float l2norm_sqr<float>(const float* __restrict__ vec0, size_t dim) {
    return simd::l2norm_sqr(vec0, dim);
}
template <>
double l2norm_sqr<double>(const double* __restrict__ vec0, size_t dim);

template <typename T>
T dot_product(const T* __restrict__, const T* __restrict__, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>, "dot_product supports only float and double"
    );
    return T{};
}

template <>
inline float dot_product<float>(
    const float* __restrict__ vec0, const float* __restrict__ vec1, size_t dim
) {
    return simd::dot_product(vec0, vec1, dim);
}
template <>
double dot_product<double>(
    const double* __restrict__ vec0, const double* __restrict__ vec1, size_t dim
);

// T is float or double.
template <typename T>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] T normalize_vec(
    const T* __restrict__, const T* __restrict__, T*, T, size_t
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "normalize_vec supports only float and double"
    );
    return T{};
}

template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] float
normalize_vec<float>(
    const float* __restrict__ vec,
    const float* __restrict__ centroid,
    float* res,
    float dist2c,
    size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] double
normalize_vec<double>(
    const double* __restrict__ vec,
    const double* __restrict__ centroid,
    double* res,
    double dist2c,
    size_t dim
);

// Pack 0/1 data into words without requiring the destination byte storage to
// contain aligned, lifetime-started T objects. Length is a multiple of 8; the
// final partial word stores only its used bytes, with the first coordinate at
// its highest used bit. Full words retain their original layout. T is uint8_t,
// uint16_t, uint32_t or uint64_t.
template <typename T>
void pack_binary_to_bytes(const int* __restrict__, uint8_t* __restrict__, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "pack_binary_to_bytes supports only uint8_t, uint16_t, uint32_t and uint64_t words"
    );
}

template <>
void pack_binary_to_bytes<uint8_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
);
template <>
void pack_binary_to_bytes<uint16_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
);
template <>
void pack_binary_to_bytes<uint32_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
);
template <>
void pack_binary_to_bytes<uint64_t>(
    const int* __restrict__ binary_code, uint8_t* __restrict__ compact_code, size_t length
);

// Backward-compatible typed-output overload. The implementation remains
// byte-oriented, so it does not dereference compact_code as T.
template <typename T>
inline void pack_binary(
    const int* __restrict__ binary_code, T* __restrict__ compact_code, size_t length
) {
    pack_binary_to_bytes<T>(binary_code, reinterpret_cast<uint8_t*>(compact_code), length);
}

// T is float or double.
template <typename T>
void data_range(const T* __restrict__, size_t, T&, T&) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>, "data_range supports only float and double"
    );
}

template <>
void data_range<float>(const float* __restrict__ vec0, size_t dim, float& lo, float& hi);
template <>
void data_range<double>(
    const double* __restrict__ vec0, size_t dim, double& lo, double& hi
);

// A constant range (delta == 0) is represented by zero codes.
template <typename T, typename TD>
void scalar_quantize(
    T* __restrict__ result, const TD* __restrict__ vec0, size_t dim, TD lo, TD delta
) {
    static_assert(std::is_integral_v<T>, "T must be an integral type");
    scalar_impl::scalar_quantize_optimized(result, vec0, dim, lo, delta);
}

// T is float or double. Runs on OpenMP threads when the library was built with OpenMP.
template <typename T>
std::vector<T> compute_centroid(const T*, size_t, size_t, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "compute_centroid supports only float and double"
    );
    return {};
}

template <>
std::vector<float> compute_centroid<float>(
    const float* data, size_t num_points, size_t dim, size_t num_threads
);
template <>
std::vector<double> compute_centroid<double>(
    const double* data, size_t num_points, size_t dim, size_t num_threads
);

namespace excode_ipimpl {

// Compatibility names: despite the _avx suffix, these call the runtime-selected
// kernel for their ex_bits (AVX-512, AVX2, NEON or generic), like select_excode_ipfunc.
float ip16_fxu1_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);
float ip64_fxu2_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);
float ip64_fxu3_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);
float ip16_fxu4_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);
float ip64_fxu5_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);
float ip64_fxu6_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);
float ip64_fxu7_avx(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
);

// Inner product between float type and int type vectors. TF is float or double; TI
// is uint8_t, uint16_t, uint32_t or int.
template <typename TF, typename TI>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] TF ip_fxi(
    const TF* __restrict__, const TI* __restrict__, size_t
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<TF, TI>,
        "ip_fxi supports only float or double with uint8_t, uint16_t, uint32_t or int"
    );
    return TF{};
}

template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] float
ip_fxi<float, uint8_t>(
    const float* __restrict__ vec0, const uint8_t* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] float
ip_fxi<float, uint16_t>(
    const float* __restrict__ vec0, const uint16_t* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] float
ip_fxi<float, uint32_t>(
    const float* __restrict__ vec0, const uint32_t* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] float
ip_fxi<float, int>(
    const float* __restrict__ vec0, const int* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] double
ip_fxi<double, uint8_t>(
    const double* __restrict__ vec0, const uint8_t* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] double
ip_fxi<double, uint16_t>(
    const double* __restrict__ vec0, const uint16_t* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] double
ip_fxi<double, uint32_t>(
    const double* __restrict__ vec0, const uint32_t* __restrict__ vec1, size_t dim
);
template <>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] double
ip_fxi<double, int>(
    const double* __restrict__ vec0, const int* __restrict__ vec1, size_t dim
);
}  // namespace excode_ipimpl

using ex_ipfunc = float (*)(const float*, const uint8_t*, size_t);

ex_ipfunc select_excode_ipfunc(size_t ex_bits);

[[deprecated("unused by RaBitQ-Library and scheduled for removal")]]
uint32_t reverse_bits(uint32_t n);

[[deprecated("unused by RaBitQ-Library and scheduled for removal")]]
uint64_t reverse_bits_u64(uint64_t n);

// padded_dim is a multiple of 32. Transposed queries need ceil(padded_dim / 64) * b_query
// uint64_t words, including a zero-extended final partial word in each bit plane.
void new_transpose_bin(
    const uint16_t* query, uint64_t* transposed_query, size_t padded_dim, size_t b_query
);

void new_transpose_bin_512(
    const uint8_t* query, uint64_t* transposed_query, size_t padded_dim, size_t b_query
);

float mask_ip_x0_q(const float* query, const uint8_t* data, size_t padded_dim);
float mask_ip_x0_q(const float* query, const uint64_t* data, size_t padded_dim);

[[deprecated("scheduled for removal; use mask_ip_x0_q")]]
float mask_ip_x0_q_old(const float* query, const uint64_t* data, size_t padded_dim);

[[deprecated("unused by RaBitQ-Library and scheduled for removal")]]
float ip_x0_q(
    const uint64_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    size_t b_query
);

[[deprecated("unused by RaBitQ-Library and scheduled for removal")]]
uint32_t ip_bin_bin(const uint64_t* q, const uint64_t* d, size_t padded_dim);

[[deprecated("unused by RaBitQ-Library and scheduled for removal")]]
uint32_t ip_byte_bin(
    const uint64_t* q, const uint64_t* d, size_t padded_dim, size_t b_query
);

[[deprecated("unused by RaBitQ-Library and scheduled for removal")]]
size_t popcount(const uint64_t* __restrict__ d, size_t length);
}  // namespace rabitqlib
