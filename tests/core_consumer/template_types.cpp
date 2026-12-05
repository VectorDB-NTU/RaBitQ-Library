// Type sets of the utils templates that the library compiles for fixed types. Built
// as is with the tests, so every accepted type must compile; tests/CMakeLists.txt
// also builds it once per rejected case (RABITQ_TYPE_CASE_<name>), and each of those
// builds must fail with that template's static_assert message.

#include <cstddef>
#include <cstdint>

#include "rabitqlib/core/detail/random_matrix.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"

// The accepted set includes deprecated helpers.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(disable : 4996)
#else
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

using namespace rabitqlib;

void accepted_template_types() {
    float f[64] = {};
    double d[64] = {};
    int signs[64] = {};
    uint8_t u8[64] = {};
    uint16_t u16[64] = {};
    uint32_t u32[64] = {};
    uint64_t u64[1] = {};
    int i32[64] = {};
    float flo = 0;
    float fhi = 0;
    double dlo = 0;
    double dhi = 0;
    (void)euclidean_sqr<float>(f, f, 64);
    (void)euclidean_sqr<double>(d, d, 64);
    (void)dot_product_dis<float>(f, f, 64);
    (void)dot_product_dis<double>(d, d, 64);
    (void)l2norm_sqr<float>(f, 64);
    (void)l2norm_sqr<double>(d, 64);
    (void)dot_product<float>(f, f, 64);
    (void)dot_product<double>(d, d, 64);
    float (*distance)(const float*, const float*, size_t) = euclidean_sqr<float>;
    (void)distance;
    data_range<float>(f, 64, flo, fhi);
    data_range<double>(d, 64, dlo, dhi);
    (void)compute_centroid<float>(f, 1, 64, 1);
    (void)compute_centroid<double>(d, 1, 64, 1);
    pack_binary_to_bytes<uint8_t>(signs, u8, 64);
    pack_binary_to_bytes<uint16_t>(signs, u8, 64);
    pack_binary_to_bytes<uint32_t>(signs, u8, 64);
    pack_binary_to_bytes<uint64_t>(signs, u8, 64);
    pack_binary(signs, u64, 64);
    scalar_impl::scalar_quantize_normal<uint8_t>(u8, f, 64, 0.0F, 1.0F);
    scalar_impl::scalar_quantize_normal<uint16_t>(u16, f, 64, 0.0F, 1.0F);
    scalar_impl::scalar_quantize_normal<uint32_t>(u32, f, 64, 0.0F, 1.0F);
    scalar_quantize<uint32_t, float>(u32, f, 64, 0.0F, 1.0F);
    (void)all_finite(f, 64);
    (void)all_finite<float>(f, 64);
    (void)all_finite<double>(d, 64);
    (void)detail::random_gaussian_matrix<float>(2, 2, 1U);
    (void)detail::random_gaussian_matrix<double>(2, 2);
    vec_rescale<float>(f, 64, 2.0F);
    vec_rescale<double>(d, 64, 2.0);
    (void)normalize_vec<float>(f, f, f, 1.0F, 64);
    (void)normalize_vec<double>(d, d, d, 1.0, 64);
    (void)excode_ipimpl::ip_fxi<float, uint8_t>(f, u8, 64);
    (void)excode_ipimpl::ip_fxi<float, uint16_t>(f, u16, 64);
    (void)excode_ipimpl::ip_fxi<float, uint32_t>(f, u32, 64);
    (void)excode_ipimpl::ip_fxi<float, int>(f, i32, 64);
    (void)excode_ipimpl::ip_fxi<double, uint8_t>(d, u8, 64);
    (void)excode_ipimpl::ip_fxi<double, uint16_t>(d, u16, 64);
    (void)excode_ipimpl::ip_fxi<double, uint32_t>(d, u32, 64);
    (void)excode_ipimpl::ip_fxi<double, int>(d, i32, 64);
}

#if defined(RABITQ_TYPE_CASE_euclidean_sqr)
void rejected() {
    long double v[1] = {};
    (void)euclidean_sqr(v, v, 1);
}
#elif defined(RABITQ_TYPE_CASE_dot_product_dis)
void rejected() {
    int v[1] = {};
    (void)dot_product_dis(v, v, 1);
}
#elif defined(RABITQ_TYPE_CASE_l2norm_sqr)
void rejected() {
    long double v[1] = {};
    (void)l2norm_sqr(v, 1);
}
#elif defined(RABITQ_TYPE_CASE_dot_product)
void rejected() {
    int v[1] = {};
    (void)dot_product(v, v, 1);
}
#elif defined(RABITQ_TYPE_CASE_data_range)
void rejected() {
    long double v[1] = {};
    long double lo = 0;
    long double hi = 0;
    data_range(v, 1, lo, hi);
}
#elif defined(RABITQ_TYPE_CASE_compute_centroid)
void rejected() {
    int v[1] = {};
    (void)compute_centroid(v, 1, 1, 1);
}
#elif defined(RABITQ_TYPE_CASE_vec_rescale)
void rejected() {
    long double v[1] = {};
    vec_rescale(v, 1, 2.0L);
}
#elif defined(RABITQ_TYPE_CASE_normalize_vec)
void rejected() {
    long double v[1] = {};
    (void)normalize_vec(v, v, v, 1.0L, 1);
}
#elif defined(RABITQ_TYPE_CASE_all_finite)
void rejected() {
    long double v[1] = {};
    (void)all_finite(v, 1);
}
#elif defined(RABITQ_TYPE_CASE_random_gaussian_matrix)
void rejected() { (void)detail::random_gaussian_matrix<long double>(1, 1); }
#elif defined(RABITQ_TYPE_CASE_pack_binary_to_bytes)
void rejected() {
    int b[8] = {};
    uint8_t c[1] = {};
    pack_binary_to_bytes<int>(b, c, 8);
}
#elif defined(RABITQ_TYPE_CASE_pack_binary)
void rejected() {
    int b[8] = {};
    int64_t c[1] = {};
    pack_binary(b, c, 8);
}
#elif defined(RABITQ_TYPE_CASE_scalar_quantize_normal)
void rejected() {
    float v[1] = {};
    int c[1] = {};
    scalar_impl::scalar_quantize_normal(c, v, 1, 0.0F, 1.0F);
}
#elif defined(RABITQ_TYPE_CASE_scalar_quantize)
void rejected() {
    float v[1] = {};
    uint64_t c[1] = {};
    scalar_quantize(c, v, 1, 0.0F, 1.0F);
}
#elif defined(RABITQ_TYPE_CASE_ip_fxi_float_type)
void rejected() {
    long double q[1] = {};
    int c[1] = {};
    (void)excode_ipimpl::ip_fxi(q, c, 1);
}
#elif defined(RABITQ_TYPE_CASE_ip_fxi_code_type)
void rejected() {
    float q[1] = {};
    int16_t c[1] = {};
    (void)excode_ipimpl::ip_fxi(q, c, 1);
}
#elif defined(RABITQ_TYPE_CASE_compact_one_bit_code_type)
#include "rabitqlib/core/encoder.hpp"
void rejected() {
    float data[8] = {};
    float code[1] = {};
    float add = 0;
    float rescale = 0;
    float error = 0;
    quant::quantize_compact_one_bit(data, data, 8, code, add, rescale, error);
}
#endif
