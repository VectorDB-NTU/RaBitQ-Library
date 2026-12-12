// Type sets of the utils, rabitq_impl, encoder, query and rotator templates that the
// library compiles for fixed types. Built as is and linked into the tests, so every
// accepted type must compile and have a definition in the library; tests/CMakeLists.txt
// also builds it once per rejected case (RABITQ_TYPE_CASE_<name>), and each of those builds
// must fail with that template's static_assert message.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/detail/random_matrix.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/query.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/packed.hpp"
#include "rabitqlib/utils/space.hpp"

// The accepted set includes deprecated helpers.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(disable : 4996)
#else
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

using namespace rabitqlib;

namespace {

template <typename T>
void accepted_data_type() {
    namespace impl = quant::rabitq_impl;
    T v[64] = {};
    int signs[64] = {};
    uint8_t bytes[64 * 2] = {};
    char base[1024] = {};
    char ex[1024] = {};
    T a = 0;
    T b = 0;
    T e = 0;
    impl::one_bit::one_bit_code_with_factor<T>(v, v, 64, signs, a, b, e);
    impl::one_bit::one_bit_compact_code_to_bytes<T, uint8_t>(v, v, 64, bytes, a, b, e);
    impl::one_bit::one_bit_compact_code_to_bytes<T, uint16_t>(v, v, 64, bytes, a, b, e);
    impl::one_bit::one_bit_compact_code_to_bytes<T, uint32_t>(v, v, 64, bytes, a, b, e);
    impl::one_bit::one_bit_compact_code_to_bytes<T, uint64_t>(v, v, 64, bytes, a, b, e);
    (void)impl::ex_bits::best_rescale_factor<T>(v, 64, 2);
    impl::ex_bits::ex_bits_compact_code<T, uint8_t>(v, v, 64, 2, bytes, a, b, e);
    impl::xy_bits::code_factors<T>(v, v, 64, signs, -0.5F, a, b, e);
    impl::xy_bits::split_code_with_factor<T>(v, v, 64, 1, 2, base, ex);
    quant::quantize_compact_one_bit<T>(v, v, 64, base);
    quant::quantize_compact_ex_bits<T>(v, v, 64, 2, ex);
}

template <typename T, typename Word>
void accepted_word_type() {
    T v[64] = {};
    Word words[64 / 8 / sizeof(Word)] = {};
    T a = 0;
    T b = 0;
    T e = 0;
    quant::quantize_compact_one_bit(v, v, 64, words, a, b, e);
    quant::quantize_compact_one_bit(v, 64, words, a, b, e);
    quant::rabitq_impl::one_bit::one_bit_compact_code(v, v, 64, words, a, b, e);
    T add[1] = {};
    T rescale[1] = {};
    T error[1] = {};
    quant::rabitq_impl::one_bit::one_bit_compact_codes<T, Word>(
        v, v, 1, 64, words, add, rescale, error
    );
}

// Each factor accessor is T* or detail::PackedArrayView<T>, in any combination.
template <typename T>
void accepted_factor_accessors() {
    T v[64] = {};
    uint8_t codes[8] = {};
    T rescale[1] = {};
    alignas(T) char add[sizeof(T)] = {};
    alignas(T) char error[sizeof(T)] = {};
    const detail::PackedArrayView<T> add_view(add);
    const detail::PackedArrayView<T> error_view(error);
    quant::rabitq_impl::one_bit::one_bit_compact_codes<T, uint8_t>(
        v, v, 1, 64, codes, add_view, rescale, error_view
    );
    quant::rabitq_impl::one_bit::one_bit_compact_codes<T, uint8_t, true>(
        v, v, 1, 64, codes, rescale, add_view, error_view
    );
}

template <typename T, typename TP>
void accepted_code_type() {
    namespace impl = quant::rabitq_impl;
    T v[64] = {};
    TP code[64] = {};
    T a = 0;
    T b = 0;
    T e = 0;
    (void)impl::ex_bits::quantize_ex<T, TP>(v, code, 64, 2);
    (void)impl::ex_bits::faster_quantize_ex<T, TP>(v, code, 64, 2, 1.0);
    (void)impl::ex_bits::ex_bits_code<T, TP>(v, 64, 2, code);
    impl::ex_bits::ex_bits_code_with_factor<T, TP>(v, v, 64, 2, code, a, b, e);
    impl::total_bits::combined_code<T, TP>(v, 64, 3, code);
    impl::total_bits::rabitq_scalar_impl<T, TP>(v, v, 64, 3, code, a, b);
    impl::total_bits::rabitq_full_impl<T, TP>(v, v, 64, 3, code, a, b, e);
    quant::quantize_full_single<T, TP>(v, 64, 3, code, a, b, e);
    quant::quantize_full_single<T, TP>(v, v, 64, 3, code, a, b, e);
    quant::quantize_scalar<T, TP>(v, 64, 3, code, a, b);
    quant::quantize_scalar<T, TP>(v, v, 64, 3, code, a, b);
    quant::reconstruct_vec<T, TP>(code, a, b, 64, v);
    quant::reconstruct_full_vec<T, TP>(code, v, 64, 3, a, v);
}

}  // namespace

void accepted_rabitq_impl_types() {
    accepted_data_type<float>();
    accepted_data_type<double>();
    accepted_code_type<float, uint8_t>();
    accepted_code_type<float, uint16_t>();
    accepted_code_type<float, uint32_t>();
    accepted_code_type<float, int>();
    accepted_code_type<double, uint8_t>();
    accepted_code_type<double, uint16_t>();
    accepted_code_type<double, uint32_t>();
    accepted_code_type<double, int>();
    accepted_word_type<float, uint8_t>();
    accepted_word_type<float, uint16_t>();
    accepted_word_type<float, uint32_t>();
    accepted_word_type<float, uint64_t>();
    accepted_word_type<double, uint8_t>();
    accepted_word_type<double, uint16_t>();
    accepted_word_type<double, uint32_t>();
    accepted_word_type<double, uint64_t>();
    accepted_factor_accessors<float>();
    accepted_factor_accessors<double>();
}

void accepted_split_single_query() {
    float q[64] = {};
    SplitSingleQuery<float> query(q, 64, 3, quant::RabitqConfig());
    SplitSingleQuery<float> copy(query);
    copy = query;
    SplitSingleQuery<float> moved(std::move(copy));
    moved = std::move(query);
    moved.set_g_add(1.0F, 0.5F);
}

void accepted_rotators() {
    const std::unique_ptr<Rotator<float>> f(
        choose_rotator<float>(64, RotatorType::MatrixRotator, 0, 1)
    );
    const std::unique_ptr<Rotator<double>> d(
        choose_rotator<double>(64, RotatorType::MatrixRotator, 0, 1)
    );
    const rotator_impl::MatrixRotator<float> matrix_f(4, 4, 1);
    const rotator_impl::MatrixRotator<double> matrix_d(4, 4, 1);
    const rotator_impl::MatrixRotator<double> copy(matrix_d);
}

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
void rejected() {
    float data[8] = {};
    float code[1] = {};
    float add = 0;
    float rescale = 0;
    float error = 0;
    quant::quantize_compact_one_bit(data, data, 8, code, add, rescale, error);
}
#elif defined(RABITQ_TYPE_CASE_compact_one_bit_signed_word)
void rejected() {
    float data[64] = {};
    int64_t code[1] = {};
    float add = 0;
    float rescale = 0;
    float error = 0;
    quant::quantize_compact_one_bit(data, data, 64, code, add, rescale, error);
}
#elif defined(RABITQ_TYPE_CASE_compact_one_bit_char_word)
void rejected() {
    float data[64] = {};
    char code[8] = {};
    float add = 0;
    float rescale = 0;
    float error = 0;
    quant::quantize_compact_one_bit(data, 64, code, add, rescale, error);
}
#elif defined(RABITQ_TYPE_CASE_compact_one_bit_data_type)
void rejected() {
    long double data[64] = {};
    char bin[256] = {};
    quant::quantize_compact_one_bit(data, data, 64, bin);
}
#elif defined(RABITQ_TYPE_CASE_compact_ex_bits)
void rejected() {
    long double data[64] = {};
    char ex[512] = {};
    quant::quantize_compact_ex_bits(data, data, 64, 2, ex);
}
#elif defined(RABITQ_TYPE_CASE_compact_codes_code_type)
void rejected() {
    float data[64] = {};
    float codes[2] = {};
    float add[1] = {};
    float rescale[1] = {};
    float error[1] = {};
    quant::rabitq_impl::one_bit::one_bit_compact_codes<float, float>(
        data, data, 1, 64, codes, add, rescale, error
    );
}
#elif defined(RABITQ_TYPE_CASE_compact_codes_signed_word)
void rejected() {
    float data[64] = {};
    int codes[2] = {};
    float add[1] = {};
    float rescale[1] = {};
    float error[1] = {};
    quant::rabitq_impl::one_bit::one_bit_compact_codes<float, int>(
        data, data, 1, 64, codes, add, rescale, error
    );
}
#elif defined(RABITQ_TYPE_CASE_compact_codes_other_u64)
// Of unsigned long and unsigned long long, the one that is not uint64_t on this platform
// (8 bytes on LP64, the 4-byte unsigned long on LLP64): an unsigned type outside the set.
using OtherU64 = std::conditional_t<
    std::is_same_v<uint64_t, unsigned long>,
    unsigned long long,
    unsigned long>;
void rejected() {
    float data[64] = {};
    OtherU64 codes[1] = {};
    float add[1] = {};
    float rescale[1] = {};
    float error[1] = {};
    quant::rabitq_impl::one_bit::one_bit_compact_codes<float, OtherU64>(
        data, data, 1, 64, codes, add, rescale, error
    );
}
#elif defined(RABITQ_TYPE_CASE_compact_codes_data_type)
void rejected() {
    long double data[64] = {};
    uint8_t codes[8] = {};
    long double add[1] = {};
    long double rescale[1] = {};
    long double error[1] = {};
    quant::rabitq_impl::one_bit::one_bit_compact_codes<long double, uint8_t>(
        data, data, 1, 64, codes, add, rescale, error
    );
}
#elif defined(RABITQ_TYPE_CASE_compact_codes_accessor)
#include <vector>
void rejected() {
    float data[64] = {};
    uint8_t codes[8] = {};
    std::vector<float> add(1);
    std::vector<float> rescale(1);
    std::vector<float> error(1);
    quant::rabitq_impl::one_bit::one_bit_compact_codes<float, uint8_t>(
        data, data, 1, 64, codes, add.begin(), rescale.begin(), error.begin()
    );
}
#elif defined(RABITQ_TYPE_CASE_compact_code_char_word)
void rejected() {
    float data[64] = {};
    char codes[8] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::rabitq_impl::one_bit::one_bit_compact_code(data, data, 64, codes, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_compact_code_other_u64)
using OtherU64 = std::conditional_t<
    std::is_same_v<uint64_t, unsigned long>,
    unsigned long long,
    unsigned long>;
void rejected() {
    float data[64] = {};
    OtherU64 codes[1] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::rabitq_impl::one_bit::one_bit_compact_code(data, data, 64, codes, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_quantize_full_single)
void rejected() {
    float v[64] = {};
    uint64_t code[64] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::quantize_full_single(v, 64, 3, code, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_quantize_full_single_centroid)
void rejected() {
    long double v[64] = {};
    uint8_t code[64] = {};
    long double a = 0;
    long double b = 0;
    long double e = 0;
    quant::quantize_full_single(v, v, 64, 3, code, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_quantize_scalar)
void rejected() {
    float v[64] = {};
    int8_t code[64] = {};
    float delta = 0;
    float vl = 0;
    quant::quantize_scalar(v, 64, 3, code, delta, vl);
}
#elif defined(RABITQ_TYPE_CASE_quantize_scalar_centroid)
void rejected() {
    double v[64] = {};
    uint64_t code[64] = {};
    double delta = 0;
    double vl = 0;
    quant::quantize_scalar(v, v, 64, 3, code, delta, vl);
}
#elif defined(RABITQ_TYPE_CASE_reconstruct_vec)
void rejected() {
    float v[64] = {};
    uint64_t code[64] = {};
    quant::reconstruct_vec(code, 1.0F, 0.0F, 64, v);
}
#elif defined(RABITQ_TYPE_CASE_reconstruct_full_vec)
void rejected() {
    long double v[64] = {};
    uint8_t code[64] = {};
    quant::reconstruct_full_vec(code, v, 64, 3, 1.0L, v);
}
#elif defined(RABITQ_TYPE_CASE_split_single_query)
void rejected() {
    double q[64] = {};
    SplitSingleQuery<double> query(q, 64, 3, quant::RabitqConfig());
    (void)query;
}
#elif defined(RABITQ_TYPE_CASE_one_bit_code_with_factor)
void rejected() {
    long double v[64] = {};
    int signs[64] = {};
    long double a = 0;
    long double b = 0;
    long double e = 0;
    quant::rabitq_impl::one_bit::one_bit_code_with_factor(v, v, 64, signs, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_one_bit_compact_code_to_bytes)
void rejected() {
    float v[64] = {};
    uint8_t bytes[8] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::rabitq_impl::one_bit::one_bit_compact_code_to_bytes<float, int>(
        v, v, 64, bytes, a, b, e
    );
}
#elif defined(RABITQ_TYPE_CASE_best_rescale_factor)
void rejected() {
    long double v[64] = {};
    (void)quant::rabitq_impl::ex_bits::best_rescale_factor(v, 64, 2);
}
#elif defined(RABITQ_TYPE_CASE_quantize_ex)
void rejected() {
    float v[64] = {};
    int64_t code[64] = {};
    (void)quant::rabitq_impl::ex_bits::quantize_ex(v, code, 64, 2);
}
#elif defined(RABITQ_TYPE_CASE_faster_quantize_ex)
void rejected() {
    double v[64] = {};
    char code[64] = {};
    (void)quant::rabitq_impl::ex_bits::faster_quantize_ex(v, code, 64, 2, 1.0);
}
#elif defined(RABITQ_TYPE_CASE_ex_bits_code)
void rejected() {
    float v[64] = {};
    int16_t code[64] = {};
    (void)quant::rabitq_impl::ex_bits::ex_bits_code(v, 64, 2, code);
}
#elif defined(RABITQ_TYPE_CASE_ex_bits_code_with_factor)
void rejected() {
    float v[64] = {};
    uint64_t code[64] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::rabitq_impl::ex_bits::ex_bits_code_with_factor(v, v, 64, 2, code, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_ex_bits_compact_code)
void rejected() {
    float v[64] = {};
    uint16_t code[64] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::rabitq_impl::ex_bits::ex_bits_compact_code(v, v, 64, 2, code, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_combined_code)
void rejected() {
    long double v[64] = {};
    uint8_t code[64] = {};
    quant::rabitq_impl::total_bits::combined_code(v, 64, 3, code);
}
#elif defined(RABITQ_TYPE_CASE_rabitq_scalar_impl)
void rejected() {
    double v[64] = {};
    bool code[64] = {};
    double delta = 0;
    double vl = 0;
    quant::rabitq_impl::total_bits::rabitq_scalar_impl(v, v, 64, 1, code, delta, vl);
}
#elif defined(RABITQ_TYPE_CASE_rabitq_full_impl)
void rejected() {
    float v[64] = {};
    unsigned long long code[64] = {};
    float a = 0;
    float b = 0;
    float e = 0;
    quant::rabitq_impl::total_bits::rabitq_full_impl(v, v, 64, 3, code, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_code_factors)
void rejected() {
    long double v[64] = {};
    int code[64] = {};
    long double a = 0;
    long double b = 0;
    long double e = 0;
    quant::rabitq_impl::xy_bits::code_factors(v, v, 64, code, -0.5F, a, b, e);
}
#elif defined(RABITQ_TYPE_CASE_choose_rotator)
void rejected() {
    const std::unique_ptr<Rotator<long double>> rotator(
        choose_rotator<long double>(64, RotatorType::MatrixRotator)
    );
}
#elif defined(RABITQ_TYPE_CASE_matrix_rotator)
void rejected() { const rotator_impl::MatrixRotator<long double> rotator(4, 4, 1); }
#elif defined(RABITQ_TYPE_CASE_split_code_with_factor)
void rejected() {
    long double v[64] = {};
    char base[1024] = {};
    char ex[1024] = {};
    quant::rabitq_impl::xy_bits::split_code_with_factor(v, v, 64, 1, 2, base, ex);
}
#endif
