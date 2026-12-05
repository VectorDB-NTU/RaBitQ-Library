cmake_minimum_required(VERSION 3.20)
foreach(variable IN ITEMS CXX INCLUDE_DIR WORK_DIR)
    if(NOT ${variable})
        message(FATAL_ERROR "${variable} is required")
    endif()
endforeach()

# The utils templates compiled in the library accept closed type sets. Each rejected
# type must fail with its static_assert message; the control unit compiles every
# accepted type, so a failure below cannot come from a broken header.
file(MAKE_DIRECTORY "${WORK_DIR}")
if(MSVC_STYLE)
    set(flags /nologo /std:c++17 /Zs /EHsc "/D__restrict__=__restrict" "/I${INCLUDE_DIR}")
else()
    set(flags -std=c++17 -fsyntax-only "-I${INCLUDE_DIR}")
endif()

set(prelude [=[
#include <cstddef>
#include <cstdint>
#include <vector>
#include "rabitqlib/core/detail/random_matrix.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/warmup_space.hpp"
using namespace rabitqlib;
]=])

function(compile_case name body)
    set(source "${WORK_DIR}/${name}.cpp")
    file(WRITE "${source}" "${prelude}\nvoid probe() {\n${body}\n}\n")
    execute_process(COMMAND "${CXX}" ${flags} "${source}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    set(case_result "${result}" PARENT_SCOPE)
    set(case_output "${output}${error}" PARENT_SCOPE)
endfunction()

function(expect_rejected name message body)
    compile_case("${name}" "${body}")
    if(case_result EQUAL 0)
        message(FATAL_ERROR "${name}: compiled, expected \"${message}\"")
    endif()
    string(FIND "${case_output}" "${message}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "${name}: failed without \"${message}\":\n${case_output}")
    endif()
endfunction()

compile_case(accepted [=[
    float f[64] = {};
    double d[64] = {};
    int signs[64] = {};
    uint8_t u8[64] = {};
    uint16_t u16[64] = {};
    uint32_t u32[64] = {};
    uint64_t u64[1] = {};
    int i32[64] = {};
    float flo = 0, fhi = 0;
    double dlo = 0, dhi = 0;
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
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(disable : 4996)
#else
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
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
]=])
if(NOT case_result EQUAL 0)
    message(FATAL_ERROR "accepted types failed to compile:\n${case_output}")
endif()

set(float_double "supports only float and double")
expect_rejected(euclidean_sqr "euclidean_sqr ${float_double}"
    "long double v[1] = {}; (void)euclidean_sqr(v, v, 1);")
expect_rejected(dot_product_dis "dot_product_dis ${float_double}"
    "int v[1] = {}; (void)dot_product_dis(v, v, 1);")
expect_rejected(l2norm_sqr "l2norm_sqr ${float_double}"
    "long double v[1] = {}; (void)l2norm_sqr(v, 1);")
expect_rejected(dot_product "dot_product ${float_double}"
    "int v[1] = {}; (void)dot_product(v, v, 1);")
expect_rejected(data_range "data_range ${float_double}"
    "long double v[1] = {}, lo, hi; data_range(v, 1, lo, hi);")
expect_rejected(compute_centroid "compute_centroid ${float_double}"
    "int v[1] = {}; (void)compute_centroid(v, 1, 1, 1);")
expect_rejected(vec_rescale "vec_rescale ${float_double}"
    "long double v[1] = {}; vec_rescale(v, 1, 2.0L);")
expect_rejected(normalize_vec "normalize_vec ${float_double}"
    "long double v[1] = {}; (void)normalize_vec(v, v, v, 1.0L, 1);")
expect_rejected(all_finite "all_finite ${float_double}"
    "long double v[1] = {}; (void)all_finite(v, 1);")
expect_rejected(random_gaussian_matrix "random_gaussian_matrix ${float_double}"
    "(void)detail::random_gaussian_matrix<long double>(1, 1);")
expect_rejected(pack_binary_to_bytes
    "pack_binary_to_bytes supports only uint8_t, uint16_t, uint32_t and uint64_t words"
    "int b[8] = {}; uint8_t c[1]; pack_binary_to_bytes<int>(b, c, 8);")
expect_rejected(pack_binary
    "pack_binary_to_bytes supports only uint8_t, uint16_t, uint32_t and uint64_t words"
    "int b[8] = {}; int64_t c[1]; pack_binary(b, c, 8);")
expect_rejected(scalar_quantize_normal
    "scalar_quantize_normal supports only uint8_t, uint16_t and uint32_t codes"
    "float v[1] = {}; int c[1]; scalar_impl::scalar_quantize_normal(c, v, 1, 0.0F, 1.0F);")
expect_rejected(scalar_quantize
    "scalar_quantize_normal supports only uint8_t, uint16_t and uint32_t codes"
    "float v[1] = {}; uint64_t c[1]; scalar_quantize(c, v, 1, 0.0F, 1.0F);")
expect_rejected(ip_fxi_float_type
    "ip_fxi supports only float or double with uint8_t, uint16_t, uint32_t or int"
    "long double q[1] = {}; int c[1] = {}; (void)excode_ipimpl::ip_fxi(q, c, 1);")
expect_rejected(ip_fxi_code_type
    "ip_fxi supports only float or double with uint8_t, uint16_t, uint32_t or int"
    "float q[1] = {}; int16_t c[1] = {}; (void)excode_ipimpl::ip_fxi(q, c, 1);")
message(STATUS "Utils templates accept their type sets and reject other types")
