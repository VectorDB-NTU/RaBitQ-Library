#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/pack_excode.hpp"  // IWYU pragma: export (ex_bits packing)
#include "rabitqlib/core/types.hpp"
// Unused here since one_bit_compact_codes is compiled; kept for includers that rely on its
// configuration macros through core/encoder.hpp.
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep
#include "rabitqlib/utils/packed.hpp"

// The encoders below are compiled once, in src/core/rabitq_impl.cpp (one_bit_compact_codes
// in src/core/rabitq_impl_codes.cpp): a consumer file compiled with other ISA flags would
// otherwise emit its own weak copy, and the linker keeps one copy for every caller,
// including the library's own encoders. They accept float and double data and, where the
// code element type is a parameter, uint8_t, uint16_t, uint32_t and int codes (the
// compact one-bit encoders: uint8_t to uint64_t words), through explicit specializations;
// their primary templates only reject other types. Helpers that only the library calls
// are declared in src/core/rabitq_impl_internal.hpp.

namespace rabitqlib::quant::rabitq_impl {

// Inverse of pack_binary_to_bytes<uint64_t>: write each coordinate's sign bit (0 or
// 1) to signs. Full 64-coordinate words come first, followed by a final partial word
// of any multiple of 8 coordinates. Compiled in src/core/rabitq_impl.cpp.
void unpack_sign_bits(const uint8_t* packed, size_t dim, uint16_t* signs);

// Explicit-specialization lists, undefined at the end of this header.
// clang-format off
#define RABITQ_IMPL_DATA_TYPES(X) X(float) X(double)
#define RABITQ_IMPL_CODE_TYPES(X) \
    X(float, uint8_t)             \
    X(float, uint16_t)            \
    X(float, uint32_t)            \
    X(float, int)                 \
    X(double, uint8_t)            \
    X(double, uint16_t)           \
    X(double, uint32_t)           \
    X(double, int)
// clang-format on

namespace one_bit {

/**
 * Write the sign code and estimation factors for data - centroid: 1 for strictly
 * positive coordinates, 0 otherwise (including zero). Inputs and binary_code each
 * contain dim elements.
 * f_add/f_rescale supply the additive/scaling terms for squared L2 or 1 - dot.
 * f_error is query-independent: multiplying it by the query residual norm gives
 * a probabilistic error margin, not a deterministic bound for every query.
 * See docs/docs/rabitq/estimator.md, "Estimator of Euclidean Distance" and
 * "Estimator of Inner Product", for the factor derivation.
 * Scratch is thread-local and reused across calls.
 */
template <typename T>
void one_bit_code_with_factor(
    const T*, const T*, size_t, int*, T&, T&, T&, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "one_bit_code_with_factor supports only float and double"
    );
}

#define RABITQ_IMPL_DECLARE(T)                                   \
    template <>                                                  \
    void one_bit_code_with_factor<T>(                            \
        const T*, const T*, size_t, int*, T&, T&, T&, MetricType \
    );
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

/**
 * Pack the sign code into padded_dim / 8 bytes; padded_dim is a positive
 * multiple of 8. Both inputs contain padded_dim elements. The first coordinate
 * uses the highest used bit of each word of type TP; full and partial words use
 * native byte order. Zero residual coordinates have sign bit 0.
 * Factors have the same meaning as in one_bit_code_with_factor, including
 * the query-independent, probabilistic error factor f_error.
 * TP is uint8_t, uint16_t, uint32_t or uint64_t, as in one_bit_compact_code and
 * one_bit_compact_codes. Throws std::invalid_argument unless padded_dim is a positive
 * multiple of 8.
 */
template <typename T, typename TP>
void one_bit_compact_code_to_bytes(
    const T*, const T*, size_t, uint8_t*, T&, T&, T&, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "one_bit_compact_code_to_bytes supports only float or double with uint8_t, "
        "uint16_t, uint32_t or uint64_t words"
    );
}

#define RABITQ_IMPL_DECLARE_WORD(T, TP)                              \
    template <>                                                      \
    void one_bit_compact_code_to_bytes<T, TP>(                       \
        const T*, const T*, size_t, uint8_t*, T&, T&, T&, MetricType \
    );
#define RABITQ_IMPL_DECLARE(T)            \
    RABITQ_IMPL_DECLARE_WORD(T, uint8_t)  \
    RABITQ_IMPL_DECLARE_WORD(T, uint16_t) \
    RABITQ_IMPL_DECLARE_WORD(T, uint32_t) \
    RABITQ_IMPL_DECLARE_WORD(T, uint64_t)
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE
#undef RABITQ_IMPL_DECLARE_WORD

template <typename T, typename TP>
inline void one_bit_compact_code(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    TP* compact_code,
    T& f_add,
    T& f_rescale,
    T& f_error,
    MetricType metric_type = METRIC_L2
) {
    constexpr bool kSupported =
        (std::is_same_v<T, float> || std::is_same_v<T, double>) &&
        (std::is_same_v<TP, uint8_t> || std::is_same_v<TP, uint16_t> ||
         std::is_same_v<TP, uint32_t> || std::is_same_v<TP, uint64_t>);
    static_assert(
        kSupported,
        "one_bit_compact_code supports only float or double with uint8_t, uint16_t, "
        "uint32_t or uint64_t words"
    );
    // Without the guard an unsupported type would also fail the assertion of
    // one_bit_compact_code_to_bytes.
    if constexpr (kSupported) {
        one_bit_compact_code_to_bytes<T, TP>(
            data,
            centroid,
            padded_dim,
            reinterpret_cast<uint8_t*>(compact_code),
            f_add,
            f_rescale,
            f_error,
            metric_type
        );
    }
}

// Requires a positive padded_dim divisible by 8. T and TP are as in one_bit_compact_code.
// f_add, f_rescale and f_error are each T* or detail::PackedArrayView<T> (the packed
// factor accessors of the record layouts). Compiled in src/core/rabitq_impl_codes.cpp:
// with Parallel = true, points are encoded on OpenMP threads when the library is built
// with RABITQ_USE_OPENMP, and the first exception a worker throws is rethrown.
template <
    typename T,
    typename TP,
    bool Parallel = false,
    typename FAdd,
    typename FRescale,
    typename FError>
void one_bit_compact_codes(
    const T*, const T*, size_t, size_t, TP*, FAdd, FRescale, FError, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP, FAdd, FRescale, FError>,
        "one_bit_compact_codes supports only float or double with uint8_t, uint16_t, "
        "uint32_t or uint64_t words, and T* or PackedArrayView<T> factors"
    );
}

// NOLINTBEGIN(bugprone-macro-parentheses)
#define RABITQ_IMPL_DECLARE_CODES(T, TP, P, A, R, E)                 \
    template <>                                                      \
    void one_bit_compact_codes<T, TP, P, A, R, E>(                   \
        const T*, const T*, size_t, size_t, TP*, A, R, E, MetricType \
    );
#define RABITQ_IMPL_DECLARE_E(T, TP, P, A, R)     \
    RABITQ_IMPL_DECLARE_CODES(T, TP, P, A, R, T*) \
    RABITQ_IMPL_DECLARE_CODES(T, TP, P, A, R, rabitqlib::detail::PackedArrayView<T>)
#define RABITQ_IMPL_DECLARE_R(T, TP, P, A) \
    RABITQ_IMPL_DECLARE_E(T, TP, P, A, T*) \
    RABITQ_IMPL_DECLARE_E(T, TP, P, A, rabitqlib::detail::PackedArrayView<T>)
#define RABITQ_IMPL_DECLARE_A(T, TP, P) \
    RABITQ_IMPL_DECLARE_R(T, TP, P, T*) \
    RABITQ_IMPL_DECLARE_R(T, TP, P, rabitqlib::detail::PackedArrayView<T>)
#define RABITQ_IMPL_DECLARE_WORD(T, TP) \
    RABITQ_IMPL_DECLARE_A(T, TP, false) \
    RABITQ_IMPL_DECLARE_A(T, TP, true)
#define RABITQ_IMPL_DECLARE(T)            \
    RABITQ_IMPL_DECLARE_WORD(T, uint8_t)  \
    RABITQ_IMPL_DECLARE_WORD(T, uint16_t) \
    RABITQ_IMPL_DECLARE_WORD(T, uint32_t) \
    RABITQ_IMPL_DECLARE_WORD(T, uint64_t)
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE
#undef RABITQ_IMPL_DECLARE_WORD
#undef RABITQ_IMPL_DECLARE_A
#undef RABITQ_IMPL_DECLARE_R
#undef RABITQ_IMPL_DECLARE_E
#undef RABITQ_IMPL_DECLARE_CODES
// NOLINTEND(bugprone-macro-parentheses)

}  // namespace one_bit

namespace ex_bits {

// Scale t maximizing the cosine between o_abs, the library's finite, nonnegative
// normalized magnitude vector, and its ex_bits code.
template <typename T>
double best_rescale_factor(const T*, size_t, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "best_rescale_factor supports only float and double"
    );
    return 0;
}

#define RABITQ_IMPL_DECLARE(T) \
    template <>                \
    double best_rescale_factor<T>(const T*, size_t, size_t);
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// Encode o_abs at the best scale; returns the inverse of the code's inner product
// with o_abs, or 1 if that is not a normal number.
template <typename T, typename TP>
T quantize_ex(const T*, TP*, size_t, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "quantize_ex supports only float or double with uint8_t, uint16_t, uint32_t "
        "or int codes"
    );
    return T{};
}

#define RABITQ_IMPL_DECLARE(T, TP) \
    template <>                    \
    T quantize_ex<T, TP>(const T*, TP*, size_t, size_t);
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// For given dim and ex_bits, use random vectors to get the const rescale factor.
// faster_config reads these values from the frozen table (src/core/fast_scale_table.hpp);
// this computation generates that table and serves dimensions outside it. Compiled in
// src/core/rabitq_impl.cpp rather than in each caller.
double const_scaling_factor(size_t dim, size_t ex_bits);

// quantize_ex at the constant scale t_const instead of the searched one.
template <typename T, typename TP>
T faster_quantize_ex(const T*, TP*, size_t, size_t, double) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "faster_quantize_ex supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
    return T{};
}

#define RABITQ_IMPL_DECLARE(T, TP) \
    template <>                    \
    T faster_quantize_ex<T, TP>(const T*, TP*, size_t, size_t, double);
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// Magnitude code of a residual, with the codes of nonpositive coordinates reverted.
// A positive t_const uses that constant scale; otherwise the scale is searched.
template <typename T, typename TP>
T ex_bits_code(const T*, size_t, size_t, TP*, double = -1) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "ex_bits_code supports only float or double with uint8_t, uint16_t, uint32_t "
        "or int codes"
    );
    return T{};
}

#define RABITQ_IMPL_DECLARE(T, TP) \
    template <>                    \
    T ex_bits_code<T, TP>(const T*, size_t, size_t, TP*, double);
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// Magnitude code of data - centroid and the factors of the combined code.
template <typename T, typename TP>
void ex_bits_code_with_factor(
    const T*, const T*, size_t, size_t, TP*, T&, T&, T&, MetricType = METRIC_L2, double = -1
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "ex_bits_code_with_factor supports only float or double with uint8_t, "
        "uint16_t, uint32_t or int codes"
    );
}

#define RABITQ_IMPL_DECLARE(T, TP)                                              \
    template <>                                                                 \
    void ex_bits_code_with_factor<T, TP>(                                       \
        const T*, const T*, size_t, size_t, TP*, T&, T&, T&, MetricType, double \
    );
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// ex_bits_code_with_factor, packed with packing_rabitqplus_code. Throws
// std::invalid_argument unless padded_dim is a positive multiple of 32.
template <typename T, typename TP>
void ex_bits_compact_code(
    const T*, const T*, size_t, size_t, TP*, T&, T&, T&, MetricType = METRIC_L2, double = -1
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "ex_bits_compact_code supports only float or double with uint8_t codes"
    );
}

#define RABITQ_IMPL_DECLARE(T)                                                       \
    template <>                                                                      \
    void ex_bits_compact_code<T, uint8_t>(                                           \
        const T*, const T*, size_t, size_t, uint8_t*, T&, T&, T&, MetricType, double \
    );
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

}  // namespace ex_bits

namespace total_bits {

// Sign bit above the ex_bits = total_bits - 1 magnitude bits of a residual.
template <typename T, typename TP>
void combined_code(const T*, size_t, size_t, TP*, double = -1) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "combined_code supports only float or double with uint8_t, uint16_t, uint32_t "
        "or int codes"
    );
}

#define RABITQ_IMPL_DECLARE(T, TP) \
    template <>                    \
    void combined_code<T, TP>(const T*, size_t, size_t, TP*, double);
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// Scalar quantization of data - centroid: data ~ total_code * delta + vl.
template <typename T, typename TP>
void rabitq_scalar_impl(
    const T*,
    const T*,
    size_t,
    size_t,
    TP*,
    T&,
    T&,
    double = -1,
    ScalarQuantizerType = ScalarQuantizerType::RECONSTRUCTION
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "rabitq_scalar_impl supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

#define RABITQ_IMPL_DECLARE(T, TP)                                                   \
    template <>                                                                      \
    void rabitq_scalar_impl<T, TP>(                                                  \
        const T*, const T*, size_t, size_t, TP*, T&, T&, double, ScalarQuantizerType \
    );
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// Combined code of data - centroid and its estimation factors. total_bits is in
// [1, 9] and fits TP.
template <typename T, typename TP>
void rabitq_full_impl(
    const T*, const T*, size_t, size_t, TP*, T&, T&, T&, MetricType = METRIC_L2, double = -1
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "rabitq_full_impl supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

#define RABITQ_IMPL_DECLARE(T, TP)                                              \
    template <>                                                                 \
    void rabitq_full_impl<T, TP>(                                               \
        const T*, const T*, size_t, size_t, TP*, T&, T&, T&, MetricType, double \
    );
RABITQ_IMPL_CODE_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

}  // namespace total_bits

namespace xy_bits {

inline constexpr size_t kMaxCombinedBits = 9;

/**
 * @brief Derive estimation factors for a residual-compatible integer code.
 *
 * For a nonzero residual, dot(residual, code + cb) must be strictly positive;
 * the code's integer range alone does not guarantee this. A zero residual
 * produces zero rescale/error factors and a metric-specific additive term.
 *
 * Centers the supplied code before applying the shared factor arithmetic.
 * With cb = -0.5 and a sign-bit code, it matches the one-bit factors.
 *
 * @param residual data - centroid
 * @param code integer code, values in [0, 2^bits)
 * @param cb offset-binary constant for that code width, -(2^bits - 1)/2
 */
template <typename T>
void code_factors(
    const T*, const T*, size_t, const int*, float, T&, T&, T&, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "code_factors supports only float and double"
    );
}

#define RABITQ_IMPL_DECLARE(T)                                                \
    template <>                                                               \
    void code_factors<T>(                                                     \
        const T*, const T*, size_t, const int*, float, T&, T&, T&, MetricType \
    );
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

// Base layer of base_bits and refine layer of ex_bits for data - centroid, written
// to BaseDataMap/ExDataMap records; base_bits in [1, 8], ex_bits in [0, 8], their
// sum at most kMaxCombinedBits. Throws std::invalid_argument for other widths and unless
// padded_dim is a positive multiple of 32.
template <typename T>
void split_code_with_factor(
    const T*,
    const T*,
    size_t,
    size_t,
    size_t,
    char*,
    char*,
    MetricType = METRIC_L2,
    double = -1
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "split_code_with_factor supports only float and double"
    );
}

#define RABITQ_IMPL_DECLARE(T)                                                       \
    template <>                                                                      \
    void split_code_with_factor<T>(                                                  \
        const T*, const T*, size_t, size_t, size_t, char*, char*, MetricType, double \
    );
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DECLARE)
#undef RABITQ_IMPL_DECLARE

}  // namespace xy_bits

#undef RABITQ_IMPL_CODE_TYPES
#undef RABITQ_IMPL_DATA_TYPES

}  // namespace rabitqlib::quant::rabitq_impl
