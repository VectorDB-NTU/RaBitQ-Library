#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/core/data_layout.hpp"         // IWYU pragma: export (record maps)
#include "rabitqlib/core/detail/rabitq_impl.hpp"  // IWYU pragma: export
#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"  // IWYU pragma: export

// The encoder and reconstruction templates below are compiled once, in
// src/core/encoder.cpp, so that consumer files compiled with other ISA flags do not
// emit their own copies. They accept float and double data and, where the code
// element type is a parameter, uint8_t, uint16_t, uint32_t and int codes;
// quantize_compact_one_bit writes uint8_t, uint16_t, uint32_t or uint64_t words.
// Each accepted combination is an explicit specialization; the primary templates
// only reject other types.

namespace rabitqlib::quant {

// Explicit-specialization lists, undefined at the end of this header.
// clang-format off
#define RABITQ_ENCODER_DATA_TYPES(X) X(float) X(double)
#define RABITQ_ENCODER_CODE_TYPES(X) \
    X(float, uint8_t)                \
    X(float, uint16_t)               \
    X(float, uint32_t)               \
    X(float, int)                    \
    X(double, uint8_t)               \
    X(double, uint16_t)              \
    X(double, uint32_t)              \
    X(double, int)
#define RABITQ_ENCODER_WORD_TYPES(X) \
    X(float, uint8_t)                \
    X(float, uint16_t)               \
    X(float, uint32_t)               \
    X(float, uint64_t)               \
    X(double, uint8_t)               \
    X(double, uint16_t)              \
    X(double, uint32_t)              \
    X(double, uint64_t)
// clang-format on

// Prepare a constant rescaling factor for total_bits > 1. The one-bit path
// needs no extra-code scaling and leaves the default configuration unchanged.
// Padded dimensions in the frozen table give the same factor on every platform.
// Others fall back to computing it from std::normal_distribution samples, which differ
// between standard libraries (by several percent) and between FMA and non-FMA builds
// or math libraries (in the last bits). Compiled in src/core/encoder.cpp.
RabitqConfig faster_config(size_t dim, size_t total_bits);

// Write the sign code and three factors of data - centroid to bin_data, laid out as
// BinDataMap<T>. padded_dim must be a positive multiple of 8; every overload throws
// std::invalid_argument otherwise.
template <typename T>
void quantize_compact_one_bit(const T*, const T*, size_t, char*, MetricType = METRIC_L2) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "quantize_compact_one_bit supports only float and double"
    );
}

#define RABITQ_ENCODER_DECLARE(T) \
    template <>                   \
    void quantize_compact_one_bit<T>(const T*, const T*, size_t, char*, MetricType);
RABITQ_ENCODER_DATA_TYPES(RABITQ_ENCODER_DECLARE)
#undef RABITQ_ENCODER_DECLARE

// Write the packed sign code to padded_dim / 8 bytes of compact_code, which points
// to uint8_t, uint16_t, uint32_t or uint64_t words: the first coordinate uses the
// highest used bit of each word, in native byte order. The centroid-free overload
// uses a zero centroid.
template <typename T, typename CodePointer>
void quantize_compact_one_bit(
    const T*, const T*, size_t, CodePointer, T&, T&, T&, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, CodePointer>,
        "quantize_compact_one_bit supports only float or double with uint8_t*, "
        "uint16_t*, uint32_t* or uint64_t* codes"
    );
}

template <typename T, typename CodePointer>
void quantize_compact_one_bit(
    const T*, size_t, CodePointer, T&, T&, T&, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, CodePointer>,
        "quantize_compact_one_bit supports only float or double with uint8_t*, "
        "uint16_t*, uint32_t* or uint64_t* codes"
    );
}

#define RABITQ_ENCODER_DECLARE(T, TP)                           \
    template <>                                                 \
    void quantize_compact_one_bit<T, TP*>(                      \
        const T*, const T*, size_t, TP*, T&, T&, T&, MetricType \
    );                                                          \
    template <>                                                 \
    void quantize_compact_one_bit<T, TP*>(const T*, size_t, TP*, T&, T&, T&, MetricType);
RABITQ_ENCODER_WORD_TYPES(RABITQ_ENCODER_DECLARE)
#undef RABITQ_ENCODER_DECLARE

// Write the packed extra-bit code and its two factors of data - centroid to ex_data,
// laid out as ExDataMap<T>; the extra-bit error factor is not stored. Throws
// std::invalid_argument unless padded_dim is a positive multiple of 32, for every ex_bits.
template <typename T>
void quantize_compact_ex_bits(
    const T*,
    const T*,
    size_t,
    size_t,
    char*,
    MetricType = METRIC_L2,
    RabitqConfig = RabitqConfig()
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "quantize_compact_ex_bits supports only float and double"
    );
}

#define RABITQ_ENCODER_DECLARE(T)                                           \
    template <>                                                             \
    void quantize_compact_ex_bits<T>(                                       \
        const T*, const T*, size_t, size_t, char*, MetricType, RabitqConfig \
    );
RABITQ_ENCODER_DATA_TYPES(RABITQ_ENCODER_DECLARE)
#undef RABITQ_ENCODER_DECLARE

// The per-vector encoders assume finite inputs; callers validate once per batch
// (see utils/input_checks.hpp) because quantization converts floats to integers.
// quantize_split_single and quantize_xy_single are compiled in src/core/encoder.cpp.

// Write the sign code to bin_data (BinDataMap<float>) and, when ex_bits > 0, the packed
// extra-bit code to ex_data (ExDataMap<float>). Throws std::invalid_argument before
// writing unless padded_dim is a positive multiple of 32, for every ex_bits including 0.
void quantize_split_single(
    const float* data,
    const float* centroid,
    size_t padded_dim,
    size_t ex_bits,
    char* bin_data,
    char* ex_data,
    MetricType metric_type = METRIC_L2,
    RabitqConfig config = RabitqConfig()
);

// Write the packed base code of base_bits in [1, 8] to base_data (BaseDataMap<float>) and,
// when ex_bits > 0, the packed extra-bit code to ex_data (ExDataMap<float>). ex_bits is in
// [0, 8] and base_bits + ex_bits is at most 9. Throws std::invalid_argument before writing
// for other widths and unless padded_dim is a positive multiple of 32, for every width.
void quantize_xy_single(
    const float* data,
    const float* centroid,
    size_t padded_dim,
    size_t base_bits,
    size_t ex_bits,
    char* base_data,
    char* ex_data,
    MetricType metric_type = METRIC_L2,
    RabitqConfig config = RabitqConfig()
);

// Write the unpacked total_bits code of data - centroid (a zero centroid when it is
// omitted) and its three factors. TP must hold total_bits bits.
template <typename T, typename TP>
void quantize_full_single(
    const T*,
    size_t,
    size_t,
    TP*,
    T&,
    T&,
    T&,
    MetricType = METRIC_L2,
    RabitqConfig = RabitqConfig()
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "quantize_full_single supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

template <typename T, typename TP>
void quantize_full_single(
    const T*,
    const T*,
    size_t,
    size_t,
    TP*,
    T&,
    T&,
    T&,
    MetricType = METRIC_L2,
    RabitqConfig = RabitqConfig()
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "quantize_full_single supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

#define RABITQ_ENCODER_DECLARE(T, TP)                                                 \
    template <>                                                                       \
    void quantize_full_single<T, TP>(                                                 \
        const T*, size_t, size_t, TP*, T&, T&, T&, MetricType, RabitqConfig           \
    );                                                                                \
    template <>                                                                       \
    void quantize_full_single<T, TP>(                                                 \
        const T*, const T*, size_t, size_t, TP*, T&, T&, T&, MetricType, RabitqConfig \
    );
RABITQ_ENCODER_CODE_TYPES(RABITQ_ENCODER_DECLARE)
#undef RABITQ_ENCODER_DECLARE

// Write the unpacked total_bits scalar code of data - centroid (a zero centroid when
// it is omitted) with its scale delta and offset vl. TP is not checked against
// total_bits.
template <typename T, typename TP>
void quantize_scalar(
    const T*,
    size_t,
    size_t,
    TP*,
    T&,
    T&,
    RabitqConfig = RabitqConfig(),
    ScalarQuantizerType = ScalarQuantizerType::RECONSTRUCTION
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "quantize_scalar supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

template <typename T, typename TP>
void quantize_scalar(
    const T*, const T*, size_t, size_t, TP*, T&, T&, RabitqConfig = RabitqConfig()
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "quantize_scalar supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

#define RABITQ_ENCODER_DECLARE(T, TP)                                            \
    template <>                                                                  \
    void quantize_scalar<T, TP>(                                                 \
        const T*, size_t, size_t, TP*, T&, T&, RabitqConfig, ScalarQuantizerType \
    );                                                                           \
    template <>                                                                  \
    void quantize_scalar<T, TP>(                                                 \
        const T*, const T*, size_t, size_t, TP*, T&, T&, RabitqConfig            \
    );
RABITQ_ENCODER_CODE_TYPES(RABITQ_ENCODER_DECLARE)
#undef RABITQ_ENCODER_DECLARE

// results[i] = quantized_vec[i] * delta + vl, the inverse of quantize_scalar.
template <typename T, typename TP>
void reconstruct_vec(const TP*, T, T, size_t, T*) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "reconstruct_vec supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

// results[i] = centroid[i] + s * (quantized_vec[i] - (2^bits - 1) / 2), where s is
// -f_rescale / 2 for METRIC_L2 and -f_rescale otherwise.
template <typename T, typename TP>
void reconstruct_full_vec(
    const TP*, const T*, size_t, size_t, T, T*, MetricType = METRIC_L2
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TP>,
        "reconstruct_full_vec supports only float or double with uint8_t, uint16_t, "
        "uint32_t or int codes"
    );
}

// NOLINTBEGIN(bugprone-macro-parentheses): T* is a parameter type, not a product.
#define RABITQ_ENCODER_DECLARE(T, TP)                          \
    template <>                                                \
    void reconstruct_vec<T, TP>(const TP*, T, T, size_t, T*);  \
    template <>                                                \
    void reconstruct_full_vec<T, TP>(                          \
        const TP*, const T*, size_t, size_t, T, T*, MetricType \
    );
RABITQ_ENCODER_CODE_TYPES(RABITQ_ENCODER_DECLARE)
#undef RABITQ_ENCODER_DECLARE
// NOLINTEND(bugprone-macro-parentheses)

#undef RABITQ_ENCODER_WORD_TYPES
#undef RABITQ_ENCODER_CODE_TYPES
#undef RABITQ_ENCODER_DATA_TYPES

namespace detail {
template <typename T>
inline T full_est_dist_from_ip(
    T ip, size_t bits, T f_add, T f_rescale, T g_add, T g_k1xsumq
) {
    return f_add + g_add +
           (f_rescale * (ip + g_k1xsumq * static_cast<float>((1 << bits) - 1)));
}

// query_corrections and unpacked_ip back the stable quant::v1 prepare_query and compute
// as well as rabitqlib.quant. A change to either changes v1 results: validate v1
// output against a saved pre-change build ("Stable core API changes" in
// docs/development/architecture.md), not only the provisional layer's tests.

// The query terms of full_est_dist_from_ip for a rotated query and a centroid (nullptr
// means zero): g_add is |q - c|^2 for L2 and -<q, c> for IP; g_k1xsumq is
// -0.5 * sum(q). Callers check that both are finite. Compiled in src/core/encoder.cpp.
struct QueryCorrections {
    float g_add;
    float g_k1xsumq;
};

QueryCorrections query_corrections(
    const float* query, const float* centroid, size_t dim, MetricType metric
);

// <query, code> for unpacked codes, summed in order: the reference inner product of
// quant::v1::compute. code_at(i) returns the i-th code value. Returns dim, or the index
// of the first code above maximum, in which case ip is incomplete. A detail helper, not
// an API; it stays inline in this header because python_bindings/quant_bindings.cpp
// compiles its own copy with -ffp-contract=off, so it must not move out of line.
template <typename CodeAt>
inline size_t unpacked_ip(
    const float* query, size_t dim, uint32_t maximum, CodeAt code_at, float& ip
) {
    ip = 0;
    for (size_t i = 0; i < dim; ++i) {
        const uint32_t value = code_at(i);
        if (value > maximum) {
            return i;
        }
        ip += query[i] * static_cast<float>(value);
    }
    return dim;
}
}  // namespace detail

template <typename T, typename TP>
inline T full_est_dist(
    const TP* quantized_vec,
    const T* query,
    T (*ip_func)(const T*, const TP*, size_t),
    size_t dim,
    size_t bits,
    T f_add,
    T f_rescale,
    T g_add,
    T g_k1xsumq
) {
    return detail::full_est_dist_from_ip(
        ip_func(query, quantized_vec, dim), bits, f_add, f_rescale, g_add, g_k1xsumq
    );
}
}  // namespace rabitqlib::quant
