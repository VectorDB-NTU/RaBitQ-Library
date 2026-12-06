#pragma once

// Parts of the rabitq_impl family that only the library and its tests call: the
// caller-backed (Scratch) encoders behind quant::v1 and the shared factor arithmetic.
// Not installed. Defined and explicitly instantiated for the types of
// core/detail/rabitq_impl.hpp in src/core/rabitq_impl.cpp.

#include <array>
#include <cstddef>

#include "rabitqlib/core/detail/quantized_level.hpp"
#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/metric.hpp"
#include "scratch.hpp"

namespace rabitqlib::quant::rabitq_impl {

inline constexpr float kConstEpsilon = 1.9;

// Arithmetic only: callers own residual/centered storage and choose rescale arithmetic.
template <typename T>
struct CodeFactorTerms {
    T add;
    T error;
    T residual_norm;
    T residual_code_ip;
};

template <typename T>
CodeFactorTerms<T> code_factor_terms(
    const T* residual,
    const T* centroid,
    const T* centered,
    size_t dim,
    T l2_sqr,
    MetricType metric_type,
    const char* invalid_metric_message
);

namespace one_bit {

// one_bit_code_with_factor with caller-owned residual and centered scratch of dim
// elements each.
template <typename T>
void one_bit_code_with_factor_into(
    const T* data,
    const T* centroid,
    size_t dim,
    int* binary_code,
    T& f_add,
    T& f_rescale,
    T& f_error,
    MetricType metric_type,
    T* residual,
    T* centered
);

}  // namespace one_bit

namespace ex_bits {

// Lower endpoint of the scale search as a fraction of t_end, indexed by ex_bits.
// Internal linkage lets the encoder address the table directly instead of through the GOT.
constexpr std::array<float, 9> kTightStart = {
    0,
    0.15,
    0.20,
    0.52,
    0.59,
    0.71,
    0.75,
    0.77,
    0.81,
};

using ::rabitqlib::quant::detail::quantized_level_at_scale;

// Input is the library's finite, nonnegative normalized magnitude vector.
template <typename T>
double best_rescale_factor_with_scratch(
    const T* o_abs, size_t dim, size_t ex_bits, Scratch<T>* scratch
);

// WithNorm = false skips the inner product of the code with the magnitudes and returns
// 1, for callers that discard it (combined_code); the codes are the same.
template <typename T, typename TP, bool WithNorm = true>
T quantize_ex_with_scratch(
    const T* o_abs, TP* code, size_t dim, size_t ex_bits, Scratch<T>* scratch
);

template <typename T, typename TP, bool WithNorm = true>
T ex_bits_code_with_norm(
    const T* residual,
    T residual_norm,
    size_t dim,
    size_t ex_bits,
    TP* ex_code,
    double t_const,
    Scratch<T>* scratch
);

// l2_sqr belongs to residual. FullCode returns the combined code used for factors.
template <bool FullCode, typename T, typename TP>
void code_with_factor_from_residual(
    const T* residual,
    T l2_sqr,
    const T* centroid,
    size_t dim,
    size_t ex_bits,
    TP* ex_code,
    T& f_add_ex,
    T& f_rescale_ex,
    T& f_error_ex,
    MetricType metric_type,
    double t_const,
    Scratch<T>* scratch
);

}  // namespace ex_bits

namespace total_bits {

template <typename T, typename TP>
void rabitq_full_impl_with_scratch(
    const T* data,
    const T* centroid,
    size_t dim,
    size_t total_bits,
    TP* total_code,
    T& f_add,
    T& f_rescale,
    T& f_error,
    MetricType metric_type,
    double t_const,
    Scratch<T>* scratch
);

}  // namespace total_bits
}  // namespace rabitqlib::quant::rabitq_impl
