#include <cstddef>
#include <cstdint>

#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep (configuration macros)
#include "rabitqlib/utils/packed.hpp"

#if RABITQ_USE_OPENMP
#include <exception>
#endif

// one_bit_compact_codes, inline in core/detail/rabitq_impl.hpp before 0.10. It has a
// source of its own so that the code generated for rabitq_impl.cpp does not change.

namespace rabitqlib::quant::rabitq_impl::one_bit {
namespace {

template <
    typename T,
    typename TP,
    bool Parallel,
    typename FAdd,
    typename FRescale,
    typename FError>
void encode_compact_codes(
    const T* data,
    const T* centroid,
    size_t num_points,
    size_t padded_dim,
    TP* compact_code,
    FAdd f_add,
    FRescale f_rescale,
    FError f_error,
    MetricType metric_type
) {
    const auto encode_one = [&](size_t i) {
        T add;
        T rescale;
        T error;
        one_bit_compact_code_to_bytes<T, TP>(
            data + (padded_dim * i),
            centroid,
            padded_dim,
            reinterpret_cast<uint8_t*>(compact_code) + (padded_dim / 8 * i),
            add,
            rescale,
            error,
            metric_type
        );
        f_add[i] = add;
        f_rescale[i] = rescale;
        f_error[i] = error;
    };
#if RABITQ_USE_OPENMP
    if constexpr (Parallel) {
        std::exception_ptr failure;
#pragma omp parallel for
        for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(num_points);
             ++index) {
            try {
                encode_one(static_cast<size_t>(index));
            } catch (...) {
#pragma omp critical(rabitq_compact_codes_error)
                {
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
    } else
#endif
    {
        // No serialized OpenMP region: an outer caller can catch scratch failures.
        for (size_t i = 0; i < num_points; ++i) {
            encode_one(i);
        }
    }
}

}  // namespace

// clang-format off
#define RABITQ_IMPL_DATA_TYPES(X) X(float) X(double)
// clang-format on

// NOLINTBEGIN(bugprone-macro-parentheses)
#define RABITQ_IMPL_DEFINE_CODES(T, TP, P, A, R, E) \
    template <>                                     \
    void one_bit_compact_codes<T, TP, P, A, R, E>(  \
        const T* data,                              \
        const T* centroid,                          \
        size_t num_points,                          \
        size_t padded_dim,                          \
        TP* compact_code,                           \
        A f_add,                                    \
        R f_rescale,                                \
        E f_error,                                  \
        MetricType metric_type                      \
    ) {                                             \
        encode_compact_codes<T, TP, P>(             \
            data,                                   \
            centroid,                               \
            num_points,                             \
            padded_dim,                             \
            compact_code,                           \
            f_add,                                  \
            f_rescale,                              \
            f_error,                                \
            metric_type                             \
        );                                          \
    }
#define RABITQ_IMPL_DEFINE_E(T, TP, P, A, R)     \
    RABITQ_IMPL_DEFINE_CODES(T, TP, P, A, R, T*) \
    RABITQ_IMPL_DEFINE_CODES(T, TP, P, A, R, rabitqlib::detail::PackedArrayView<T>)
#define RABITQ_IMPL_DEFINE_R(T, TP, P, A) \
    RABITQ_IMPL_DEFINE_E(T, TP, P, A, T*) \
    RABITQ_IMPL_DEFINE_E(T, TP, P, A, rabitqlib::detail::PackedArrayView<T>)
#define RABITQ_IMPL_DEFINE_A(T, TP, P) \
    RABITQ_IMPL_DEFINE_R(T, TP, P, T*) \
    RABITQ_IMPL_DEFINE_R(T, TP, P, rabitqlib::detail::PackedArrayView<T>)
#define RABITQ_IMPL_DEFINE_WORD(T, TP) \
    RABITQ_IMPL_DEFINE_A(T, TP, false) \
    RABITQ_IMPL_DEFINE_A(T, TP, true)
#define RABITQ_IMPL_DEFINE(T)            \
    RABITQ_IMPL_DEFINE_WORD(T, uint8_t)  \
    RABITQ_IMPL_DEFINE_WORD(T, uint16_t) \
    RABITQ_IMPL_DEFINE_WORD(T, uint32_t) \
    RABITQ_IMPL_DEFINE_WORD(T, uint64_t)
RABITQ_IMPL_DATA_TYPES(RABITQ_IMPL_DEFINE)
#undef RABITQ_IMPL_DEFINE
#undef RABITQ_IMPL_DEFINE_WORD
#undef RABITQ_IMPL_DEFINE_A
#undef RABITQ_IMPL_DEFINE_R
#undef RABITQ_IMPL_DEFINE_E
#undef RABITQ_IMPL_DEFINE_CODES
// NOLINTEND(bugprone-macro-parentheses)
#undef RABITQ_IMPL_DATA_TYPES

}  // namespace rabitqlib::quant::rabitq_impl::one_bit
