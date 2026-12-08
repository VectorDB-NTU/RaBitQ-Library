#include "rabitqlib/fastscan/detail/lut.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "rabitqlib/fastscan/detail/lut_prepare.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/fastscan/highacc_fastscan.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib {
namespace {
constexpr size_t kNumBits = 8;
constexpr size_t kNumBitsHacc = 16;

template <typename T, typename Code>
void quantize_entries(Code* output, const T* values, size_t table_length, T lo, T delta) {
    if constexpr (std::is_same_v<T, float>) {
        scalar_quantize(output, values, table_length, lo, delta);
    } else {
        // Match the portable scalar quantizer without narrowing the query to float.
        const T reciprocal = delta == 0 ? T{0} : T{1} / delta;
        for (size_t i = 0; i < table_length; ++i) {
            const T rounded = std::round((values[i] - lo) * reciprocal);
            output[i] = static_cast<Code>(
                std::clamp(rounded, T{0}, static_cast<T>(std::numeric_limits<Code>::max()))
            );
        }
    }
}
}  // namespace

template <typename T>
typename Lut<T>::Shape Lut<T>::checked_shape(size_t padded_dim, bool use_hacc) {
    if (padded_dim == 0 || padded_dim % 16 != 0) {
        throw std::invalid_argument("FastScan dimension must be a positive multiple of 16");
    }
    if (padded_dim > std::numeric_limits<size_t>::max() / 4) {
        throw std::length_error("FastScan lookup table is too large");
    }
    const size_t table_length = padded_dim * 4;
    const size_t copies = use_hacc ? 2 : 1;
    if (table_length > std::numeric_limits<size_t>::max() / copies) {
        throw std::length_error("FastScan lookup table is too large");
    }
    return {table_length, table_length * copies};
}

template <typename T>
void Lut<T>::reset_with_shape(
    const T* rotated_query,
    size_t padded_dim,
    T* lut_scratch,
    uint16_t* lut_u16_scratch,
    bool use_hacc,
    Shape shape
) {
    if (rotated_query == nullptr || lut_scratch == nullptr) {
        throw std::invalid_argument("Lut::reset requires query and LUT scratch");
    }
    if (use_hacc && lut_u16_scratch == nullptr) {
        throw std::invalid_argument(
            "Lut::reset requires uint16 scratch for high-accuracy lookup tables"
        );
    }
    // Table quantization converts query-derived values to integers.
    if (!all_finite(rotated_query, padded_dim)) {
        throw std::invalid_argument("Lut::reset requires a finite query");
    }
    lut_.resize(shape.storage_length);
    table_length_ = shape.table_length;
    build_lut(rotated_query, padded_dim, lut_scratch, lut_u16_scratch, use_hacc);
}

template <typename T>
void Lut<T>::build_lut(
    const T* rotated_query,
    size_t padded_dim,
    T* lut_scratch,
    uint16_t* lut_u16_scratch,
    bool use_hacc
) {
    T vl_lut;
    T vr_lut;
    bool finite_lut = false;
    if constexpr (std::is_same_v<T, float>) {
        finite_lut = fastscan::detail::pack_lut_with_range(
            padded_dim, rotated_query, lut_scratch, vl_lut, vr_lut
        );
    } else {
        fastscan::pack_lut(padded_dim, rotated_query, lut_scratch);
        data_range(lut_scratch, table_length_, vl_lut, vr_lut);
    }

    if (use_hacc) {
        delta_ = (vr_lut - vl_lut) / ((1 << kNumBitsHacc) - 1);
        quantize_entries(lut_u16_scratch, lut_scratch, table_length_, vl_lut, delta_);
        fastscan::transfer_lut_hacc(lut_u16_scratch, padded_dim, lut_.data());
    } else {
        delta_ = (vr_lut - vl_lut) / ((1 << kNumBits) - 1);
        // finite_lut is only set for float, the only type the uint8 kernels take.
        if constexpr (std::is_same_v<T, float>) {
            if (finite_lut) {
                fastscan::detail::quantize_lut_uint8(
                    lut_.data(), lut_scratch, table_length_, vl_lut, delta_
                );
            }
        }
        if (!finite_lut) {
            quantize_entries(lut_.data(), lut_scratch, table_length_, vl_lut, delta_);
        }
    }

    const size_t num_tables = table_length_ / 16;
    sum_vl_lut_ = vl_lut * static_cast<T>(num_tables);
}

template <typename T>
Lut<T>::Lut(const T* rotated_query, size_t padded_dim, bool use_hacc, Shape shape)
    : table_length_(shape.table_length), lut_(shape.storage_length) {
    std::vector<T> lut_values(shape.table_length);
    std::vector<uint16_t> lut_u16(use_hacc ? shape.table_length : 0);
    reset_with_shape(
        rotated_query, padded_dim, lut_values.data(), lut_u16.data(), use_hacc, shape
    );
}

template <typename T>
Lut<T>::Lut(const T* rotated_query, size_t padded_dim, bool use_hacc)
    : Lut(rotated_query, padded_dim, use_hacc, checked_shape(padded_dim, use_hacc)) {}

// The copy and move operations are written out: MSVC does not emit special members
// defaulted outside the class for explicit instantiations, and defaulting them inside
// the class would let consumers emit their own copies.
template <typename T>
Lut<T>::Lut(const Lut& other)
    : table_length_(other.table_length_)
    , lut_(other.lut_)
    , delta_(other.delta_)
    , sum_vl_lut_(other.sum_vl_lut_) {}

template <typename T>
Lut<T>::Lut(Lut&& other) noexcept
    : table_length_(other.table_length_)
    , lut_(std::move(other.lut_))
    , delta_(other.delta_)
    , sum_vl_lut_(other.sum_vl_lut_) {}

template <typename T>
Lut<T>& Lut<T>::operator=(const Lut& other) {
    // Copy the bytes before changing anything: some standard libraries free the old
    // buffer before allocating in vector copy assignment.
    std::vector<uint8_t> bytes(other.lut_);
    lut_.swap(bytes);
    table_length_ = other.table_length_;
    delta_ = other.delta_;
    sum_vl_lut_ = other.sum_vl_lut_;
    return *this;
}

template <typename T>
Lut<T>& Lut<T>::operator=(Lut&& other) noexcept {
    table_length_ = other.table_length_;
    lut_ = std::move(other.lut_);
    delta_ = other.delta_;
    sum_vl_lut_ = other.sum_vl_lut_;
    return *this;
}

template <typename T>
void Lut<T>::reset(
    const T* rotated_query,
    size_t padded_dim,
    T* lut_scratch,
    uint16_t* lut_u16_scratch,
    bool use_hacc
) {
    const Shape shape = checked_shape(padded_dim, use_hacc);
    reset_with_shape(
        rotated_query, padded_dim, lut_scratch, lut_u16_scratch, use_hacc, shape
    );
}

template class Lut<float>;
template class Lut<double>;

namespace fastscan {
template <>
void pack_lut<double>(
    size_t dim, const double* __restrict__ query, double* __restrict__ lut
) {
    size_t num_groups = dim >> 2;
    // Preserve +0 when the first selected coordinate is -0.
    volatile double zero = 0;
    for (size_t group = 0; group < num_groups; ++group) {
        lut[0] = zero;
        for (size_t j = 1; j < 16; ++j) {
            const size_t lowbit = j & (size_t{0} - j);
            lut[j] = lut[j - lowbit] + query[kPos[j]];
        }
        lut += 16;
        query += 4;
    }
}
}  // namespace fastscan
}  // namespace rabitqlib
