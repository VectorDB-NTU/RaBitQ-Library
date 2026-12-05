#include "rabitqlib/core/detail/rabitq_impl.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "rabitqlib/core/detail/eigen.hpp"
#include "rabitqlib/core/detail/random_matrix.hpp"
#include "rabitqlib/utils/bitops.hpp"

namespace rabitqlib::quant::rabitq_impl {

// Before 0.10 these bodies were inline in core/detail/rabitq_impl.hpp; they are
// unchanged.

void unpack_sign_bits(const uint8_t* packed, size_t dim, uint16_t* signs) {
    for (size_t start = 0; start < dim; start += 64) {
        const size_t width = std::min(size_t{64}, dim - start);
        const uint64_t word = bitops::load_word(packed + start / 8, width / 8);
        for (size_t i = 0; i < width; ++i) {
            signs[start + i] = static_cast<uint16_t>((word >> (width - 1 - i)) & 1U);
        }
    }
}

namespace ex_bits {

double const_scaling_factor(size_t dim, size_t ex_bits) {
    constexpr Eigen::Index kConstNum = 100;

    RowMajorArray<double> rand =
        rabitqlib::detail::random_gaussian_matrix<double>(kConstNum, dim, 42);

    rand = rand.rowwise().normalized().abs();

    double sum = 0;
    for (Eigen::Index j = 0; j < kConstNum; ++j) {
        sum += best_rescale_factor(&rand(j, 0), dim, ex_bits);
    }

    double t_const = sum / kConstNum;

    return t_const;
}

}  // namespace ex_bits
}  // namespace rabitqlib::quant::rabitq_impl
