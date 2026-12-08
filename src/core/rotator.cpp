#include "rabitqlib/core/rotator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ios>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "rabitqlib/core/detail/simd/matrix_dispatch.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "random_matrix_internal.hpp"
#include "rotator_traits.hpp"

// Eigen under a namespace of this file's own, as in the matrix backends
// (src/simd/matrix_kernels.hpp): a consumer that compiles Eigen with other ISA flags
// cannot emit a copy of the QR and products below for the linker to pick. This file
// must not include Eigen under its own name.
#define Eigen rabitqlib_eigen_rotator
#include "rabitqlib/third/Eigen/Core"
#include "rabitqlib/third/Eigen/QR"
#undef Eigen

namespace rabitqlib {
namespace {

namespace rotator_eigen = rabitqlib_eigen_rotator;
template <typename T>
using EigenMatrix = rotator_eigen::
    Matrix<T, rotator_eigen::Dynamic, rotator_eigen::Dynamic, rotator_eigen::RowMajor>;

const detail::RotatorTraits& traits_of(RotatorType type) {
    const detail::RotatorTraits* traits = detail::find_rotator_traits(type);
    if (traits == nullptr) {
        throw std::invalid_argument("Invalid rotator type in padding_requirement()");
    }
    return *traits;
}

// The dimensions an FHT rotator accepts, including saved ones with wide padding.
void check_fht_dimensions(
    const detail::RotatorTraits& traits, size_t dim, size_t padded_dim
) {
    if (!supported_dim(traits.type, dim) || padded_dim < dim ||
        padded_dim % traits.padding != 0 || padded_dim > traits.max_dim) {
        throw std::invalid_argument(
            std::string("Unsupported dimension for ") + traits.class_name
        );
    }
}

// Fill the sign bytes from the seed: the top byte of each mt19937 output. This mapping
// is frozen and portable, since the standard fixes mt19937's output sequence but not
// std::uniform_int_distribution's. GCC 11+ libstdc++'s
// uniform_int_distribution<int>(0, 255) yields these same bytes; older libstdc++
// occasionally drew different ones.
void fill_signs(std::vector<uint8_t>& flip, uint32_t seed) {
    std::mt19937 gen(seed);
    for (auto& i : flip) {
        i = static_cast<uint8_t>(gen() >> 24);
    }
}

void read_bytes(std::ifstream& input, void* data, size_t bytes) {
    input.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
}

void write_bytes(std::ofstream& output, const void* data, size_t bytes) {
    output.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

// The seeded MatrixRotator factors a padded_dim x padded_dim matrix; a padded_dim whose
// square Eigen cannot index raises std::bad_alloc before anything is allocated.
template <typename T>
size_t checked_qr_dimension(size_t padded_dim) {
    using Index = rotator_eigen::Index;
    constexpr auto kMax = static_cast<size_t>(std::numeric_limits<Index>::max());
    if (padded_dim != 0 && padded_dim > kMax / sizeof(T) / padded_dim) {
        throw std::bad_alloc();
    }
    return padded_dim;
}

template <typename R, typename T>
std::unique_ptr<Rotator<T>> make_rotator(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
) {
    if (seed.has_value()) {
        return std::make_unique<R>(dim, padded_dim, *seed);
    }
    return std::make_unique<R>(dim, padded_dim, rotator_impl::AllocateOnly{});
}

template <typename T>
Rotator<T>* create_rotator(size_t dim, RotatorType type, size_t padded_dim, uint32_t seed) {
    padded_dim = rotator_impl::checked_padded_dimension(dim, type, padded_dim);
    const detail::RotatorTraits& traits = traits_of(type);
    if constexpr (std::is_same_v<T, float>) {
        return traits.make_float(dim, padded_dim, seed).release();
    } else {
        if (traits.make_double == nullptr) {
            throw std::invalid_argument(
                std::string(traits.class_name) + " only supports float"
            );
        }
        return traits.make_double(dim, padded_dim, seed).release();
    }
}

}  // namespace

bool supported_dim(RotatorType type, size_t dim) {
    const detail::RotatorTraits* traits = detail::find_rotator_traits(type);
    return traits != nullptr && dim >= traits->min_dim && dim <= traits->max_dim;
}

namespace detail {

std::unique_ptr<Rotator<float>> make_matrix_rotator_float(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
) {
    return make_rotator<rotator_impl::MatrixRotator<float>, float>(dim, padded_dim, seed);
}

std::unique_ptr<Rotator<double>> make_matrix_rotator_double(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
) {
    return make_rotator<rotator_impl::MatrixRotator<double>, double>(dim, padded_dim, seed);
}

std::unique_ptr<Rotator<float>> make_fht_kac_rotator(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
) {
    return make_rotator<rotator_impl::FhtKacRotator, float>(dim, padded_dim, seed);
}

std::unique_ptr<Rotator<float>> make_fht_block_rotator(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
) {
    return make_rotator<rotator_impl::FhtBlockRotator, float>(dim, padded_dim, seed);
}

}  // namespace detail

namespace rotator_impl {

size_t padding_requirement(size_t dim, RotatorType type) {
    const size_t padding = traits_of(type).padding;
    if (dim > std::numeric_limits<size_t>::max() - (padding - 1)) {
        throw std::invalid_argument("Rotator dimension is too large to pad");
    }
    return round_up_to_multiple(dim, padding);
}

size_t checked_padded_dimension(size_t dim, RotatorType type, size_t padded_dim) {
    if (dim == 0) {
        throw std::invalid_argument("Rotator dimension must be positive");
    }
    if (padded_dim == 0) {
        padded_dim = padding_requirement(dim, type);
    }

    if (padded_dim < dim) {
        throw std::invalid_argument(
            "Padded rotator dimension must not be smaller than input"
        );
    }

    if (padded_dim != padding_requirement(padded_dim, type)) {
        throw std::invalid_argument("Invalid padded dimension for the rotator type");
    }

    return padded_dim;
}

std::unique_ptr<Rotator<float>> make_rotator_for_loading(
    size_t dim, RotatorType type, size_t padded_dim
) {
    padded_dim = checked_padded_dimension(dim, type, padded_dim);
    return traits_of(type).make_float(dim, padded_dim, std::nullopt);
}

// --- MatrixRotator ----------------------------------------------------------------

template <typename T>
MatrixRotator<T>::MatrixRotator(size_t dim, size_t padded_dim, uint32_t seed)
    : MatrixRotator(dim, checked_qr_dimension<T>(padded_dim), AllocateOnly{}) {
    EigenMatrix<T> rand(padded_dim, padded_dim);
    detail::fill_random_gaussian(rand.data(), padded_dim, padded_dim, seed);
    rotator_eigen::HouseholderQR<EigenMatrix<T>> qr(rand);
    EigenMatrix<T> q_inv =
        qr.householderQ()
            .transpose();  // The inverse of an orthogonal matrix is its transpose.

    // Householder Q alone is not Haar distributed (its determinant is fixed). Giving
    // column i of Q, row i of q_inv, the sign of R(i, i) makes it Haar (Mezzadri,
    // Notices AMS 2007, Section 5); only the copied rows matter.
    const auto r_diag = qr.matrixQR().diagonal();
    for (rotator_eigen::Index i = 0; i < static_cast<rotator_eigen::Index>(dim); ++i) {
        if (r_diag(i) < T(0)) {
            q_inv.row(i) *= T(-1);
        }
    }

    // the random matrix only need the first dim rows, since we just pad zeros for
    // the vector to be rotated to padded dimension
    if (!rand_mat_.empty()) {
        std::memcpy(rand_mat_.data(), q_inv.data(), sizeof(T) * dim * padded_dim);
    }
}

template <typename T>
MatrixRotator<T>::MatrixRotator(size_t dim, size_t padded_dim, AllocateOnly)
    : Rotator<T>(dim, padded_dim) {
    // The seeded constructor copies dim rows of a padded_dim x padded_dim matrix.
    if (dim == 0) {
        throw std::invalid_argument("Rotator dimension must be positive");
    }
    if (padded_dim < dim) {
        throw std::invalid_argument(
            "Padded rotator dimension must not be smaller than input"
        );
    }
    // Storage the vector cannot hold raises std::bad_alloc, as an allocation failure
    // does. (In Release builds the Eigen storage this replaced skipped its overflow check
    // and could allocate a wrapped, too small size.)
    if (padded_dim > rand_mat_.max_size() / dim) {
        throw std::bad_alloc();
    }
    rand_mat_.resize(dim * padded_dim);  // left uninitialized, as before
}

// Written out rather than defaulted: MSVC does not emit out-of-class defaulted members
// for the explicit instantiations below.
template <typename T>
MatrixRotator<T>::MatrixRotator() noexcept {}

template <typename T>
MatrixRotator<T>::MatrixRotator(const MatrixRotator& other)
    : Rotator<T>(other), rand_mat_(other.rand_mat_) {}

template <typename T>
MatrixRotator<T>& MatrixRotator<T>::operator=(const MatrixRotator& other) {
    // Copy the matrix first: a failed copy leaves this rotator unchanged.
    std::vector<T, memory::DefaultInitAlignedAllocator<T>> copy(other.rand_mat_);
    rand_mat_.swap(copy);
    Rotator<T>::operator=(other);
    return *this;
}

template <typename T>
MatrixRotator<T>::~MatrixRotator() {}

template <typename T>
void MatrixRotator<T>::load(std::ifstream& input) {
    read_bytes(input, rand_mat_.data(), MatrixRotator::dump_bytes());
}

template <typename T>
void MatrixRotator<T>::save(std::ofstream& output) const {
    write_bytes(output, rand_mat_.data(), MatrixRotator::dump_bytes());
}

template <typename T>
void MatrixRotator<T>::load(const char* data) {
    std::memcpy(rand_mat_.data(), data, MatrixRotator::dump_bytes());
}

template <typename T>
void MatrixRotator<T>::save(char* data) const {
    std::memcpy(data, rand_mat_.data(), MatrixRotator::dump_bytes());
}

template <typename T>
size_t MatrixRotator<T>::dump_bytes() const {
    return sizeof(T) * this->dim() * this->padded_dim();
}

template <typename T>
RotatorType MatrixRotator<T>::type() const {
    return RotatorType::MatrixRotator;
}

template <typename T>
void MatrixRotator<T>::rotate(const T* data, T* rotated_data) const {
    const size_t dim = this->dim();
    const size_t padded_dim = this->padded_dim();
    if constexpr (std::is_same_v<T, float>) {
        // Match Eigen's alias-safe assignment: callers may rotate in place.
        std::vector<float> result(padded_dim);
        simd::matrix_product(data, rand_mat_.data(), result.data(), 1, dim, padded_dim);
        std::copy(result.begin(), result.end(), rotated_data);
    } else {
        using Index = rotator_eigen::Index;
        const rotator_eigen::Map<const EigenMatrix<T>> v(data, 1, static_cast<Index>(dim));
        const rotator_eigen::Map<const EigenMatrix<T>, rotator_eigen::Aligned64> matrix(
            rand_mat_.data(), static_cast<Index>(dim), static_cast<Index>(padded_dim)
        );
        rotator_eigen::Map<EigenMatrix<T>> rv(
            rotated_data, 1, static_cast<Index>(padded_dim)
        );
        rv = v * matrix;
    }
}

template class MatrixRotator<float>;
template class MatrixRotator<double>;

// --- FhtKacRotator ----------------------------------------------------------------

FhtKacRotator::FhtKacRotator(size_t dim, size_t padded_dim, uint32_t seed)
    : FhtKacRotator(dim, padded_dim, AllocateOnly{}) {
    // Beyond twice the transform window, some coordinates are never transformed.
    // Loading (AllocateOnly) still accepts such saved rotations.
    if (padded_dim > 2 * trunc_dim_) {
        throw std::invalid_argument(
            "FhtKacRotator padded_dim must be at most twice the largest power of two "
            "not above dim"
        );
    }
    fill_signs(flip_, seed);
}

FhtKacRotator::FhtKacRotator(size_t dim, size_t padded_dim, AllocateOnly)
    : Rotator<float>(dim, padded_dim) {
    const detail::RotatorTraits& traits = traits_of(RotatorType::FhtKacRotator);
    check_fht_dimensions(traits, dim, padded_dim);
    flip_.resize(detail::rotator_body_bytes(traits, 1, dim, padded_dim).value());
    size_t bottom_log_dim = floor_log2(dim);
    trunc_dim_ = size_t{1} << bottom_log_dim;
    scale_factor_ = 1.0F / std::sqrt(static_cast<float>(trunc_dim_));
}

FhtKacRotator::FhtKacRotator() noexcept = default;

FhtKacRotator::FhtKacRotator(const FhtKacRotator& other) = default;

FhtKacRotator& FhtKacRotator::operator=(const FhtKacRotator& other) {
    // Copy the signs first: a failed copy leaves this rotator unchanged. Not
    // flip_ = other.flip_, which libc++ and the MSVC STL implement by freeing the old
    // storage before allocating the new.
    std::vector<uint8_t> copy(other.flip_);
    flip_.swap(copy);
    Rotator<float>::operator=(other);
    trunc_dim_ = other.trunc_dim_;
    scale_factor_ = other.scale_factor_;
    return *this;
}

FhtKacRotator::~FhtKacRotator() = default;

void FhtKacRotator::load(std::ifstream& input) {
    read_bytes(input, flip_.data(), FhtKacRotator::dump_bytes());
}

void FhtKacRotator::save(std::ofstream& output) const {
    write_bytes(output, flip_.data(), FhtKacRotator::dump_bytes());
}

void FhtKacRotator::load(const char* data) {
    std::memcpy(flip_.data(), data, FhtKacRotator::dump_bytes());
}

void FhtKacRotator::save(char* data) const {
    std::memcpy(data, flip_.data(), FhtKacRotator::dump_bytes());
}

size_t FhtKacRotator::dump_bytes() const { return sizeof(uint8_t) * flip_.size(); }

RotatorType FhtKacRotator::type() const { return RotatorType::FhtKacRotator; }

void FhtKacRotator::rotate(const float* data, float* rotated_data) const {
    simd::fht_rotate(
        data, rotated_data, dim(), padded_dim(), trunc_dim_, scale_factor_, flip_.data()
    );
}

// --- FhtBlockRotator --------------------------------------------------------------

FhtBlockRotator::FhtBlockRotator(size_t dim, size_t padded_dim, uint32_t seed)
    : FhtBlockRotator(dim, padded_dim, AllocateOnly{}) {
    fill_signs(flip_, seed);  // the FHT/Kac mapping
}

FhtBlockRotator::FhtBlockRotator(size_t dim, size_t padded_dim, AllocateOnly)
    : Rotator<float>(dim, padded_dim) {
    const detail::RotatorTraits& traits = traits_of(RotatorType::FhtBlockRotator);
    check_fht_dimensions(traits, dim, padded_dim);
    flip_.resize(detail::rotator_body_bytes(traits, 1, dim, padded_dim).value());
    stride_ = permutation_stride(padded_dim);
}

FhtBlockRotator::FhtBlockRotator(const FhtBlockRotator& other) = default;

FhtBlockRotator& FhtBlockRotator::operator=(const FhtBlockRotator& other) {
    // Copy the signs first, as FhtKacRotator does.
    std::vector<uint8_t> copy(other.flip_);
    flip_.swap(copy);
    Rotator<float>::operator=(other);
    stride_ = other.stride_;
    return *this;
}

FhtBlockRotator::~FhtBlockRotator() = default;

size_t FhtBlockRotator::permutation_stride(size_t padded_dim) {
    size_t stride =
        static_cast<size_t>(static_cast<uint64_t>(padded_dim) * 618034 / 1000000) | 1U;
    while (std::gcd(stride, padded_dim) != 1) {
        stride += 2;
    }
    return stride;
}

void FhtBlockRotator::load(std::ifstream& input) {
    read_bytes(input, flip_.data(), FhtBlockRotator::dump_bytes());
}

void FhtBlockRotator::save(std::ofstream& output) const {
    write_bytes(output, flip_.data(), FhtBlockRotator::dump_bytes());
}

void FhtBlockRotator::load(const char* data) {
    std::memcpy(flip_.data(), data, FhtBlockRotator::dump_bytes());
}

void FhtBlockRotator::save(char* data) const {
    std::memcpy(data, flip_.data(), FhtBlockRotator::dump_bytes());
}

size_t FhtBlockRotator::dump_bytes() const { return sizeof(uint8_t) * flip_.size(); }

RotatorType FhtBlockRotator::type() const { return RotatorType::FhtBlockRotator; }

void FhtBlockRotator::rotate(const float* data, float* rotated_data) const {
    simd::fht_block_rotate(data, rotated_data, dim(), padded_dim(), stride_, flip_.data());
}

}  // namespace rotator_impl

template <>
Rotator<float>* choose_rotator<float>(
    size_t dim, RotatorType type, size_t padded_dim, uint32_t seed
) {
    return create_rotator<float>(dim, type, padded_dim, seed);
}

template <>
Rotator<double>* choose_rotator<double>(
    size_t dim, RotatorType type, size_t padded_dim, uint32_t seed
) {
    return create_rotator<double>(dim, type, padded_dim, seed);
}

}  // namespace rabitqlib
