#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>

#include "rabitqlib/core/detail/simd/rotator_dispatch.hpp"
#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/core/types.hpp"  // IWYU pragma: export
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/space.hpp"  // IWYU pragma: keep (existing includers)

namespace rabitqlib {

namespace rotator_impl {
template <typename T>
class MatrixRotator;
class FhtKacRotator;
class FhtBlockRotator;
}  // namespace rotator_impl

// Reserved for the library's tests, which use it to wrap a rotator. Not part of the API.
struct RotatorTestAccess;

// A random orthogonal rotation from dim to padded_dim coordinates. Only the library's
// rotators implement it (choose_rotator, rotator_impl): the constructors are private, so
// a class derived from it cannot be constructed, and the rotators are final.
// Rotator<double> exists for MatrixRotator.
template <typename T>
class Rotator {
   public:
    virtual ~Rotator() = default;
    // data holds dim values; rotated_data receives padded_dim. They may be the same
    // buffer.
    virtual void rotate(const T* data, T* rotated_data) const = 0;
    virtual void load(std::ifstream&) = 0;
    virtual void save(std::ofstream&) const = 0;
    // data points to dump_bytes() bytes of rotation state, which load reads and save
    // writes. It is not a file name, unlike the argument of the index classes' load and
    // save.
    virtual void load(const char* data) = 0;
    virtual void save(char* data) const = 0;
    [[nodiscard]] virtual size_t dump_bytes() const = 0;
    [[nodiscard]] virtual RotatorType type() const = 0;
    [[nodiscard]] size_t dim() const { return dim_; }
    [[nodiscard]] size_t padded_dim() const { return padded_dim_; }
    // The output dimension, padded_dim().
    [[nodiscard]] size_t size() const { return padded_dim_; }

   private:
    friend class rotator_impl::MatrixRotator<T>;
    friend class rotator_impl::FhtKacRotator;
    friend class rotator_impl::FhtBlockRotator;
    friend struct RotatorTestAccess;

    Rotator() = default;
    Rotator(size_t dim, size_t padded_dim) : dim_(dim), padded_dim_(padded_dim) {}
    Rotator(const Rotator&) = default;
    Rotator& operator=(const Rotator&) = default;

    size_t dim_ = 0;
    size_t padded_dim_ = 0;
};

// Whether rotators of this type accept dim input coordinates: [64, 65536] for the FHT
// rotations and any positive dim for matrix rotation. False for an unknown type.
[[nodiscard]] bool supported_dim(RotatorType type, size_t dim);

namespace rotator_impl {

// The smallest padded dimension of at least dim that the type accepts.
size_t padding_requirement(size_t dim, RotatorType type);

// The padded dimension to use: padding_requirement(dim, type) when padded_dim is 0;
// otherwise padded_dim, which must be at least dim and padded for the type.
size_t checked_padded_dimension(size_t dim, RotatorType type, size_t padded_dim);

// Internal loading path: allocate storage, then restore the saved rotation before use.
struct AllocateOnly {};

template <typename T = float>
class MatrixRotator final : public Rotator<T> {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, double>,
        "MatrixRotator supports only float and double"
    );

   public:
    // The seed makes the matrix reproducible only with the same standard library
    // (std::normal_distribution) and build (QR rounding); persist it with save().
    explicit MatrixRotator(
        size_t dim, size_t padded_dim, uint32_t seed = std::random_device{}()
    );
    // Both this and the seeded constructor throw std::invalid_argument unless
    // 0 < dim <= padded_dim.
    MatrixRotator(size_t dim, size_t padded_dim, AllocateOnly);
    MatrixRotator() noexcept;
    MatrixRotator(const MatrixRotator& other);
    MatrixRotator& operator=(const MatrixRotator& other);
    // Declared only: rotator.cpp defines the members and instantiates both types, so no
    // compiler instantiates a virtual member from this header. clang-tidy 23 still
    // reports each one at the extern template declarations below, in every file that
    // includes this header (not in rotator.cpp, which instantiates them).
    // NOLINTBEGIN(portability-template-virtual-member-function)
    ~MatrixRotator() override;

    void load(std::ifstream& input) override;
    void save(std::ofstream& output) const override;
    void load(const char* data) override;
    void save(char* data) const override;
    [[nodiscard]] size_t dump_bytes() const override;
    [[nodiscard]] RotatorType type() const override;
    void rotate(const T* data, T* rotated_data) const override;
    // NOLINTEND(portability-template-virtual-member-function)

   private:
    // The first dim rows of a padded_dim x padded_dim orthogonal matrix, row-major.
    std::vector<T, memory::DefaultInitAlignedAllocator<T>> rand_mat_;
};

extern template class MatrixRotator<float>;
extern template class MatrixRotator<double>;

static inline void flip_sign(const uint8_t* flip, float* data, size_t dim) {
    simd::flip_sign(flip, data, dim);
}

class FhtKacRotator final : public Rotator<float> {
   public:
    static constexpr size_t kMaxDim = 65536;

    explicit FhtKacRotator(
        size_t dim, size_t padded_dim, uint32_t seed = std::random_device{}()
    );
    // Loading still accepts padded_dim beyond twice the transform window.
    FhtKacRotator(size_t dim, size_t padded_dim, AllocateOnly);
    FhtKacRotator() noexcept;
    FhtKacRotator(const FhtKacRotator& other);
    FhtKacRotator& operator=(const FhtKacRotator& other);
    ~FhtKacRotator() override;

    void load(std::ifstream& input) override;
    void save(std::ofstream& output) const override;
    void load(const char* data) override;
    void save(char* data) const override;
    [[nodiscard]] size_t dump_bytes() const override;
    [[nodiscard]] RotatorType type() const override;
    void rotate(const float* data, float* rotated_data) const override;

    static void kacs_walk(float* data, size_t len) { simd::kacs_walk(data, len); }

   private:
    std::vector<uint8_t> flip_;
    size_t trunc_dim_ = 0;
    float scale_factor_ = 0;
};

// FHT/block rotation (method 3 in docs/formats.md). Each of kRounds rounds flips signs and
// applies a normalized Walsh-Hadamard transform to every power-of-two block of padded_dim,
// largest first; a fixed stride permutation mixes the blocks between rounds. Unlike the
// FHT/Kac windows, every coordinate is transformed in every round for any padded_dim.
class FhtBlockRotator final : public Rotator<float> {
   public:
    static constexpr size_t kMaxDim = 65536;
    static constexpr size_t kRounds = 3;

    explicit FhtBlockRotator(
        size_t dim, size_t padded_dim, uint32_t seed = std::random_device{}()
    );
    FhtBlockRotator(size_t dim, size_t padded_dim, AllocateOnly);
    FhtBlockRotator(const FhtBlockRotator& other);
    FhtBlockRotator& operator=(const FhtBlockRotator& other);
    ~FhtBlockRotator() override;

    // The first odd number from floor(0.618034 * padded_dim) up that is coprime to
    // padded_dim.
    static size_t permutation_stride(size_t padded_dim);

    void load(std::ifstream& input) override;
    void save(std::ofstream& output) const override;
    void load(const char* data) override;
    void save(char* data) const override;
    [[nodiscard]] size_t dump_bytes() const override;
    [[nodiscard]] RotatorType type() const override;
    void rotate(const float* data, float* rotated_data) const override;

   private:
    std::vector<uint8_t> flip_;
    size_t stride_ = 0;
};

// A float rotator of this type with storage for a saved rotation, which load() must
// restore before use.
std::unique_ptr<Rotator<float>> make_rotator_for_loading(
    size_t dim, RotatorType type, size_t padded_dim
);
}  // namespace rotator_impl

// Return an owning pointer; wrap it in RAII and use size() for the output dimension.
// FHT/block (the default) and FHT/Kac support float; their seeds give the same rotation on
// every platform. FHT/Kac throws std::invalid_argument when padded_dim exceeds twice the
// largest power of two not above dim.
// Matrix rotation supports float/double; its seed reproduces the matrix only with
// the same standard library and build, so persist matrix rotators with save().
template <typename T>
Rotator<T>* choose_rotator(
    size_t /*dim*/,
    RotatorType /*type*/ = RotatorType::FhtBlockRotator,
    size_t /*padded_dim*/ = 0,
    uint32_t /*seed*/ = std::random_device{}()
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "choose_rotator supports only float and double"
    );
    return nullptr;
}

template <>
Rotator<float>* choose_rotator<float>(
    size_t dim, RotatorType type, size_t padded_dim, uint32_t seed
);
template <>
Rotator<double>* choose_rotator<double>(
    size_t dim, RotatorType type, size_t padded_dim, uint32_t seed
);
}  // namespace rabitqlib
