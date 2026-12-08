#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace rabitqlib {

// Lut is compiled in the library, in src/fastscan/lut.cpp, for float and double: a
// consumer file compiled with other ISA flags would otherwise emit its own weak copy
// of the table preparation, which the linker may then pick for every caller.
template <typename T>
class Lut {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, double>,
        "Lut supports only float and double"
    );

   private:
    struct Shape {
        size_t table_length;
        size_t storage_length;
    };

    [[nodiscard]] static Shape checked_shape(size_t padded_dim, bool use_hacc);

    size_t table_length_ = 0;
    std::vector<uint8_t> lut_;
    T delta_ = 0;
    T sum_vl_lut_ = 0;

    // Both entry points validate the shape once. Only this method manages owned
    // storage; numerical preparation below receives valid shape and scratch.
    void reset_with_shape(
        const T* rotated_query,
        size_t padded_dim,
        T* lut_scratch,
        uint16_t* lut_u16_scratch,
        bool use_hacc,
        Shape shape
    );

    void build_lut(
        const T* rotated_query,
        size_t padded_dim,
        T* lut_scratch,
        uint16_t* lut_u16_scratch,
        bool use_hacc
    );

    // Construct owned storage at its known size. Growing an initially empty
    // vector through reset adds work to every fresh query's preparation.
    Lut(const T* rotated_query, size_t padded_dim, bool use_hacc, Shape shape);

   public:
    explicit Lut() = default;
    explicit Lut(const T* rotated_query, size_t padded_dim, bool use_hacc = false);

    Lut(const Lut& other);
    Lut(Lut&& other) noexcept;
    // Copy assignment keeps the previous table if copying the bytes throws.
    Lut& operator=(const Lut& other);
    Lut& operator=(Lut&& other) noexcept;

    /**
     * Reinitialize owned LUT bytes while reusing their allocation. Scratch buffers
     * are borrowed only for this call and may be overwritten/released afterwards.
     * lut_scratch must contain padded_dim * 4 values of T; high-accuracy mode
     * additionally requires padded_dim * 4 uint16_t values in lut_u16_scratch.
     */
    void reset(
        const T* rotated_query,
        size_t padded_dim,
        T* lut_scratch,
        uint16_t* lut_u16_scratch = nullptr,
        bool use_hacc = false
    );

    // Empty (including moved-from) storage is not a prepared query.
    [[nodiscard]] size_t padded_dim() const { return lut_.empty() ? 0 : table_length_ / 4; }
    [[nodiscard]] bool use_hacc() const { return lut_.size() > table_length_; }

    [[nodiscard]] const uint8_t* lut() const { return lut_.data(); }
    [[nodiscard]] T delta() const { return delta_; }
    [[nodiscard]] T sum_vl() const { return sum_vl_lut_; }
};

extern template class Lut<float>;
extern template class Lut<double>;
}  // namespace rabitqlib
