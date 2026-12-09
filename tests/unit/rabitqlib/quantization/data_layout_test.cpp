#include "rabitqlib/core/data_layout.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/encoder.hpp"

namespace rabitqlib {
namespace {

float load_float(const char* data) {
    float value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

TEST(DataLayoutTest, ExtraCodeSizeRejectsOverflow) {
    const size_t max_size = std::numeric_limits<size_t>::max();
    EXPECT_EQ(ExDataMap<float>::data_bytes(max_size, 0), 0);
    EXPECT_THROW(ExDataMap<float>::data_bytes(max_size / 8 + 1, 8), std::length_error);
    EXPECT_EQ(ExDataMap<float>::data_bytes(max_size / 8, 8), max_size / 8 + 8);
}

TEST(DataLayoutTest, BaseCodeSizeRejectsOverflow) {
    const size_t max_size = std::numeric_limits<size_t>::max();
    for (size_t bits : {3U, 8U}) {
        try {
            (void)BaseDataMap<float>::data_bytes(max_size / bits + 1, bits);
            ADD_FAILURE() << "Expected std::length_error";
        } catch (const std::length_error& error) {
            EXPECT_STREQ(error.what(), "BaseDataMap storage size exceeds size_t");
        }
    }
    EXPECT_EQ(BaseDataMap<float>::data_bytes(max_size / 8, 8), max_size / 8 + 12);
    EXPECT_EQ(BaseDataMap<double>::data_bytes(max_size / 3, 3), max_size / 3 * 3 / 8 + 24);
    EXPECT_EQ(BaseDataMap<float>::data_bytes(max_size, 1), max_size / 8 + 12);
    EXPECT_EQ(BaseDataMap<float>::data_bytes(64, 0), 12);
}

TEST(DataLayoutTest, SingleCodeFactorsKeepPackedOffsetsOnUnalignedStorage) {
    constexpr size_t kDim = 64;
    constexpr size_t kBits = 3;
    constexpr size_t kCodeBytes = kDim * kBits / 8;

    constexpr size_t kExBytes = kCodeBytes + (2 * sizeof(float));
    alignas(float) std::array<char, kExBytes + 2> ex_storage{};
    char* ex_data = ex_storage.data() + 1;
    ASSERT_NE(
        reinterpret_cast<uintptr_t>(ex_data + kCodeBytes) % alignof(float), uintptr_t{0}
    );
    ExDataMap<float> ex(ex_data, kDim, kBits);
    ex.f_add_ex() = 6.25F;
    ex.f_rescale_ex() = -7.5F;
    ConstExDataMap<float> stored_ex(ex_data, kDim, kBits);
    EXPECT_FLOAT_EQ(stored_ex.f_add_ex(), 6.25F);
    EXPECT_FLOAT_EQ(stored_ex.f_rescale_ex(), -7.5F);
    EXPECT_FLOAT_EQ(load_float(ex_data + kCodeBytes), 6.25F);
    EXPECT_FLOAT_EQ(load_float(ex_data + kCodeBytes + sizeof(float)), -7.5F);

    constexpr size_t kBaseBytes = kCodeBytes + (3 * sizeof(float));
    alignas(float) std::array<char, kBaseBytes + 2> base_storage{};
    char* base_data = base_storage.data() + 1;
    ASSERT_NE(
        reinterpret_cast<uintptr_t>(base_data + kCodeBytes) % alignof(float), uintptr_t{0}
    );
    BaseDataMap<float> base(base_data, kDim, kBits);
    base.f_add() = 8.25F;
    base.f_rescale() = -9.5F;
    base.f_error() = 10.75F;
    ConstBaseDataMap<float> stored_base(base_data, kDim, kBits);
    EXPECT_FLOAT_EQ(stored_base.f_add(), 8.25F);
    EXPECT_FLOAT_EQ(stored_base.f_rescale(), -9.5F);
    EXPECT_FLOAT_EQ(stored_base.f_error(), 10.75F);
    EXPECT_FLOAT_EQ(load_float(base_data + kCodeBytes), 8.25F);
    EXPECT_FLOAT_EQ(load_float(base_data + kCodeBytes + sizeof(float)), -9.5F);
    EXPECT_FLOAT_EQ(load_float(base_data + kCodeBytes + (2 * sizeof(float))), 10.75F);

    constexpr size_t kBinCodeBytes = kDim / 8;
    constexpr size_t kBinBytes = kBinCodeBytes + (3 * sizeof(float));
    alignas(uint64_t) std::array<char, kBinBytes + 2> bin_storage{};
    char* bin_data = bin_storage.data() + 1;
    ASSERT_NE(reinterpret_cast<uintptr_t>(bin_data) % alignof(uint64_t), uintptr_t{0});
    ASSERT_NE(
        reinterpret_cast<uintptr_t>(bin_data + kBinCodeBytes) % alignof(float), uintptr_t{0}
    );
    BinDataMap<float> bin(bin_data, kDim);
    static_assert(std::is_same_v<decltype(bin.bin_code()), uint8_t*>);
    bin.bin_code()[0] = 0xa5;
    bin.f_add() = 11.25F;
    bin.f_rescale() = -12.5F;
    bin.f_error() = 13.75F;
    ConstBinDataMap<float> stored_bin(bin_data, kDim);
    static_assert(std::is_same_v<decltype(stored_bin.bin_code()), const uint8_t*>);
    EXPECT_EQ(stored_bin.bin_code()[0], uint8_t{0xa5});
    EXPECT_FLOAT_EQ(stored_bin.f_add(), 11.25F);
    EXPECT_FLOAT_EQ(stored_bin.f_rescale(), -12.5F);
    EXPECT_FLOAT_EQ(stored_bin.f_error(), 13.75F);
    EXPECT_FLOAT_EQ(load_float(bin_data + kBinCodeBytes), 11.25F);
    EXPECT_FLOAT_EQ(load_float(bin_data + kBinCodeBytes + sizeof(float)), -12.5F);
    EXPECT_FLOAT_EQ(load_float(bin_data + kBinCodeBytes + (2 * sizeof(float))), 13.75F);
}

TEST(DataLayoutTest, UnalignedSingleCodePreservesUint64PackedRepresentation) {
    constexpr size_t kDim = 64;
    constexpr size_t kCodeBytes = kDim / 8;
    constexpr size_t kDataBytes = kCodeBytes + (3 * sizeof(float));
    std::array<float, kDim> data{};
    std::array<float, kDim> centroid{};
    for (size_t i = 0; i < kDim; ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
        centroid[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25F;
    }

    uint64_t expected_code = 0;
    float expected_add = 0;
    float expected_rescale = 0;
    float expected_error = 0;
    quant::quantize_compact_one_bit(
        data.data(),
        centroid.data(),
        kDim,
        &expected_code,
        expected_add,
        expected_rescale,
        expected_error
    );

    alignas(uint64_t) std::array<char, kDataBytes + 1> storage{};
    char* packed = storage.data() + 1;
    ASSERT_NE(reinterpret_cast<uintptr_t>(packed) % alignof(uint64_t), uintptr_t{0});
    quant::quantize_compact_one_bit(data.data(), centroid.data(), kDim, packed);

    ConstBinDataMap<float> stored(packed, kDim);
    EXPECT_EQ(std::memcmp(stored.bin_code(), &expected_code, sizeof(expected_code)), 0);
    EXPECT_FLOAT_EQ(stored.f_add(), expected_add);
    EXPECT_FLOAT_EQ(stored.f_rescale(), expected_rescale);
    EXPECT_FLOAT_EQ(stored.f_error(), expected_error);
}

// Each code word type packs the same bytes as one_bit_compact_code_to_bytes with that
// word; quantize_compact_one_bit rejects other code pointers at compile time.
TEST(DataLayoutTest, CompactOneBitCodesDependOnlyOnTheWordSize) {
    static constexpr size_t kDim = 128;  // static: generic lambdas use it without capture
    std::array<float, kDim> data{};
    std::array<float, kDim> centroid{};
    for (size_t i = 0; i < kDim; ++i) {
        data[i] = static_cast<float>((i * 37) % 23) - 11.0F;
        centroid[i] = static_cast<float>(i % 5) * 0.25F;
    }
    const auto encode = [&](auto word) {
        using Word = decltype(word);
        std::array<Word, kDim / 8 / sizeof(Word)> code{};
        float add = 0;
        float rescale = 0;
        float error = 0;
        quant::quantize_compact_one_bit(
            data.data(), centroid.data(), kDim, code.data(), add, rescale, error
        );
        std::array<uint8_t, kDim / 8> bytes{};
        std::memcpy(bytes.data(), code.data(), bytes.size());
        return bytes;
    };
    const auto reference = [&](auto word) {
        using Word = decltype(word);
        std::array<uint8_t, kDim / 8> bytes{};
        float add = 0;
        float rescale = 0;
        float error = 0;
        quant::rabitq_impl::one_bit::one_bit_compact_code_to_bytes<float, Word>(
            data.data(), centroid.data(), kDim, bytes.data(), add, rescale, error
        );
        return bytes;
    };
    EXPECT_EQ(encode(uint8_t{}), reference(uint8_t{}));
    EXPECT_EQ(encode(uint16_t{}), reference(uint16_t{}));
    EXPECT_EQ(encode(uint32_t{}), reference(uint32_t{}));
    EXPECT_EQ(encode(uint64_t{}), reference(uint64_t{}));
    // Word size changes the layout, so the comparisons above are not vacuous.
    EXPECT_NE(encode(uint8_t{}), encode(uint64_t{}));
}

}  // namespace
}  // namespace rabitqlib
