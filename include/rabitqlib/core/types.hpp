#pragma once

#include <cstdint>

namespace rabitqlib {
enum ScalarQuantizerType : uint8_t { RECONSTRUCTION, UNBIASED_ESTIMATION, PLAIN };
// The ordinals are frozen: legacy IVF and SymphonyQG files store the raw byte, and
// downstream projects persist it in their own files. Append new types at the end and
// never renumber or reuse a value.
enum class RotatorType : uint8_t { MatrixRotator, FhtKacRotator, FhtBlockRotator };
static_assert(sizeof(RotatorType) == 1, "RotatorType is persisted as one byte");
static_assert(static_cast<uint8_t>(RotatorType::MatrixRotator) == 0, "frozen ordinal");
static_assert(static_cast<uint8_t>(RotatorType::FhtKacRotator) == 1, "frozen ordinal");
static_assert(static_cast<uint8_t>(RotatorType::FhtBlockRotator) == 2, "frozen ordinal");

namespace quant {
struct RabitqConfig {
    double t_const = -1;
    explicit RabitqConfig() = default;
};
}  // namespace quant
}  // namespace rabitqlib
