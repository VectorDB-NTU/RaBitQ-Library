// Users cannot implement Rotator: each RABITQ_ROTATOR_CASE_* below derives from and
// constructs a Rotator, or derives from a library rotator, and must fail to compile
// (tests/CMakeLists.txt). Without a case, the file uses the library rotators through the
// interface and compiles.
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>

#include "rabitqlib/core/rotator.hpp"

namespace {

#if defined(RABITQ_ROTATOR_CASE_float_interface) || \
    defined(RABITQ_ROTATOR_CASE_double_interface)
#if defined(RABITQ_ROTATOR_CASE_float_interface)
using Value = float;
#else
using Value = double;
#endif
class UserRotator : public rabitqlib::Rotator<Value> {
   public:
    UserRotator() : rabitqlib::Rotator<Value>(64, 64) {}
    void rotate(const Value*, Value*) const override {}
    void load(std::ifstream&) override {}
    void save(std::ofstream&) const override {}
    void load(const char*) override {}
    void save(char*) const override {}
    [[nodiscard]] size_t dump_bytes() const override { return 0; }
    [[nodiscard]] rabitqlib::RotatorType type() const override {
        return rabitqlib::RotatorType::FhtBlockRotator;
    }
};
[[maybe_unused]] const UserRotator user_rotator;
#elif defined(RABITQ_ROTATOR_CASE_matrix)
class UserRotator : public rabitqlib::rotator_impl::MatrixRotator<float> {};
#elif defined(RABITQ_ROTATOR_CASE_fht_kac)
class UserRotator : public rabitqlib::rotator_impl::FhtKacRotator {};
#elif defined(RABITQ_ROTATOR_CASE_fht_block)
class UserRotator : public rabitqlib::rotator_impl::FhtBlockRotator {};
#else
[[maybe_unused]] size_t output_dimension(rabitqlib::RotatorType type, uint32_t seed) {
    const std::unique_ptr<rabitqlib::Rotator<float>> rotator(
        rabitqlib::choose_rotator<float>(64, type, 0, seed)
    );
    return rotator->padded_dim();
}
#endif

}  // namespace
