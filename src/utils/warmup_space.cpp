#include "rabitqlib/utils/warmup_space.hpp"

#include <cstddef>
#include <cstdint>

#include "rabitqlib/utils/bitops.hpp"

namespace rabitqlib::detail {

float ip_x0_q_impl(
    const uint64_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    size_t b_query
) {
    auto num_blk = padded_dim / 64;
    const auto* it_data = reinterpret_cast<const uint8_t*>(data);
    const auto* it_query = query;

    size_t ip = 0;
    size_t ppc = 0;

    for (size_t i = 0; i < num_blk; ++i) {
        const uint64_t x = bitops::load_word(it_data, sizeof(uint64_t));
        ppc += bitops::popcount64(x);

        for (size_t j = 0; j < b_query; ++j) {
            const uint64_t y = *it_query;
            ip += (bitops::popcount64(x & y) << j);
            ++it_query;
        }
        it_data += sizeof(uint64_t);
    }

    if (padded_dim % 64 != 0) {
        const uint64_t x = bitops::load_word(it_data, (padded_dim % 64) / 8);
        ppc += bitops::popcount64(x);
        for (size_t j = 0; j < b_query; ++j) {
            ip += (bitops::popcount64(x & *it_query) << j);
            ++it_query;
        }
    }

    return (delta * static_cast<float>(ip)) + (vl * static_cast<float>(ppc));
}

}  // namespace rabitqlib::detail
