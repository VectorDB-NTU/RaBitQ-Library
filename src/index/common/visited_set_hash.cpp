#include "visited_set_hash.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/memory.hpp"

namespace rabitqlib {
namespace {
uint32_t table_shift(size_t table_size) noexcept {
    assert(table_size >= 2 && (table_size & (table_size - 1)) == 0);
    uint32_t bits = 0;
    for (size_t n = table_size; n > 1; n >>= 1) {
        ++bits;
    }
    return 64U - bits;
}
}  // namespace

void HashBasedVisitedSet::initialize_table(size_t table_size) {
    assert(table_size >= 2 && (table_size & (table_size - 1)) == 0);
    // Allocate before updating metadata so failure preserves the previous table.
    std::vector<Slot, memory::AlignedAllocator<Slot>> replacement(table_size);
    table_.swap(replacement);
    mask_ = table_size - 1;
    count_ = 0;
    max_load_ = table_size / 2;
    epoch_ = 1;
    shift_ = table_shift(table_size);
}

void HashBasedVisitedSet::reset_epochs() noexcept {
    for (Slot& slot : table_) {
        slot.epoch = 0;
    }
    epoch_ = 1;
}

void HashBasedVisitedSet::grow_and_insert(PID internal_id) {
    const size_t old_size = table_.size();
    if (old_size == 0 || old_size > std::numeric_limits<size_t>::max() / 2) {
        throw std::length_error("HashBasedVisitedSet table size overflow");
    }
    const size_t new_size = old_size * 2;
    const size_t new_mask = new_size - 1;
    const uint32_t new_shift = table_shift(new_size);
    const uint32_t cur_epoch = epoch_;

    // Build the larger table before mutating members so bad_alloc leaves *this intact.
    std::vector<Slot, memory::AlignedAllocator<Slot>> replacement(new_size);
    Slot* dst = replacement.data();
    const auto insert_into = [&](PID id) {
        size_t idx =
            static_cast<size_t>((static_cast<uint64_t>(id) * kHashMultiplier) >> new_shift);
        while (dst[idx].epoch != 0) {
            idx = (idx + 1) & new_mask;
        }
        dst[idx] = Slot{id, 1};
    };
    for (const Slot& slot : table_) {
        if (slot.epoch == cur_epoch) {
            insert_into(slot.id);
        }
    }
    insert_into(internal_id);

    table_.swap(replacement);
    mask_ = new_mask;
    ++count_;
    max_load_ = new_size / 2;
    epoch_ = 1;
    shift_ = new_shift;
}

}  // namespace rabitqlib
