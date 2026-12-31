// This code is modified based on NGT from Yahoo Japan
// https://github.com/yahoojapan/NGT
//
// Copyright (C) 2015 Yahoo Japan Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/memory.hpp"

namespace rabitqlib {
struct HashBasedVisitedSetTestAccess;

class HashBasedVisitedSet {
   public:
    static constexpr size_t kNoSizeHint = std::numeric_limits<size_t>::max();

   private:
    friend struct HashBasedVisitedSetTestAccess;
    struct alignas(8) Slot {
        PID id = 0;
        uint32_t epoch = 0;
    };

    static constexpr uint64_t kHashMultiplier = 0x9E3779B97F4A7C15ULL;

    std::vector<Slot, memory::AlignedAllocator<Slot>> table_;
    size_t mask_ = 0;
    size_t count_ = 0;
    size_t max_load_ = 0;
    uint32_t epoch_ = 1;
    uint32_t shift_ = 0;

    [[nodiscard]] size_t hash_slot(PID value) const noexcept {
        return static_cast<size_t>(
            (static_cast<uint64_t>(value) * kHashMultiplier) >> shift_
        );
    }

    // Keep table growth and epoch wrap-around out-of-line in visited_set_hash.cpp so
    // ISA-specific HNSW search translation units never instantiate container allocation
    // or cold reset loops.
    void grow_and_insert(PID internal_id);
    void reset_epochs() noexcept;
    void initialize_table(size_t table_size);

   public:
    HashBasedVisitedSet() = default;
    ~HashBasedVisitedSet() = default;

    HashBasedVisitedSet(const HashBasedVisitedSet&) = default;
    HashBasedVisitedSet& operator=(const HashBasedVisitedSet& other) {
        if (this != &other) {
            // Allocate before publishing so failure preserves the previous table.
            *this = HashBasedVisitedSet(other);
        }
        return *this;
    }
    HashBasedVisitedSet(HashBasedVisitedSet&&) noexcept = default;
    HashBasedVisitedSet& operator=(HashBasedVisitedSet&&) noexcept = default;

    explicit HashBasedVisitedSet(size_t num_elements, size_t size_hint = kNoSizeHint) {
        initialize(num_elements, size_hint);
    }

    void initialize(size_t num_elements, size_t size_hint = kNoSizeHint) {
        const size_t size = std::min(num_elements, size_hint);
        size_t bit_size = 0;
        size_t bit = size;
        while (bit != 0) {
            ++bit_size;
            bit >>= 1;
        }
        // Keep the initial table sublinear in the ID space while avoiding early resizes.
        const size_t bucket_size = static_cast<size_t>(1) << ((bit_size + 4) / 2 + 4);
        initialize_table(bucket_size);
    }

    void clear() {
        count_ = 0;
        if (++epoch_ == 0) {
            reset_epochs();
        }
    }

    [[nodiscard]] bool initialized() const noexcept { return !table_.empty(); }

    [[nodiscard]] bool get(PID internal_id) const {
        const uint32_t cur_epoch = epoch_;
        const size_t mask = mask_;
        const Slot* slots = table_.data();
        size_t idx = hash_slot(internal_id);
        while (true) {
            const Slot slot = slots[idx];
            if (slot.epoch != cur_epoch) {
                return false;
            }
            if (slot.id == internal_id) {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    // Return true if internal_id is already present; otherwise mark it and return false.
    bool test_and_set(PID internal_id) {
        const uint32_t cur_epoch = epoch_;
        const size_t mask = mask_;
        Slot* slots = table_.data();
        size_t idx = hash_slot(internal_id);
        while (true) {
            Slot& slot = slots[idx];
            if (slot.epoch != cur_epoch) {
                if (count_ >= max_load_) {
                    grow_and_insert(internal_id);
                    return false;
                }
                slot.id = internal_id;
                slot.epoch = cur_epoch;
                ++count_;
                return false;
            }
            if (slot.id == internal_id) {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    void set(PID internal_id) { static_cast<void>(test_and_set(internal_id)); }
};
}  // namespace rabitqlib
