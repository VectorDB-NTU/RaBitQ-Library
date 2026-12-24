#ifndef RABITQ_TEST_IVF_SSD_TEST_ACCESS_HPP
#define RABITQ_TEST_IVF_SSD_TEST_ACCESS_HPP

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "ivf_ssd/engine.hpp"

namespace rabitqlib::ivf_ssd::detail {

// Matches the friend declaration in engine.hpp. Only this header defines it.
struct IvfSsdTestAccess {
    // Pass 64 to force wide IDs or 0 to choose the width by point count.
    static void force_id_bits(IvfSsd& index, unsigned bits) {
        index.forced_id_bits_ = bits;
    }

    // Exercise IDs above 2^32 - 1 with a small saved or loaded index.
    static void offset_ids(IvfSsd& index, uint64_t offset) {
        assert(index.phase_ == Phase::Stored);
        IdArray wide(64, index.ids_.size());
        for (size_t i = 0; i < wide.size(); ++i) {
            wide.set(i, index.ids_.get(i) + offset);
        }
        index.ids_ = std::move(wide);
    }

    static const Layout& layout(const IvfSsd& index) { return index.layout_; }
    static const ClusterTable& clusters(const IvfSsd& index) { return index.clusters_; }
    static const ByteStorage& codes(const IvfSsd& index) { return index.codes_; }
    static const IdArray& ids(const IvfSsd& index) { return index.ids_; }
    static const FloatStorage& centers(const IvfSsd& index) { return index.centers_; }
    static const FloatStorage& rotated_centers(const IvfSsd& index) {
        return index.rotated_centers_;
    }
    static const std::vector<float>& center_norms(const IvfSsd& index) {
        return index.center_norms_;
    }
    static const std::vector<float>& center_sqr_norms(const IvfSsd& index) {
        return index.center_sqr_norms_;
    }
    // Null until save or load.
    static const DirectFile* file(const IvfSsd& index) { return index.file_.get(); }
    static const Rotator<float>& rotator(const IvfSsd& index) { return *index.rotator_; }
    // Only available during collection.
    static const Collector* collector(const IvfSsd& index) {
        return index.collector_.get();
    }
};

// Byte offset in the companion for a valid cluster and record within it.
[[nodiscard]] inline uint64_t record_offset(
    const Layout& layout, const ClusterTable& clusters, size_t cluster, uint64_t record
) {
    const uint64_t unit = record / layout.records_per_read;
    const uint64_t slot = record % layout.records_per_read;
    return page_offset(clusters.first_pages[cluster] + unit * layout.pages_per_read) +
           slot * layout.record_bytes;
}

}  // namespace rabitqlib::ivf_ssd::detail

#endif  // RABITQ_TEST_IVF_SSD_TEST_ACCESS_HPP
