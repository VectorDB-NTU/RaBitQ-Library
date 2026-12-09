#pragma once

#include <cstddef>

#include "rabitqlib/index/types.hpp"

namespace rabitqlib::ivf {

// Non-owning view of one IVF cluster's codes, reranking data and point IDs.
class Cluster {
   private:
    friend class IVF;

    size_t num_stored_points_;    // Number of points in this cluster
    char* batch_data_ = nullptr;  // RaBitQ code and factors
    char* ex_data_ = nullptr;     // Extra-bit codes/factors or original float32 vectors
    PID* ids_ = nullptr;          // PID of each point

    // The owning index refreshes only views whose storage or count changed.
    void reset(
        size_t num_stored_points, char* batch_data, char* ex_data, PID* ids
    ) noexcept {
        num_stored_points_ = num_stored_points;
        batch_data_ = batch_data;
        ex_data_ = ex_data;
        ids_ = ids;
    }

   public:
    explicit Cluster(size_t num_stored_points, char* batch_data, char* ex_data, PID* ids);
    Cluster(const Cluster&) = default;
    Cluster(Cluster&&) noexcept = default;
    Cluster& operator=(const Cluster&) = delete;
    Cluster& operator=(Cluster&&) = delete;
    ~Cluster() = default;

    // Writing requires a non-const view; IVF::search and other readers get const data.
    [[nodiscard]] char* batch_data() { return batch_data_; }
    [[nodiscard]] const char* batch_data() const { return batch_data_; }

    [[nodiscard]] char* ex_data() { return ex_data_; }
    [[nodiscard]] const char* ex_data() const { return ex_data_; }

    [[nodiscard]] PID* ids() { return ids_; }
    [[nodiscard]] const PID* ids() const { return ids_; }

    // IVF::add updates the count only when a batch commits, so until then it is the
    // old size, which a failed add shrinks storage back to.
    [[nodiscard]] size_t num() const { return num_stored_points_; }
};

inline Cluster::Cluster(size_t num_stored_points, char* batch_data, char* ex_data, PID* ids)
    : num_stored_points_(num_stored_points)
    , batch_data_(batch_data)
    , ex_data_(ex_data)
    , ids_(ids) {}

}  // namespace rabitqlib::ivf
