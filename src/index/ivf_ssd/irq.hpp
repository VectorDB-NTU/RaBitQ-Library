#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../format/format2.hpp"
#include "layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/types.hpp"
#include "routing.hpp"

namespace rabitqlib::rabitqkmeans {
struct RaBitQKMeansParameters;
}

// IRQ searches a two-level IVF-RaBitQ index over the routing vectors. It scans selected
// inner clusters and keeps the nprobe candidates with the smallest estimated distances.
namespace rabitqlib::ivf_ssd::detail {

// With the sign bit, 9 bits per coordinate.
inline constexpr size_t kIrqExBits = 8;

// num_clusters / 1000, rounded and at least 1.
[[nodiscard]] size_t default_num_inner_clusters(size_t num_clusters);

// Train num_inner_clusters inner clusters on the routing vectors with `cp` and assign each
// vector to its nearest inner centroid.
[[nodiscard]] InnerClustering train_inner_clustering(
    const float* routing_vectors,
    size_t num_clusters,
    size_t padded_dim,
    size_t num_inner_clusters,
    MetricType metric,
    const rabitqkmeans::RaBitQKMeansParameters& cp
);

// Max-heap of refined centroids. Once full, reject ties at the cutoff.
class NearestClusters {
   public:
    // Empty, with room for `capacity` clusters (at least 1).
    void reset(size_t capacity);
    // The farthest distance kept once full, else the largest float.
    [[nodiscard]] float top_distance() const;
    void insert(PID cluster_id, float distance);
    // The kept clusters, ascending by distance. Reset before the next insert.
    [[nodiscard]] const std::vector<Probe>& sort();

   private:
    std::vector<Probe> heap_;
    size_t capacity_ = 0;
};

// Members are grouped by inner cluster in increasing cluster ID.
class IrqRouter final : public Router {
   public:
    // Call build or read before routing.
    IrqRouter(MetricType metric, size_t num_clusters, size_t padded_dim);

    // Encoding is independent of the worker count.
    void build(
        const float* routing_vectors, const InnerClustering& inner, size_t num_threads
    );

    // Read the two IRQ sections (docs/formats.md). Throws FormatError for invalid content.
    void read(size_t num_inner_clusters, index_detail::format2::Reader& reader);

    [[nodiscard]] Routing routing() const override { return Routing::IRQ; }
    [[nodiscard]] size_t num_inner_clusters() const override { return num_inner_clusters_; }
    [[nodiscard]] std::unique_ptr<RoutingScratch> make_scratch() const override;
    void route(
        const float* rotated_query,
        size_t nprobe,
        size_t inner_nprobe,
        RoutingScratch& scratch,
        std::vector<Probe>& probes
    ) const override;
    void assign(
        const float* rotated_points, size_t num_points, size_t num_threads, PID* cluster_ids
    ) const override;
    [[nodiscard]] uint64_t memory_bytes() const override;
    [[nodiscard]] std::vector<index_detail::format2::SectionWrite>
    sections() const override;

   private:
    MetricType metric_;
    size_t num_clusters_;
    size_t padded_dim_;
    size_t num_inner_clusters_ = 0;
    FloatStorage inner_centroids_;          // num_inner_clusters_ x padded_dim_
    std::vector<uint64_t> inner_sizes_;     // members per inner cluster
    std::vector<uint64_t> batch_offsets_;   // num_inner_clusters_ + 1 byte offsets
    std::vector<uint64_t> ex_offsets_;      // num_inner_clusters_ + 1 byte offsets
    std::vector<uint64_t> member_offsets_;  // num_inner_clusters_ + 1 member offsets
    std::vector<PID> members_;              // cluster IDs in inner-cluster order
    ByteStorage batch_data_;
    ByteStorage ex_data_;
};

}  // namespace rabitqlib::ivf_ssd::detail
