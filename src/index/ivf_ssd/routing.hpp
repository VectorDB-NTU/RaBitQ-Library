#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <vector>

#include "../format/format2.hpp"
#include "layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/types.hpp"

// Routers take rotated, unnormalized inputs. They compare against rotated centers for
// L2 and unit center directions for IP, so IP routing ranks clusters by cosine.
namespace rabitqlib::ivf_ssd::detail {

// A probed cluster and its routing distance:
// - METRIC_L2: ||q' - c'||; IRQ returns an estimate.
// - METRIC_IP, Flat and HNSW: 1 - <q', u_c>, with u_c the unit routing vector.
// - METRIC_IP, IRQ: an estimate of ||q' / |q'| - u_c||.
using Probe = AnnCandidate<float>;

// Per-worker scratch for route(); only the router that made it may use it.
class RoutingScratch {
   public:
    virtual ~RoutingScratch() = default;
};

// After construction, const operations may run concurrently.
class Router {
   public:
    virtual ~Router() = default;

    [[nodiscard]] virtual Routing routing() const = 0;
    // Inner clusters of IRQ routing; 0 for Flat and HNSW.
    [[nodiscard]] virtual size_t num_inner_clusters() const = 0;

    [[nodiscard]] virtual std::unique_ptr<RoutingScratch> make_scratch() const = 0;

    // Return nprobe clusters, nearest first, or throw std::runtime_error if too few
    // are reachable. Requires 1 <= nprobe <= num_clusters and inner_nprobe >= 1.
    // Only IRQ uses inner_nprobe and may scan more clusters to fill the result.
    virtual void route(
        const float* rotated_query,
        size_t nprobe,
        size_t inner_nprobe,
        RoutingScratch& scratch,
        std::vector<Probe>& probes
    ) const = 0;

    // Flat assigns exactly, HNSW uses nearest_centroid, and IRQ scans all inner clusters.
    virtual void assign(
        const float* rotated_points, size_t num_points, size_t num_threads, PID* cluster_ids
    ) const = 0;

    // Resident routing bytes charged to the build budget.
    [[nodiscard]] virtual uint64_t memory_bytes() const = 0;

    // The router must outlive its section writers. Flat has no sections.
    [[nodiscard]] virtual std::vector<index_detail::format2::SectionWrite>
    sections() const = 0;
};

// Normalize rotated centers only for METRIC_IP.
[[nodiscard]] std::vector<float> make_routing_vectors(
    const float* rotated_centers,
    size_t num_clusters,
    size_t padded_dim,
    MetricType metric,
    size_t num_threads
);

// The inner clusters of IRQ routing, in the rotated domain.
struct InnerClustering {
    size_t num_inner_clusters = 0;
    FloatStorage centroids;        // num_inner_clusters x padded_dim
    std::vector<PID> assignments;  // one per cluster
};

// The router copies the vectors it needs. Only IRQ requires and uses inner.
// A multithreaded HNSW build depends on scheduling.
[[nodiscard]] std::unique_ptr<Router> build_router(
    Routing routing,
    MetricType metric,
    const float* routing_vectors,
    size_t num_clusters,
    size_t padded_dim,
    const InnerClustering* inner,
    size_t num_threads
);

// After read_index checks the sections, load the router or rebuild Flat from the
// routing vectors. Pass the underlying stream as input. Inconsistent routing data
// raises FormatError.
[[nodiscard]] std::unique_ptr<Router> read_router(
    Routing routing,
    MetricType metric,
    const float* routing_vectors,
    size_t num_clusters,
    size_t padded_dim,
    size_t num_inner_clusters,
    index_detail::format2::Reader& reader,
    std::istream& input
);

}  // namespace rabitqlib::ivf_ssd::detail
