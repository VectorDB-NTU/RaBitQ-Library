#include "routing.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <istream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../clustering/kmeans_internal.hpp"
#include "../common/cosine.hpp"
#include "../common/parallel_for.hpp"
#include "../format/format2.hpp"
#include "../ivf/ivf_initializer.hpp"
#include "irq.hpp"
#include "persistence.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
namespace format2 = index_detail::format2;

// Reuse the IVF Flat and HNSW initializers with the distance conventions in routing.hpp.
class InitializerRouter final : public Router {
   public:
    InitializerRouter(
        Routing routing, MetricType metric, size_t num_clusters, size_t padded_dim
    )
        : routing_(routing)
        , metric_(metric)
        , num_clusters_(num_clusters)
        , padded_dim_(padded_dim) {
        if (routing == Routing::Flat) {
            initializer_ =
                std::make_unique<ivf::FlatInitializer>(padded_dim, num_clusters, metric);
        } else {
            initializer_ =
                std::make_unique<ivf::HNSWInitializer>(padded_dim, num_clusters, metric);
        }
    }

    // Flat can cache squared norms in double for repeated assignment calls.
    void build(const float* routing_vectors, size_t num_threads, bool assign_norms) {
        initializer_->add_vectors(routing_vectors, num_threads);
        if (routing_ == Routing::HNSW) {
            format2::CountingStream graph;
            initializer_->write(graph);
            graph_bytes_ = graph.count();
        } else if (assign_norms) {
            const float* vectors = initializer_->centroid(0);
            assign_norms_.resize(num_clusters_);
            index_detail::parallel_for(
                0, num_clusters_, num_threads, [&](size_t cluster, size_t /*thread*/) {
                    assign_norms_[cluster] = clustering::detail::l2norm_sqr_f64(
                        vectors + (cluster * padded_dim_), padded_dim_
                    );
                }
            );
        }
    }

    // The stored graph must contain the routing vectors.
    void read_graph(
        format2::Reader& reader, std::istream& input, const float* routing_vectors
    ) {
        const format2::Section& section = reader.require(kHnswRoutingSection);
        std::istream graph(input.rdbuf());
        graph.seekg(static_cast<std::streamoff>(section.offset));
        initializer_->read(graph, section.size);
        const size_t vector_bytes = padded_dim_ * sizeof(float);
        for (size_t cluster = 0; cluster < num_clusters_; ++cluster) {
            const float* stored = initializer_->centroid(static_cast<PID>(cluster));
            if (std::memcmp(
                    stored, routing_vectors + (cluster * padded_dim_), vector_bytes
                ) != 0) {
                throw FormatError(
                    "IVF-SSD HNSW routing graph does not hold the stored centroids"
                );
            }
        }
        graph_bytes_ = section.size;
    }

    [[nodiscard]] Routing routing() const override { return routing_; }
    [[nodiscard]] size_t num_inner_clusters() const override { return 0; }

    [[nodiscard]] std::unique_ptr<RoutingScratch> make_scratch() const override {
        // The initializers keep no per-query state.
        return std::make_unique<RoutingScratch>();
    }

    void route(
        const float* rotated_query,
        size_t nprobe,
        size_t /*inner_nprobe*/,
        RoutingScratch& /*scratch*/,
        std::vector<Probe>& probes
    ) const override {
        assert(nprobe != 0 && nprobe <= num_clusters_);
        // Only HNSW returns the farthest centroid first.
        initializer_->centroids_distances(rotated_query, nprobe, probes);
        if (routing_ == Routing::HNSW) {
            std::reverse(probes.begin(), probes.end());
        }
    }

    void assign(
        const float* rotated_points, size_t num_points, size_t num_threads, PID* cluster_ids
    ) const override {
        if (routing_ == Routing::HNSW) {
            index_detail::parallel_for(
                0, num_points, num_threads, [&](size_t row, size_t /*thread*/) {
                    cluster_ids[row] = initializer_->nearest_centroid(
                        rotated_points + (row * padded_dim_)
                    );
                }
            );
            return;
        }
        // Exact assignment in double breaks ties by lowest ID.
        const auto num_workers = static_cast<uint32_t>(resolve_num_threads(num_threads));
        std::vector<float> distances(num_points);
        clustering::detail::exact_assign(
            rotated_points,
            initializer_->centroid(0),
            num_points,
            padded_dim_,
            num_clusters_,
            metric_ == METRIC_IP,
            num_workers,
            cluster_ids,
            distances.data(),
            nullptr,
            assign_norms_.empty() ? nullptr : assign_norms_.data()
        );
    }

    [[nodiscard]] uint64_t memory_bytes() const override {
        if (routing_ == Routing::HNSW) {
            // Include both the graph and its cluster-to-node lookup.
            return graph_bytes_ + (num_clusters_ * sizeof(PID));
        }
        return (num_clusters_ * padded_dim_ * sizeof(float)) +
               (assign_norms_.size() * sizeof(double));
    }

    [[nodiscard]] std::vector<format2::SectionWrite> sections() const override {
        if (routing_ == Routing::Flat) {
            // Flat routing is rebuilt from the stored centroids.
            return {};
        }
        return {
            {kHnswRoutingSection,
             format2::kSectionRequired,
             graph_bytes_,
             [this](format2::SectionSink& sink) {
                 format2::SinkStream stream(sink);
                 initializer_->write(stream);
             }},
        };
    }

   private:
    Routing routing_;
    MetricType metric_;
    size_t num_clusters_;
    size_t padded_dim_;
    std::unique_ptr<ivf::Initializer> initializer_;
    uint64_t graph_bytes_ = 0;          // HNSW: bytes of the stored graph
    std::vector<double> assign_norms_;  // Flat: l2norm_sqr_f64 of each routing vector
};
}  // namespace

std::vector<float> make_routing_vectors(
    const float* rotated_centers,
    size_t num_clusters,
    size_t padded_dim,
    MetricType metric,
    size_t num_threads
) {
    assert(metric == METRIC_L2 || metric == METRIC_IP);
    if (metric == METRIC_IP) {
        return index_detail::normalized_rows(
            rotated_centers, num_clusters, padded_dim, num_threads
        );
    }
    return std::vector<float>(
        rotated_centers, rotated_centers + (num_clusters * padded_dim)
    );
}

std::unique_ptr<Router> build_router(
    Routing routing,
    MetricType metric,
    const float* routing_vectors,
    size_t num_clusters,
    size_t padded_dim,
    const InnerClustering* inner,
    size_t num_threads
) {
    switch (routing) {
        case Routing::Flat:
        case Routing::HNSW: {
            auto router = std::make_unique<InitializerRouter>(
                routing, metric, num_clusters, padded_dim
            );
            router->build(routing_vectors, num_threads, /*assign_norms=*/true);
            return router;
        }
        case Routing::IRQ: {
            assert(inner != nullptr);
            auto router = std::make_unique<IrqRouter>(metric, num_clusters, padded_dim);
            router->build(routing_vectors, *inner, num_threads);
            return router;
        }
    }
    throw std::invalid_argument("IVF-SSD routing must be Flat, HNSW or IRQ");
}

std::unique_ptr<Router> read_router(
    Routing routing,
    MetricType metric,
    const float* routing_vectors,
    size_t num_clusters,
    size_t padded_dim,
    size_t num_inner_clusters,
    index_detail::format2::Reader& reader,
    std::istream& input
) {
    // read_index has validated the inner cluster count and the set of sections.
    switch (routing) {
        case Routing::Flat:
        case Routing::HNSW: {
            auto router = std::make_unique<InitializerRouter>(
                routing, metric, num_clusters, padded_dim
            );
            if (routing == Routing::Flat) {
                // A loaded index adds no points, so it keeps no assignment norms.
                router->build(routing_vectors, 1, /*assign_norms=*/false);
            } else {
                router->read_graph(reader, input, routing_vectors);
            }
            return router;
        }
        case Routing::IRQ: {
            auto router = std::make_unique<IrqRouter>(metric, num_clusters, padded_dim);
            router->read(num_inner_clusters, reader);
            return router;
        }
    }
    throw FormatError("IVF-SSD index file has an unknown routing");
}

}  // namespace rabitqlib::ivf_ssd::detail
