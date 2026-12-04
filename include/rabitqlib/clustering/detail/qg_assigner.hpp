#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/detail/parallel_exception.hpp"
#include "rabitqlib/index/detail/visited_set.hpp"
#include "rabitqlib/index/symqg/detail/search_scratch.hpp"
#include "rabitqlib/index/symqg/qg.hpp"
#include "rabitqlib/index/symqg/qg_builder.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"

// The SymphonyQG centroid-graph assigner shared by QGKMeans and QGEMeans.
namespace rabitqlib::clustering::detail {

// Padded dimensions from which assignment caches each query's sum of coordinates.
constexpr size_t kMinQuerySumDim = 512;

// Most centroids one search returns: the nearest, and the second for QGEMeans'
// removal costs.
constexpr uint32_t kMaxQGResults = 2;

// Settings that determine a centroid graph and its search results.
struct QGGraphSettings {
    uint32_t max_degree;
    uint32_t ef_construction;
    uint32_t ef_search;
    uint32_t graph_build_iterations;
    uint32_t num_threads = 0;
    uint32_t seed = 42;
    MetricType metric_type = METRIC_L2;
    // QG's own storage argument, which is 0 for raw float32.
    uint32_t quantization_bits = 0;
    // Centroids each search returns, 1 or 2.
    uint32_t results = 1;

    [[nodiscard]] bool operator==(const QGGraphSettings& other) const {
        return max_degree == other.max_degree && ef_construction == other.ef_construction &&
               ef_search == other.ef_search &&
               graph_build_iterations == other.graph_build_iterations &&
               num_threads == other.num_threads && seed == other.seed &&
               metric_type == other.metric_type &&
               quantization_bits == other.quantization_bits && results == other.results;
    }
};

// Checks the centroid-graph settings; component prefixes the error messages.
inline void validate_graph_parameters(
    const char* component, size_t d, size_t k, const QGGraphSettings& settings
) {
    if (d < 64 || d > rotator_impl::FhtKacRotator::kMaxDim) {
        throw std::invalid_argument(
            std::string(component) +
            " currently requires dimensions in the range [64, 65536]"
        );
    }
    if (settings.max_degree == 0 || settings.max_degree % fastscan::kBatchSize != 0) {
        throw std::invalid_argument(
            std::string(component) + " max_degree must be a positive multiple of 32"
        );
    }
    if (k <= settings.max_degree) {
        throw std::invalid_argument(
            std::string(component) + " requires more centroids than max_degree"
        );
    }
    if (settings.ef_construction == 0 || settings.ef_search == 0) {
        throw std::invalid_argument(
            std::string(component) + " ef_construction and ef_search must be positive"
        );
    }
    // A search pool smaller than its result count is rejected by the graph.
    if (settings.ef_search < settings.results) {
        throw std::invalid_argument(
            std::string(component) + " ef_search must be at least " +
            std::to_string(settings.results)
        );
    }
    if (settings.graph_build_iterations == 0) {
        throw std::invalid_argument(
            std::string(component) + " graph_build_iterations must be positive"
        );
    }
}

// Per-point query sums for repeated searches of the same input vectors. Either
// owns storage for one training call or borrows caller storage. State is
// read-only while workers run.
class QuerySumCache {
    enum class State { Disabled, Pending, Ready };
    State state_ = State::Disabled;
    std::vector<float> storage_;
    float* values_ = nullptr;

   public:
    // Owns storage, allocated by prepare(), when reused and padded_dim is large enough.
    QuerySumCache(size_t padded_dim, bool reused) {
        if (reused && padded_dim >= kMinQuerySumDim) {
            state_ = State::Pending;
        }
    }

    QuerySumCache(float* values, bool ready) : values_(values) {
        if (values != nullptr) {
            state_ = ready ? State::Ready : State::Pending;
        }
    }

    QuerySumCache(const QuerySumCache&) = delete;
    QuerySumCache& operator=(const QuerySumCache&) = delete;

    // Allocates owned storage for n points. Training keeps n and the
    // input/rotation fixed throughout this lifetime.
    void prepare(size_t n) {
        if (state_ == State::Pending && values_ == nullptr) {
            storage_.resize(n);
            values_ = storage_.data();
        }
    }

    [[nodiscard]] const float* cached(size_t i) const {
        return state_ == State::Ready ? values_ + i : nullptr;
    }

    void store(size_t i, float value) const {
        if (state_ == State::Pending) {
            values_[i] = value;
        }
    }

    // Commit only after every worker and the caller's state update succeed.
    void complete() {
        if (state_ == State::Pending) {
            state_ = State::Ready;
        }
    }
};

/**
 * Builds a SymphonyQG over a fixed number of centroids and finds each vector's
 * nearest centroid, and optionally the second nearest. The graph allocation and
 * per-thread search scratch are reused between calls; assign_with_cache() uses
 * the previous assignment as the next call's search hint.
 */
class QGAssigner {
   public:
    // component prefixes the error messages.
    QGAssigner(size_t d, size_t k, const QGGraphSettings& settings, const char* component)
        : dim_(d), num_clusters_(k), settings_(settings) {
        if (settings.num_threads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("QGAssigner num_threads must fit in an OpenMP int");
        }
        validate_graph_parameters(component, d, k, settings);
        // Cosine belongs to the indexes, which normalize vectors; the assigner's exact
        // distances are raw L2 or inner product.
        validate_metric_type(settings.metric_type);
        // Quantized searches rerank only the nearest centroid.
        assert(settings.results == 1 || settings.quantization_bits == 0);
        assert(settings.results >= 1 && settings.results <= kMaxQGResults);
        num_workers_ = static_cast<uint32_t>(resolve_num_threads(settings.num_threads));

        graph_ = std::make_unique<symqg::QuantizedGraph<float>>(
            num_clusters_,
            dim_,
            settings.max_degree,
            settings.metric_type,
            RotatorType::FhtBlockRotator,
            settings.quantization_bits,
            settings.seed
        );
        graph_->set_ef(settings.ef_search);
        scratch_ = make_scratch();
    }

    [[nodiscard]] size_t padded_dim() const { return graph_->padded_dim(); }

    void clear_hints() { previous_assignments_.clear(); }

    void rebuild_centroid_graph(const float* centroids) {
        if (builder_) {
            builder_->reset(centroids);
        } else {
            // Centroid graphs have much less work than the training-vector batch.
            // Amortize their short phases without reducing assignment parallelism.
            constexpr size_t kMinVerticesPerBuildThread = 128;
            const size_t build_threads = std::min<size_t>(
                num_workers_,
                std::max<size_t>(1, num_clusters_ / kMinVerticesPerBuildThread)
            );
            builder_ = std::make_unique<symqg::QGBuilder>(
                *graph_,
                settings_.ef_construction,
                centroids,
                build_threads,
                symqg::QGInitialization::PiPNN,
                settings_.seed,
                true
            );
        }
        if (settings_.graph_build_iterations == 1) {
            builder_->build();
        } else {
            builder_->build(settings_.graph_build_iterations);
        }
    }

    // Moves the built graph's vertices to centroids, keeping its edges.
    void refresh_centroid_graph(const float* centroids) {
        if (!builder_) {
            throw std::logic_error("QGAssigner refresh requires a built centroid graph");
        }
        builder_->refresh(centroids);
    }

    // Rebuilds the graph over centroids and assigns all n points, hinted by the
    // previous call's assignments when it had the same n.
    void assign_with_cache(
        const float* centroids,
        const float* x,
        size_t n,
        PID* assignments,
        float* distances,
        QuerySumCache& query_sums
    ) {
        if (centroids == nullptr || x == nullptr || assignments == nullptr ||
            distances == nullptr) {
            throw std::invalid_argument(
                "QGAssigner input and output pointers must not be null"
            );
        }

        if (n > static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / dim_) {
            throw std::invalid_argument("QGAssigner input dimensions overflow ptrdiff_t");
        }

        rebuild_centroid_graph(centroids);

        // Stable grouping changes only the order of independent full searches.
        std::vector<uint32_t> query_order;
        if (previous_assignments_.size() == n &&
            n <= std::numeric_limits<uint32_t>::max()) {
            query_order.resize(n);
            std::vector<size_t> offsets(num_clusters_ + 1, 0);
            for (PID cluster_id : previous_assignments_) {
                ++offsets[cluster_id + 1];
            }
            std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
            for (size_t point = 0; point < n; ++point) {
                query_order[offsets[previous_assignments_[point]]++] =
                    static_cast<uint32_t>(point);
            }
        }
        search_points(
            centroids,
            x,
            n,
            query_order.empty() ? nullptr : query_order.data(),
            nullptr,
            previous_assignments_.size() == n ? previous_assignments_.data() : nullptr,
            assignments,
            distances,
            nullptr,
            query_sums,
            scratch_
        );

        previous_assignments_.assign(assignments, assignments + n);
        query_sums.complete();
    }

    // Requires a graph built from centroids. Uses no hints or query-sum cache
    // and allocates its own scratch, so concurrent calls only read the graph.
    void search_built_graph(
        const float* centroids, const float* x, size_t n, PID* assignments, float* distances
    ) const {
        const auto scratch = make_scratch();
        const QuerySumCache query_sums(nullptr, false);
        search_points(
            centroids,
            x,
            n,
            nullptr,
            nullptr,
            nullptr,
            assignments,
            distances,
            nullptr,
            query_sums,
            scratch
        );
    }

    // Searches rows[i] (row i when rows is null) of x for output i with this
    // assigner's scratch; see search_points.
    void search_rows(
        const float* centroids,
        const float* x,
        size_t n,
        const size_t* rows,
        PID* assignments,
        float* distances,
        float* second_distances,
        const QuerySumCache& query_sums
    ) {
        search_points(
            centroids,
            x,
            n,
            nullptr,
            rows,
            nullptr,
            assignments,
            distances,
            second_distances,
            query_sums,
            scratch_
        );
    }

   private:
    /**
     * Searches each point independently for its nearest centroid and distance.
     * Output i reads input row rows[i] (row i when rows is null), which also
     * indexes the query-sum cache. A non-null query_order lists the outputs in
     * scheduling order; non-null hints hold one centroid ID per output. With
     * 2 results and non-null second_distances, also returns the distance to the
     * second nearest (infinity if the search reaches one centroid). centroids
     * may be null for a raw graph; quantized distances are recomputed from it.
     */
    void search_points(
        const float* centroids,
        const float* x,
        size_t n,
        const uint32_t* query_order,
        const size_t* rows,
        const PID* hints,
        PID* assignments,
        float* distances,
        float* second_distances,
        const QuerySumCache& query_sums,
        const std::vector<std::unique_ptr<symqg::detail::SearchScratch>>& scratch
    ) const {
        assert(centroids != nullptr || !graph_->is_quantized());
        assert(second_distances == nullptr || settings_.results == 2);
        const auto distance_func = graph_->metric_type() == METRIC_IP
                                       ? dot_product_dis<float>
                                       : euclidean_sqr<float>;
        const uint32_t ef_search = settings_.ef_search;
        index_detail::ParallelException failure;
#pragma omp parallel for num_threads(num_workers_) schedule(dynamic, 64)
        for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(n); ++index) {
            const size_t i = query_order == nullptr
                                 ? static_cast<size_t>(index)
                                 : query_order[static_cast<size_t>(index)];
            const int thread_id = omp_get_thread_num();
            if (failure.failed()) {
                continue;
            }
            try {
                auto& worker_scratch = *scratch[static_cast<size_t>(thread_id)];
                // Keep visited storage with the worker, as in QuantizedGraph::search.
                thread_local VisitedSet visited;
                thread_local size_t visited_size = 0;
                thread_local size_t visited_capacity = 0;
                const size_t capacity = std::min(
                    static_cast<size_t>(ef_search) * ef_search, num_clusters_ / 10
                );
                if (visited_size != num_clusters_ || visited_capacity != capacity) {
                    visited.initialize(num_clusters_, capacity);
                    visited_size = num_clusters_;
                    visited_capacity = capacity;
                }
                const size_t row = rows == nullptr ? i : rows[i];
                const PID hint = hints == nullptr ? kPidMax : hints[i];
                std::array<PID, kMaxQGResults> ids{};
                std::array<float, kMaxQGResults> found{};
                symqg::detail::search_with_workspace(
                    *graph_,
                    x + row * dim_,
                    settings_.results,
                    ids.data(),
                    found.data(),
                    worker_scratch.view(visited),
                    hint,
                    query_sums.cached(row)
                );
                query_sums.store(row, worker_scratch.batch_query.g_k1xsumq());
                assignments[i] = ids[0];
                distances[i] = found[0];
                if (second_distances != nullptr) {
                    second_distances[i] = found[1];
                }
                if (graph_->is_quantized()) {
                    // Keep objectives and returned distances relative to the original
                    // centroids; graph search scores are quantized estimates.
                    distances[i] = distance_func(
                        x + row * dim_, centroids + assignments[i] * dim_, dim_
                    );
                }
            } catch (...) { failure.capture(); }
        }

        failure.rethrow();
    }

    [[nodiscard]] std::vector<std::unique_ptr<symqg::detail::SearchScratch>>
    make_scratch() const {
        std::vector<std::unique_ptr<symqg::detail::SearchScratch>> scratch;
        scratch.reserve(num_workers_);
        for (uint32_t thread = 0; thread < num_workers_; ++thread) {
            scratch.emplace_back(
                std::make_unique<symqg::detail::SearchScratch>(
                    graph_->padded_dim(),
                    settings_.max_degree,
                    settings_.ef_search,
                    settings_.results
                )
            );
        }
        return scratch;
    }

    size_t dim_;
    size_t num_clusters_;
    QGGraphSettings settings_;
    uint32_t num_workers_ = 0;
    std::unique_ptr<symqg::QuantizedGraph<float>> graph_;
    std::unique_ptr<symqg::QGBuilder> builder_;
    std::vector<std::unique_ptr<symqg::detail::SearchScratch>> scratch_;
    std::vector<PID> previous_assignments_;
};

// Graph over a model's centroids for stateless assignment, rebuilt when the
// centroids or graph settings differ from those it was built from. Copies share
// the immutable graph; each object has its own lock.
class CentroidGraphCache {
    struct Entry {
        std::vector<float> centroids;
        QGGraphSettings settings;
        QGAssigner assigner;

        Entry(
            size_t d,
            size_t k,
            const float* source,
            const QGGraphSettings& graph,
            const char* component
        )
            : centroids(source, source + k * d)
            , settings(graph)
            , assigner(d, k, graph, component) {
            // The builder borrows this copy, which lives as long as the graph.
            assigner.rebuild_centroid_graph(centroids.data());
        }

        [[nodiscard]] bool matches(
            size_t d, size_t k, const float* source, const QGGraphSettings& graph
        ) const {
            return centroids.size() == k * d &&
                   std::equal(centroids.begin(), centroids.end(), source) &&
                   settings == graph;
        }
    };

    mutable std::mutex mutex_;
    mutable std::shared_ptr<const Entry> entry_;

    [[nodiscard]] std::shared_ptr<const Entry> snapshot() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return entry_;
    }

   public:
    CentroidGraphCache() = default;

    CentroidGraphCache(const CentroidGraphCache& other) : entry_(other.snapshot()) {}

    CentroidGraphCache& operator=(const CentroidGraphCache& other) {
        if (this != &other) {
            auto entry = other.snapshot();
            const std::lock_guard<std::mutex> lock(mutex_);
            entry_ = std::move(entry);
        }
        return *this;
    }

    ~CentroidGraphCache() = default;

    void clear() {
        const std::lock_guard<std::mutex> lock(mutex_);
        entry_.reset();
    }

    // Requires k * d validated centroid coordinates and validated settings;
    // component prefixes the error messages.
    void assign(
        size_t d,
        size_t k,
        const float* centroids,
        const QGGraphSettings& settings,
        const char* component,
        const float* x,
        size_t n,
        PID* assignments,
        float* distances
    ) const {
        std::shared_ptr<const Entry> entry;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (!entry_ || !entry_->matches(d, k, centroids, settings)) {
                entry_ =
                    std::make_shared<const Entry>(d, k, centroids, settings, component);
            }
            entry = entry_;
        }
        entry->assigner.search_built_graph(
            entry->centroids.data(), x, n, assignments, distances
        );
    }
};

}  // namespace rabitqlib::clustering::detail
