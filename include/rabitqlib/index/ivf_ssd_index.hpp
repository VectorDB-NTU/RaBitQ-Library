#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "rabitqlib/clustering/parameters.hpp"  // IWYU pragma: export
#include "rabitqlib/core/metric.hpp"            // IWYU pragma: export
#include "rabitqlib/index/ivf_ssd/types.hpp"    // IWYU pragma: export
#include "rabitqlib/index/types.hpp"            // IWYU pragma: export

namespace rabitqlib {
namespace ivf_ssd::detail {
class IvfSsd;
}

// Settings of a new IvfSsdIndex; set the fields by name. The metric comes first, so a lone
// positional value must be a metric: {4} does not compile.
struct IvfSsdOptions {
    MetricType metric = METRIC_L2;  // METRIC_L2 or METRIC_IP
    size_t nbits = 9;               // 2-9 quantization bits, or 32 for raw vectors
    ivf_ssd::Routing routing = ivf_ssd::Routing::IRQ;
    // Leading rotated dimensions whose one-bit codes stay in memory: a multiple of 64 from
    // 64 to dim rounded up to a multiple of 64. No value keeps them all.
    std::optional<size_t> mem_dim;
    // Inner clusters of IRQ routing, from 1 to the cluster count; other routings reject a
    // value. No value selects num_clusters / 1000, rounded, and at least 1.
    std::optional<size_t> num_inner_clusters;
    std::optional<uint32_t> seed;  // rotation seed; no value draws one

    // Positive budget in bytes for the in-memory index and the working buffers of add
    // and save, excluding training. Until save, added points stay in memory by default
    // or in files under scratch_dir when a budget is set.
    std::optional<size_t> memory_budget_bytes;
    // An existing directory with about as much free space as the finished index; required
    // with, and only with, memory_budget_bytes. The index works in a directory of its own
    // inside it, removed when save completes or the index is destroyed. The constructor
    // copies the string.
    const char* scratch_dir = nullptr;
};

// Settings of IvfSsdIndex::load.
struct IvfSsdLoadOptions {
    // Routing to search with. No value uses the stored routing; another value is built
    // in memory and leaves the files unchanged.
    std::optional<ivf_ssd::Routing> routing;
    // Worker count for building that routing; no value or 0 selects every available CPU,
    // capped by OMP_NUM_THREADS.
    std::optional<size_t> num_threads;
};

// Settings of IvfSsdIndex::search.
struct IvfSsdSearchOptions {
    // Clusters to probe, capped at num_clusters(). No value probes num_clusters() / 16,
    // rounded, and at least 1; 0 throws.
    std::optional<size_t> nprobe;
    // Worker count; 0 selects every available CPU, capped by OMP_NUM_THREADS.
    size_t num_threads = 1;
    // High-accuracy FastScan (HACC) of the in-memory codes; false selects standard
    // FastScan.
    bool high_accuracy = true;
    // Reads each worker keeps in flight, from 1 to 200.
    size_t queue_depth = 16;
    // From 0 to 1. After the last scan, once the result list is full, skip pending
    // reads whose lower bound exceeds the distance at rank drain_alpha * k (rounded
    // to the nearest valid rank). Lower values can reduce I/O and recall.
    float drain_alpha = 0.4F;
    // Inner clusters to scan first with IRQ routing, capped at num_inner_clusters().
    // IRQ scans more if they contain fewer than nprobe centroids. The default is
    // nprobe / 2 rounded up. Other routings ignore positive values. Zero throws.
    std::optional<size_t> inner_nprobe;
};

// Work done for one query; IvfSsdIndex::search overwrites one per query on request. Times
// are wall-clock microseconds.
struct IvfSsdSearchStats {
    double total_us = 0;           // the whole query
    double routing_us = 0;         // choosing the clusters
    double drain_us = 0;           // after the last cluster was scanned
    uint64_t points_scanned = 0;   // points of the probed clusters, scanned in memory
    uint64_t read_requests = 0;    // reads issued to the .ssd file
    uint64_t read_pages = 0;       // 4096-byte pages those reads cover
    uint64_t points_reranked = 0;  // points whose distance was computed from a read
};

/**
 * @brief An IVF-RaBitQ index with a prefix of each one-bit code in memory and the rest
 * of each multi-bit code, or raw vectors, on SSD (RaBitQ-SSD). The rabitqlib::ivf_ssd
 * component requires Linux and libaio.
 *
 * The first add trains an untrained index on the added points. Call train on a sample, or
 * set_centroids, first to choose the training data or the centroids. Search requires a
 * saved or loaded index. After save or load, train, set_centroids, add and save throw
 * std::logic_error.
 *
 * Keep the main file and its .ssd companion together on a file system that supports
 * O_DIRECT. IDs start at 0 and follow insertion order. Points cannot be removed.
 *
 * Const members may run concurrently; a call that changes the index, save included,
 * needs exclusive access. Arguments outside their documented range throw
 * std::invalid_argument, a call in the wrong state std::logic_error, load
 * rabitqlib::FormatError for a damaged, mismatched or unsupported file, and a file that
 * cannot be opened or written std::runtime_error. The index is movable and not copyable;
 * a moved-from index may only be destroyed or assigned to.
 */
class IvfSsdIndex {
   public:
    /**
     * @param dim Vector dimension, from 64 to 65536
     * @param num_clusters Number of centroids, from 1 to 2^31. With no value, add all
     * points in one call: it chooses one centroid per 1024 points, rounded up, and train,
     * set_centroids and later adds throw std::logic_error
     * @param options Metric, bits, routing, in-memory dimensions, seed and memory budget
     */
    explicit IvfSsdIndex(
        size_t dim,
        std::optional<size_t> num_clusters = std::nullopt,
        const IvfSsdOptions& options = {}
    );

    IvfSsdIndex(IvfSsdIndex&& other) noexcept;
    IvfSsdIndex& operator=(IvfSsdIndex&& other) noexcept;
    IvfSsdIndex(const IvfSsdIndex&) = delete;
    IvfSsdIndex& operator=(const IvfSsdIndex&) = delete;
    ~IvfSsdIndex();

    // Load the index saved as `filename` and `filename` + ".ssd"; the result is static and
    // ready to search, as after save.
    static IvfSsdIndex load(const char* filename, const IvfSsdLoadOptions& options = {});

    /**
     * @brief Write the index to `filename` and `filename` + ".ssd" and make it searchable.
     *
     * Requires at least one added point and an index that has never been saved or loaded.
     * If memory_budget_bytes is set and save fails after it starts building the inverted
     * lists, the index stays trained but loses all added points; they can be added again.
     * Other failures leave the in-memory index unchanged.
     *
     * @param filename Main file of the index
     * @param num_threads Worker count; no value or 0 selects every available CPU, capped
     * by OMP_NUM_THREADS
     */
    void save(const char* filename, std::optional<size_t> num_threads = std::nullopt);

    /**
     * @brief Clustering parameters of train, of the first add and of the inner clusters
     * of IRQ routing.
     *
     * Defaults: niter 10, max_points_per_centroid 256, spherical for inner product, and
     * seed equal to the index seed.
     */
    rabitqkmeans::RaBitQKMeansParameters& cp();
    [[nodiscard]] const rabitqkmeans::RaBitQKMeansParameters& cp() const;

    /**
     * @brief Train num_clusters() centroids on `data` and set them, with their routing.
     *
     * Only centroids are trained; add assigns points. Requires a cluster count. Retraining
     * is allowed while the index stores no points. The index is unchanged if this throws.
     *
     * @param data Training points (num_points * dim) as float32, also for uint8 points
     * @param num_points At least num_clusters()
     * @param num_threads Worker count for this call; no value uses cp().num_threads
     */
    void train(
        const float* data,
        size_t num_points,
        std::optional<size_t> num_threads = std::nullopt
    );

    /**
     * @brief Use the given centroids instead of training.
     *
     * Each cluster is encoded relative to its centroid, so with METRIC_IP give the mean
     * of each cluster's points. Requires a cluster count and is allowed while the index
     * stores no points. IRQ routing groups the centroids into inner clusters trained with
     * cp(), as many as the option num_inner_clusters selects. The index is unchanged if
     * this throws.
     *
     * @param centroids num_clusters() * dim values
     * @param num_threads Worker count for building the centroid routing; no value or 0
     * selects every available CPU, capped by OMP_NUM_THREADS
     */
    void set_centroids(
        const float* centroids, std::optional<size_t> num_threads = std::nullopt
    );

    /**
     * @brief Use the given centroids and the given inner clusters of IRQ routing.
     *
     * As set_centroids above, with the inner clusters made by the caller instead of
     * trained. With METRIC_IP the inner clusters group the normalized centroids.
     *
     * @param centroids num_clusters() * dim values
     * @param inner_centroids num_inner_clusters * dim values
     * @param num_inner_clusters Number of inner clusters, from 1 to num_clusters()
     * @param inner_cluster_ids Inner cluster of each centroid: num_clusters() values
     * below num_inner_clusters
     * @param num_threads As above
     */
    void set_centroids(
        const float* centroids,
        const float* inner_centroids,
        size_t num_inner_clusters,
        const PID* inner_cluster_ids,
        std::optional<size_t> num_threads = std::nullopt
    );

    /**
     * @brief Add points, training an untrained index on them first.
     *
     * An untrained index needs at least num_clusters() points and no cluster_ids. Until
     * save, the index keeps the added points in memory or under scratch_dir. It does not
     * retain the input buffer. The index is unchanged if this throws.
     *
     * @param data New points (num_points * dim)
     * @param num_points Number of new points
     * @param options Cluster IDs, worker count and quantization speed
     * @return ID of the first new point; the batch has consecutive IDs
     */
    Id add(const float* data, size_t num_points, const AddOptions& options = {});

    // The same for uint8 points. Every add of one index takes one element type, which raw
    // vectors keep. An add that trains copies only its sample to float32.
    Id add(const uint8_t* data, size_t num_points, const AddOptions& options = {});

    /**
     * @brief Search a batch of queries.
     *
     * Requires a saved or loaded index. Slots without a result get kNoId and +inf.
     * Distances estimate squared L2 or 1 - dot according to the metric, and are exact for
     * raw vectors; lower is better. Read completion order can affect the results.
     *
     * @param queries num_queries * dim values, float32 also for uint8 points
     * @param k Results per query, from 1 to 2^31; may exceed the number of points
     * @param ids num_queries * k results
     * @param distances num_queries * k results, or nullptr
     * @param stats num_queries entries, or nullptr
     */
    void search(
        const float* queries,
        size_t num_queries,
        size_t k,
        Id* ids,
        float* distances,
        const IvfSsdSearchOptions& options = {},
        IvfSsdSearchStats* stats = nullptr
    ) const;

    [[nodiscard]] size_t dim() const;
    // 0 while the index has no count and is untrained.
    [[nodiscard]] size_t num_clusters() const;
    // 2-9, or 32 for raw vectors.
    [[nodiscard]] size_t nbits() const;
    [[nodiscard]] MetricType metric() const;
    // The routing searches use: the stored one, or the one given to load.
    [[nodiscard]] ivf_ssd::Routing routing() const;
    // Never unset: the leading rotated dimensions whose one-bit codes are in memory.
    [[nodiscard]] size_t mem_dim() const;
    // Inner clusters of IRQ routing; 0 for another routing and while untrained.
    [[nodiscard]] size_t num_inner_clusters() const;
    // The rotation seed, given or drawn: always a value below 2^32, so it can be passed
    // back as IvfSsdOptions::seed.
    [[nodiscard]] std::optional<uint64_t> seed() const;
    // Searchable points: 0 until the index is saved.
    [[nodiscard]] size_t num_points() const;
    // Points added, or held by a saved or loaded index; there is no removal.
    [[nodiscard]] size_t num_stored_points() const;
    // Whether centroids are set, by train, set_centroids, the first add or load.
    [[nodiscard]] bool is_trained() const;

   private:
    IvfSsdIndex(
        std::unique_ptr<ivf_ssd::detail::IvfSsd> index,
        std::unique_ptr<rabitqkmeans::RaBitQKMeansParameters> cp
    );

    std::unique_ptr<ivf_ssd::detail::IvfSsd> index_;
    std::unique_ptr<rabitqkmeans::RaBitQKMeansParameters> cp_;
};

}  // namespace rabitqlib
