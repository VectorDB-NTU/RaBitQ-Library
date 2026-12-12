#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "rabitqlib/core/metric.hpp"  // IWYU pragma: export
#include "rabitqlib/core/types.hpp"   // IWYU pragma: export
#include "rabitqlib/index/detail/stored_metric.hpp"
#include "rabitqlib/index/ivf/cluster.hpp"
#include "rabitqlib/index/ivf/types.hpp"  // IWYU pragma: export
#include "rabitqlib/index/types.hpp"      // IWYU pragma: export
#include "rabitqlib/utils/memory.hpp"

namespace rabitqlib {
template <typename T>
class Rotator;
template <typename T>
class SplitBatchQuery;
namespace buffer {
template <typename T>
class SearchBuffer;
}
namespace rabitqkmeans {
struct RaBitQKMeansParameters;
}
}  // namespace rabitqlib

namespace rabitqlib::ivf {
class Initializer;

class IVF {
   private:
    friend struct IvfTestAccess;

    using ByteStorage =
        std::vector<std::byte, memory::AlignedAllocator<std::byte, 64, true>>;
    using FloatStorage = std::vector<float, memory::AlignedAllocator<float, 64, true>>;
    using IdStorage = std::vector<PID, memory::AlignedAllocator<PID, 64, true>>;

    // What a point keeps beside its 1-bit code to rerank candidates.
    enum class RerankKind : uint8_t { None, ExtraBits, RawVectors };

    // One cluster's own storage, independent of every other cluster's.
    class ClusterStorage {
       public:
        // Defined in ivf.cpp, so that it is not an inline function of this header.
        explicit ClusterStorage(RerankKind rerank);

        ByteStorage batch_storage;  // 1-bit code and factors
        ByteStorage ex_storage;     // extra-bit codes and packed factors
        FloatStorage raw_storage;   // original vectors for raw reranking
        IdStorage id_storage;       // point IDs of this cluster

        [[nodiscard]] char* batch_data() {
            return reinterpret_cast<char*>(batch_storage.data());
        }

        [[nodiscard]] const char* batch_data() const {
            return reinterpret_cast<const char*>(batch_storage.data());
        }

        // Raw vectors or extra-bit codes; null when points keep neither.
        [[nodiscard]] char* rerank_data() {
            return const_cast<char*>(std::as_const(*this).rerank_data());
        }

        [[nodiscard]] const char* rerank_data() const {
            // No default, so that a new kind makes the compiler point here.
            switch (rerank_) {
                case RerankKind::RawVectors:
                    return reinterpret_cast<const char*>(raw_storage.data());
                case RerankKind::ExtraBits:
                    return reinterpret_cast<const char*>(ex_storage.data());
                case RerankKind::None:
                    break;
            }
            return nullptr;
        }

        [[nodiscard]] PID* ids() { return id_storage.data(); }

        [[nodiscard]] const PID* ids() const { return id_storage.data(); }

       private:
        RerankKind rerank_;
    };

    InitializerType initializer_type_ = InitializerType::Auto;
    std::unique_ptr<Initializer> initializer_;  // initializer for candidate clusters
    // Flat centroid norms for routing in add; computed on first use, cleared with
    // the initializer.
    std::vector<double> flat_centroid_norms_;
    std::vector<ClusterStorage> cluster_storage_;  // one entry per cluster
    size_t max_elements_ = 0;  // Logical capacity; construct fills it, add grows it.
    size_t num_removed_ = 0;   // Recovered from removal markers when loading.
    size_t dim_ = 0;
    size_t padded_dim_ = 0;
    size_t num_clusters_ = 0;
    bool raw_reranking_ = false;  // raw vectors replace extra-bit codes
    bool ready_ = false;          // centroids set, construction or loading completed
    // Loaded from a file with read-only-compatible features this release does not know:
    // search works, but add, reserve, remove and save refuse the index.
    bool read_only_ = false;
    std::optional<uint32_t> seed_;  // the construction seed, when known
    size_t ex_bits_ = 0;            // total bits = ex_bits_ + 1; 0 with raw reranking
    std::unique_ptr<Rotator<float>> rotator_;
    std::vector<Cluster> clusters_;
    index_detail::StoredMetric metric_;
    float (*ip_func_)(const float*, const uint8_t*, size_t) = nullptr;

    static constexpr uint64_t kRawFormatMagic = 0x3157415251464252ULL;
    static constexpr uint32_t kRawFormatVersion = 1;
    static constexpr uint64_t kFormatMagic = 0x3158444951424152ULL;  // "RABQIDX1"
    static constexpr uint32_t kFormatVersion = 2;

    void quantize_cluster(
        Cluster& cluster,
        const std::vector<PID>& point_ids,
        const float* data,
        const float* centroid,
        float* rotated_centroid,
        float* rotated_data,
        const quant::RabitqConfig& config
    );

    void extend_cluster(
        const Cluster& old_cluster,
        const std::vector<PID>& rows,
        const float* data,
        const float* rotated_centroid,
        PID first_pid,
        char* batch_dst,
        char* rerank_dst,
        PID* ids_dst,
        char* tail_dst,
        const quant::RabitqConfig& config
    ) const;

    // True if `num_points` points cannot be addressed by the storage size computations
    [[nodiscard]] bool exceeds_storage(size_t num_points) const;

    [[nodiscard]] static size_t ids_bytes(size_t cluster_size) {
        return sizeof(PID) * cluster_size;
    }

    // Bytes of one FastScan batch of 1-bit codes and factors
    [[nodiscard]] inline size_t batch_bytes() const;

    // Bytes of the whole batches holding `cluster_size` points' 1-bit codes and factors
    [[nodiscard]] size_t batch_data_bytes(size_t cluster_size) const;

    [[nodiscard]] RerankKind rerank_kind() const {
        if (raw_reranking_) {
            return RerankKind::RawVectors;
        }
        return ex_bits_ > 0 ? RerankKind::ExtraBits : RerankKind::None;
    }

    // True if points carry extra-bit codes or raw vectors for reranking
    [[nodiscard]] bool has_rerank_data() const { return rerank_kind() != RerankKind::None; }

    [[nodiscard]] inline size_t rerank_vector_bytes() const;

    [[nodiscard]] inline size_t rerank_data_bytes(size_t cluster_size) const;

    // Size every buffer of a cluster's storage for `num_points` points
    void resize_storage(ClusterStorage& cs, size_t num_points) const;

    void reserve_storage(ClusterStorage& cs, size_t num_points) const;

    [[nodiscard]] bool has_capacity(const ClusterStorage& cs, size_t num_points) const;

    // Validate the settings both constructors share and derive padded_dim_
    void configure(size_t total_bits, RotatorType rotator_type);

    [[nodiscard]] std::unique_ptr<Initializer> make_initializer() const;

    // set_centroids with given = true scales the centroids of a cosine index to unit
    // length, as data and queries are; train passes centroids trained on scaled data.
    void set_centroids_impl(const float* centroids, size_t num_threads, bool given);

    // Reset the index and allocate a new initializer and per-cluster storage
    void allocate_storage(const std::vector<size_t>& cluster_sizes);

    // Create the non-owning cluster views over the allocated storage
    void create_cluster_views(const std::vector<size_t>& cluster_sizes);

    void free_storage();

    // load commits a loaded index with this, so that no member can be left out. Defaulted
    // in ivf.cpp, so that it is not an inline function of this installed header.
    IVF& operator=(IVF&& other) noexcept;

    void search_validated(
        const float* query,
        size_t k,
        size_t nprobe,
        PID* result_ids,
        float* distances,
        bool use_hacc
    ) const;

    inline void search_preassigned(
        const float* query,
        const float* rotated_query,
        const AnnCandidate<float>* centroid_candidates,
        size_t k,
        size_t nprobe,
        PID* result_ids,
        float* distances,
        bool use_hacc
    ) const;

    inline void search_cluster(
        const Cluster& cluster,
        const SplitBatchQuery<float>& query_wrapper,
        buffer::SearchBuffer<float>& result_pool,
        bool use_hacc,
        const float* query
    ) const;

    inline void scan_one_batch(
        const char* batch_data,
        const char* rerank_data,
        const PID* ids,
        const SplitBatchQuery<float>& query_wrapper,
        buffer::SearchBuffer<float>& result_pool,
        size_t batch_size,
        bool use_hacc,
        const float* query
    ) const;

    inline void validate_search(
        const float* query, size_t k, size_t nprobe, const PID* result_ids
    ) const;

    // Write the index file in format 2 at exactly this path.
    void write_file(const char* filename) const;

    // Read a file into this freshly created index: format 2, or an earlier layout, which
    // keeps HNSW routing, if any, in a sidecar file beside `filename`.
    void read_format2(std::istream& input);
    void read_legacy(std::ifstream& input, const char* filename);

    // Bytes of Flat or FlatRaBitQ routing data; HNSW routing has no fixed size.
    [[nodiscard]] size_t flat_routing_bytes() const;

    // Check the stored IDs, create the cluster views, count removed points and mark the
    // index ready: the end of loading in every format.
    void complete_load(const std::vector<size_t>& cluster_sizes);

    // Refuse an operation that would modify or save a read-only index.
    void check_writable(const char* operation) const;

   public:
    explicit IVF() noexcept;
    // dim is the original input dimension; total_bits is 1-9 for quantized
    // storage (including the sign bit), or 32 for raw-vector reranking.
    explicit IVF(
        size_t num_points,
        size_t dim,
        size_t num_clusters,
        size_t total_bits,
        MetricType metric_type = METRIC_L2,
        RotatorType rotator_type = RotatorType::FhtBlockRotator,
        InitializerType initializer_type = InitializerType::Auto
    );

    /**
     * @brief Create an empty index to fill with train or set_centroids, then add.
     *
     * The index starts with no point storage. construct rebuilds an index from
     * max_elements() rows, so it fails here until add has stored points.
     * Pass the seed: four arguments such as (dim, num_clusters, 4, METRIC_IP)
     * select the point-count constructor instead, which converts the metric to
     * total_bits.
     *
     * @param dim Original input dimension
     * @param num_clusters Number of centroids that train or set_centroids provides
     * @param total_bits 1-9 for quantized storage (including the sign bit), or 32 for
     * raw-vector reranking
     * @param metric_type Distance metric
     * @param seed Rotation seed
     * @param rotator_type Rotation type
     * @param initializer_type Centroid routing strategy
     */
    explicit IVF(
        size_t dim,
        size_t num_clusters,
        size_t total_bits,
        MetricType metric_type,
        uint32_t seed,
        RotatorType rotator_type = RotatorType::FhtBlockRotator,
        InitializerType initializer_type = InitializerType::Auto
    );

    ~IVF();

    // Logical capacity, including slots occupied by removed points. add grows it.
    [[nodiscard]] size_t max_elements() const { return max_elements_; }
    // Unbuilt indexes have no stored or searchable points.
    [[nodiscard]] size_t num_points() const {
        return ready_ ? max_elements_ - num_removed_ : 0;
    }
    [[nodiscard]] size_t num_stored_points() const { return ready_ ? max_elements_ : 0; }
    [[nodiscard]] size_t dimension() const { return dim_; }
    [[nodiscard]] size_t nbits() const { return raw_reranking_ ? 32 : ex_bits_ + 1; }
    [[nodiscard]] MetricType metric_type() const { return metric_.metric(); }
    // The rotation seed of the seeded constructor, or no value when it is unknown: the
    // point-count constructor draws one, and files from releases up to 0.8 omit it.
    [[nodiscard]] std::optional<uint32_t> seed() const { return seed_; }
    [[nodiscard]] RotatorType rotator_type() const;
    [[nodiscard]] InitializerType initializer_type() const { return initializer_type_; }
    // Centroids are set, by train, set_centroids, construct or load.
    [[nodiscard]] bool is_trained() const { return ready_; }

    /**
     * @brief Train num_clusters() centroids on `data` and set them as set_centroids does.
     *
     * Uses RaBitQKMeans up to kMaxRaBitQKMeansClusters clusters, and QGKMeans with the
     * fields the two parameter types share and default graph parameters above that.
     * Only centroids are trained: points are not assigned until add. Requires a
     * configured index without stored points that was not created with a point
     * count; the index is unchanged if this throws.
     *
     * @param num_points Number of training points, at least num_clusters()
     * @param data Training points (num_points * dim)
     * @param cp Clustering parameters, for example default_training_parameters();
     * cp.num_threads also limits building the centroid initializer
     */
    void train(
        size_t num_points, const float* data, const rabitqkmeans::RaBitQKMeansParameters& cp
    );

    /**
     * @brief Replace the centroids of an index without stored points.
     *
     * Builds the centroid initializer and empty clusters, so the index can add points.
     * An index created with a point count is built by construct instead, so this
     * throws std::logic_error for it. The index is unchanged if this throws. A cosine
     * index scales the centroids to unit length, as it does data.
     *
     * @param centroids Centroid vectors (num_clusters() * dim)
     * @param num_threads Threads used to build the centroid initializer
     */
    void set_centroids(
        const float* centroids, size_t num_threads = std::numeric_limits<size_t>::max()
    );

    /**
     * @brief Quantize every point into its cluster and build the centroid initializer.
     *
     * Replaces any existing contents of the index. A cosine index scales the data and
     * the centroids to unit length.
     *
     * @param data Data points (max_elements() * dim)
     * @param centroids Centroid vectors (num_clusters() * dim)
     * @param cluster_ids Cluster ID of each data point
     * @param fast_quantization Select fixed-scale extra-bit quantization instead of exact
     * scale search, trading quantization accuracy for speed; one-bit and raw storage are
     * unaffected
     * @param num_threads Threads used for quantization and initializer construction
     */
    void construct(
        const float* data,
        const float* centroids,
        const PID* cluster_ids,
        bool fast_quantization = false,
        size_t num_threads = std::numeric_limits<size_t>::max()
    );

    /**
     * @brief Append points to a trained, constructed or loaded index.
     *
     * Points are quantized against the centroids and rotator the index already holds, so
     * the centroids never move: recall can degrade if the added data drifts away from the
     * data the centroids were trained on. Point `i` of `data` receives PID
     * `num_stored_points() + i`. The index is unchanged if this throws.
     *
     * Only clusters that receive points are touched. Each one is rebuilt next to its old
     * storage, so a call needs extra memory for, and takes time proportional to, those
     * clusters plus `num_points`; prefer a few large calls to many small ones. A cluster
     * with enough capacity from `reserve` grows in place instead. `construct` expects
     * `max_elements()` rows afterwards.
     * Not safe to call while another thread searches, adds or removes.
     *
     * @param data New points (num_points * dim)
     * @param num_points Number of new points
     * @param cluster_ids Cluster of each new point, or nullptr to route each point to its
     * nearest centroid under the index's initializer. Flat routing assigns exactly, so
     * near-ties may resolve differently from a query's float scan
     * @param fast_quantization Use fixed-scale extra-bit quantization for speed at a
     * possible loss of accuracy; has no effect on one-bit or raw storage
     * @param num_threads Threads used for routing and quantization
     */
    void add(
        const float* data,
        size_t num_points,
        const PID* cluster_ids = nullptr,
        bool fast_quantization = false,
        size_t num_threads = std::numeric_limits<size_t>::max()
    );

    /**
     * @brief Preallocate room for a cluster to hold `num_points` points.
     *
     * Later `add` calls grow the cluster in place, without copying it, until it holds more
     * than `num_points`. Does nothing if the cluster already has that capacity. Reserved
     * capacity is not saved: a loaded index has none. The index is unchanged if this
     * throws. Not safe to call while another thread searches, adds or removes.
     *
     * @param cluster_id Cluster to grow
     * @param num_points Total number of points the cluster can hold, including its
     * current ones
     */
    void reserve(PID cluster_id, size_t num_points);

    /**
     * @brief Exclude points from all later search results.
     *
     * A removed point stays in num_stored_points() and occupies capacity, but no longer
     * counts in num_points(). Search may
     * return fewer than k results (unfilled slots use kPidMax). Removal is stored in the
     * index, so it survives save and load, and is idempotent. Removed points cannot be
     * restored. Not safe to call while another thread searches or adds.
     *
     * @param ids_to_remove PIDs to remove
     * @param num_points Number of PIDs
     * @return Number of points newly removed
     */
    size_t remove(const PID* ids_to_remove, size_t num_points);

    // Requires at least one stored point; a trained index must add points first.
    void save(const char* filename) const;

    void load(const char* filename);

    // Automatically use HACC for 4-9 quantized bits; use standard FastScan otherwise.
    // Distances estimate squared L2, 1 - dot or 1 - cos according to the index metric.
    // k may exceed the point count; slots without a result get kPidMax and +inf.
    void search(
        const float* query,
        size_t k,
        size_t nprobe,
        PID* result_ids,
        float* distances = nullptr
    ) const;

    void search(
        const float* query, size_t k, size_t nprobe, PID* result_ids, bool use_hacc
    ) const;

    void search(
        const float* query,
        size_t k,
        size_t nprobe,
        PID* result_ids,
        float* distances,
        bool use_hacc
    ) const;

    /**
     * Search contiguous row-major queries using at most num_threads workers.
     * queries contains num_queries * dimension() floats. result_ids and optional
     * distances each hold num_queries * k elements. Empty batches do no work.
     * use_hacc defaults to the same automatic policy as search().
     * Input and output buffers must not overlap. Concurrent calls are safe if
     * the index is not being modified and their output buffers are separate.
     */
    void search_batch(
        const float* queries,
        size_t num_queries,
        size_t k,
        size_t nprobe,
        PID* result_ids,
        float* distances = nullptr,
        std::optional<bool> use_hacc = std::nullopt,
        size_t num_threads = 1
    ) const;

    [[nodiscard]] size_t padded_dim() const { return padded_dim_; }

    [[nodiscard]] size_t num_clusters() const { return num_clusters_; }
};

}  // namespace rabitqlib::ivf
