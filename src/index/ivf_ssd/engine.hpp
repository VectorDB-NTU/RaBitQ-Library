#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "aio.hpp"
#include "collector.hpp"
#include "layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "routing.hpp"
#include "search.hpp"

// The engine behind IvfSsdIndex. The facade checks states, options and search arguments;
// the engine checks the training data, centroids and points it is given.
namespace rabitqlib::ivf_ssd::detail {

// The facade resolves the default mem_dim before constructing the engine.
struct Settings {
    size_t dim = 0;
    // Zero if the first add must choose the cluster count.
    size_t num_clusters = 0;
    // The first add chose the count. Rules out retraining and further adds unless save
    // drops the points.
    bool count_from_first_add = false;
    MetricType metric = METRIC_L2;
    size_t nbits = 9;  // 2-9, or 32 for raw vectors
    Routing routing = Routing::IRQ;
    size_t mem_dim = 0;
    // IRQ: inner clusters to train; 0 selects default_num_inner_clusters (irq.hpp).
    size_t num_inner_clusters = 0;
    uint32_t seed = 0;
    // With a value, added records wait in files under scratch_dir.
    std::optional<size_t> memory_budget_bytes;
    std::string scratch_dir;
};

// Collecting holds added points until save. Stored is searchable after save or load.
enum class Phase { Untrained, Trained, Collecting, Stored };

// Train num_clusters x dim encoding centers on float or uint8 rows. L2 uses the
// k-means centroids directly. METRIC_IP rescales them with inner_product_centers.
// Requires num_points >= num_clusters >= 1 and coordinates within the clustering bound.
template <class T>
[[nodiscard]] std::vector<float> train_centers(
    const T* data,
    size_t num_points,
    size_t dim,
    size_t num_clusters,
    MetricType metric,
    const rabitqkmeans::RaBitQKMeansParameters& cp
);

// Project each cluster's training mean onto its centroid direction. Empty clusters,
// zero centroids and nonpositive projections use the mean positive scale, or 1 if
// none exist. Summing in row order keeps the result independent of num_threads. Requires
// assignments below num_clusters.
[[nodiscard]] std::vector<float> inner_product_centers(
    const float* centroids,
    size_t num_clusters,
    size_t dim,
    const float* rows,
    const PID* assignments,
    size_t num_rows,
    size_t num_threads
);

// Only const members may run concurrently. Unless noted, exceptions leave the
// engine unchanged.
class IvfSsd {
   public:
    explicit IvfSsd(const Settings& settings);
    ~IvfSsd();
    IvfSsd(const IvfSsd&) = delete;
    IvfSsd& operator=(const IvfSsd&) = delete;
    IvfSsd(IvfSsd&&) = delete;
    IvfSsd& operator=(IvfSsd&&) = delete;

    [[nodiscard]] static std::unique_ptr<IvfSsd> load(
        const std::string& filename, const IvfSsdLoadOptions& options
    );

    // Requires Untrained or Trained. IRQ uses cp for both levels.
    template <class T>
    void train(
        const T* data, size_t num_points, const rabitqkmeans::RaBitQKMeansParameters& cp
    );

    // Use `centroids` as the encoding centers. IRQ trains its inner clusters with cp.
    // Requires Untrained or Trained.
    void set_centroids(
        const float* centroids,
        size_t num_threads,
        const rabitqkmeans::RaBitQKMeansParameters& cp
    );

    // Use the caller's centroids at both levels. Requires IRQ routing and an
    // Untrained or Trained index.
    void set_centroids(
        const float* centroids,
        const float* inner_centroids,
        size_t num_inner_clusters,
        const PID* inner_cluster_ids,
        size_t num_threads
    );

    // Requires Trained or Collecting. Returns the first ID in this batch.
    template <class T>
    Id add(const T* data, size_t num_points, const AddOptions& options);

    // Requires Collecting. Success changes the state to Stored. Under a memory budget,
    // failure once build_lists starts leaves the engine Trained with no points.
    void save(const std::string& filename, size_t num_threads);

    // Requires Stored. After an exception the outputs are unspecified.
    void search(
        const float* queries,
        size_t num_queries,
        size_t k,
        Id* ids,
        float* distances,
        const IvfSsdSearchOptions& options,
        IvfSsdSearchStats* stats
    ) const;

    [[nodiscard]] const Settings& settings() const { return settings_; }
    [[nodiscard]] Phase phase() const { return phase_; }
    [[nodiscard]] size_t dim() const { return settings_.dim; }
    [[nodiscard]] size_t num_clusters() const { return settings_.num_clusters; }
    [[nodiscard]] size_t nbits() const { return settings_.nbits; }
    [[nodiscard]] MetricType metric() const { return settings_.metric; }
    [[nodiscard]] Routing routing() const { return settings_.routing; }
    [[nodiscard]] size_t mem_dim() const { return settings_.mem_dim; }
    // Inner clusters of IRQ routing; 0 for another routing and while Untrained.
    [[nodiscard]] size_t num_inner_clusters() const;
    [[nodiscard]] uint32_t seed() const { return settings_.seed; }
    // Searchable points: 0 until Stored.
    [[nodiscard]] size_t num_points() const;
    // Points added, or held when Stored.
    [[nodiscard]] size_t num_stored_points() const { return num_stored_points_; }
    [[nodiscard]] bool is_trained() const { return phase_ != Phase::Untrained; }
    [[nodiscard]] bool count_from_first_add() const {
        return settings_.count_from_first_add;
    }

   private:
    friend struct IvfSsdTestAccess;

    // Restore the exact rotation used to encode the points.
    IvfSsd(const Settings& settings, std::unique_ptr<Rotator<float>> rotator);

    // IRQ uses the supplied rotated inner clusters or trains them with *cp.
    void set_centers(
        const float* centers,
        size_t num_threads,
        const rabitqkmeans::RaBitQKMeansParameters* cp,
        InnerClustering* inner
    );
    // Resident bytes independent of the point count.
    [[nodiscard]] uint64_t fixed_resident_bytes() const;
    // Back to Trained, open to any add or retraining.
    void drop_points() noexcept;

    Settings settings_;
    Phase phase_ = Phase::Untrained;
    size_t padded_dim_ = 0;
    std::unique_ptr<Rotator<float>> rotator_;
    // Element type of the points, fixed by the first add.
    std::optional<RawType> point_type_;
    // Complete once the element type is known, or loaded.
    Layout layout_;

    // Encoding centers until save; a loaded engine has none.
    FloatStorage centers_;          // num_clusters x dim, original domain
    FloatStorage rotated_centers_;  // num_clusters x padded_dim
    // METRIC_IP: l2norm_sqr of each rotated encoding center, and its square root.
    std::vector<float> center_sqr_norms_;
    std::vector<float> center_norms_;
    std::unique_ptr<Router> router_;

    std::unique_ptr<Collector> collector_;
    uint64_t num_stored_points_ = 0;

    ClusterTable clusters_;
    ByteStorage codes_;
    IdArray ids_;
    std::unique_ptr<DirectFile> file_;
    // Declare workers_ after file_ so the workers are destroyed before the file closes.
    mutable WorkerPool workers_;

    // IvfSsdTestAccess only: 64 makes save write 64-bit IDs; 0 chooses by count.
    unsigned forced_id_bits_ = 0;
};

}  // namespace rabitqlib::ivf_ssd::detail
