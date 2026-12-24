#include "rabitqlib/index/ivf_ssd_index.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "../common/index_facade.hpp"
#include "engine.hpp"
#include "rabitqlib/clustering/parameters.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/path.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib {

namespace {
using ivf_ssd::Routing;
using ivf_ssd::detail::IvfSsd;
using ivf_ssd::detail::kMaxClusters;
using ivf_ssd::detail::Phase;
using ivf_ssd::detail::valid_routing;
using rabitqkmeans::RaBitQKMeansParameters;

constexpr size_t kMinDim = 64;
constexpr size_t kMaxDim = rotator_impl::FhtBlockRotator::kMaxDim;
// By default, the first add allocates one cluster per 1024 points, rounded up.
constexpr size_t kPointsPerDefaultCluster = 1024;

void check_mutable(const IvfSsd& index) {
    if (index.phase() == Phase::Stored) {
        throw std::logic_error("IvfSsdIndex is static after save or load");
    }
}

void check_count_choice(const IvfSsd& index) {
    if (index.count_from_first_add()) {
        throw std::logic_error(
            "IvfSsdIndex chose num_clusters in its first add; give num_clusters to the "
            "constructor to add in batches"
        );
    }
}

void check_trainable(const IvfSsd& index) {
    check_mutable(index);
    if (index.num_stored_points() != 0) {
        throw std::logic_error("IvfSsdIndex cannot be trained once it stores points");
    }
    check_count_choice(index);
    if (index.num_clusters() == 0) {
        throw std::logic_error(
            "IvfSsdIndex has no cluster count; give num_clusters to the constructor to "
            "train or set centroids"
        );
    }
}

void check_filename(const char* filename) {
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("filename must not be empty");
    }
}

template <class T>
Id add_points(
    std::unique_ptr<IvfSsd>& index,
    const RaBitQKMeansParameters& cp,
    const T* data,
    size_t num_points,
    const AddOptions& options
) {
    check_mutable(*index);
    check_count_choice(*index);
    const bool trains = !index->is_trained();
    if (trains && (options.cluster_ids != nullptr || num_points == 0)) {
        throw std::logic_error("IvfSsdIndex must be trained before add");
    }
    if (num_points != 0 && data == nullptr) {
        throw std::invalid_argument("IvfSsdIndex add data must not be null");
    }
    if (!trains) {
        return index->add(data, num_points, options);
    }

    ivf_ssd::detail::Settings settings = index->settings();
    if (settings.num_clusters == 0) {
        const size_t num_clusters = div_round_up(num_points, kPointsPerDefaultCluster);
        if (num_clusters > kMaxClusters) {
            throw std::invalid_argument(
                "the first add chooses one cluster per 1024 points, at most " +
                std::to_string(kMaxClusters) + "; give num_clusters for more points"
            );
        }
        if (settings.num_inner_clusters > num_clusters) {
            throw std::invalid_argument(
                "num_inner_clusters must be at most num_clusters, which the first add "
                "chose as " +
                std::to_string(num_clusters)
            );
        }
        settings.num_clusters = num_clusters;
        settings.count_from_first_add = true;
    }
    if (num_points < settings.num_clusters) {
        throw std::invalid_argument(
            "the first add trains the index and needs at least num_clusters rows; "
            "expected at least " +
            std::to_string(settings.num_clusters) + ", got shape (" +
            std::to_string(num_points) + ", " + std::to_string(settings.dim) + ")"
        );
    }
    // Stage both steps so a failed first add leaves the original index untrained.
    auto staged = std::make_unique<IvfSsd>(settings);
    staged->train(
        data, num_points, index_facade::with_num_threads(cp, options.num_threads)
    );
    staged->add(data, num_points, options);
    index = std::move(staged);
    return 0;
}

}  // namespace

IvfSsdIndex::IvfSsdIndex(
    size_t dim, std::optional<size_t> num_clusters, const IvfSsdOptions& options
) {
    if (dim < kMinDim || dim > kMaxDim) {
        throw std::invalid_argument(
            "dim must be in [" + std::to_string(kMinDim) + ", " + std::to_string(kMaxDim) +
            "]"
        );
    }
    if (num_clusters.has_value() && (*num_clusters == 0 || *num_clusters > kMaxClusters)) {
        throw std::invalid_argument(
            "num_clusters must be in [1, " + std::to_string(kMaxClusters) + "]"
        );
    }
    validate_metric_type(options.metric);
    if (options.nbits != 32 && (options.nbits < 2 || options.nbits > 9)) {
        throw std::invalid_argument("nbits must be in [2, 9] or 32");
    }
    if (!valid_routing(options.routing)) {
        throw std::invalid_argument("routing must be Flat, HNSW or IRQ");
    }
    const size_t padded_dim = round_up_to_multiple(dim, size_t{64});
    if (options.mem_dim.has_value()) {
        const size_t mem_dim = *options.mem_dim;
        if (mem_dim < 64 || mem_dim > padded_dim || mem_dim % 64 != 0) {
            throw std::invalid_argument(
                "mem_dim must be a multiple of 64 in [64, " + std::to_string(padded_dim) +
                "]"
            );
        }
    }
    if (options.num_inner_clusters.has_value()) {
        if (options.routing != Routing::IRQ) {
            throw std::invalid_argument("num_inner_clusters requires IRQ routing");
        }
        if (*options.num_inner_clusters == 0 ||
            *options.num_inner_clusters > num_clusters.value_or(kMaxClusters)) {
            throw std::invalid_argument("num_inner_clusters must be in [1, num_clusters]");
        }
    }
    if (options.memory_budget_bytes.has_value() != (options.scratch_dir != nullptr)) {
        throw std::invalid_argument(
            "memory_budget_bytes and scratch_dir must be given together"
        );
    }
    if (options.memory_budget_bytes == size_t{0}) {
        throw std::invalid_argument("memory_budget_bytes must be positive");
    }
    std::filesystem::path scratch_dir;
    if (options.scratch_dir != nullptr) {
        std::error_code error;
        scratch_dir = io_impl::filesystem_path(options.scratch_dir);
        if (!std::filesystem::is_directory(scratch_dir, error)) {
            throw std::invalid_argument("scratch_dir must be an existing directory");
        }
    }

    const uint32_t seed = options.seed.has_value() ? *options.seed : std::random_device{}();
    ivf_ssd::detail::Settings settings;
    settings.dim = dim;
    settings.num_clusters = num_clusters.value_or(0);
    settings.metric = options.metric;
    settings.nbits = options.nbits;
    settings.routing = options.routing;
    settings.mem_dim = options.mem_dim.value_or(padded_dim);
    settings.num_inner_clusters = options.num_inner_clusters.value_or(0);
    settings.seed = seed;
    settings.memory_budget_bytes = options.memory_budget_bytes;
    if (options.scratch_dir != nullptr) {
        settings.scratch_dir = scratch_dir.string();
    }
    index_ = std::make_unique<IvfSsd>(settings);
    cp_ = std::make_unique<RaBitQKMeansParameters>(
        default_training_parameters(options.metric, seed)
    );
}

IvfSsdIndex::IvfSsdIndex(
    std::unique_ptr<ivf_ssd::detail::IvfSsd> index,
    std::unique_ptr<rabitqkmeans::RaBitQKMeansParameters> cp
)
    : index_(std::move(index)), cp_(std::move(cp)) {}

IvfSsdIndex::IvfSsdIndex(IvfSsdIndex&& other) noexcept = default;
IvfSsdIndex& IvfSsdIndex::operator=(IvfSsdIndex&& other) noexcept = default;
IvfSsdIndex::~IvfSsdIndex() = default;

IvfSsdIndex IvfSsdIndex::load(const char* filename, const IvfSsdLoadOptions& options) {
    check_filename(filename);
    if (options.routing.has_value() && !valid_routing(*options.routing)) {
        throw std::invalid_argument("routing must be Flat, HNSW or IRQ");
    }
    auto index = IvfSsd::load(filename, options);
    auto cp = std::make_unique<RaBitQKMeansParameters>(
        default_training_parameters(index->metric(), index->seed())
    );
    return IvfSsdIndex(std::move(index), std::move(cp));
}

void IvfSsdIndex::save(const char* filename, std::optional<size_t> num_threads) {
    check_mutable(*index_);
    if (index_->num_stored_points() == 0) {
        throw std::logic_error("IvfSsdIndex has no points to save; add points first");
    }
    check_filename(filename);
    index_->save(filename, num_threads.value_or(0));
}

RaBitQKMeansParameters& IvfSsdIndex::cp() { return *cp_; }

const RaBitQKMeansParameters& IvfSsdIndex::cp() const { return *cp_; }

void IvfSsdIndex::train(
    const float* data, size_t num_points, std::optional<size_t> num_threads
) {
    check_trainable(*index_);
    index_->train(data, num_points, index_facade::with_num_threads(*cp_, num_threads));
}

void IvfSsdIndex::set_centroids(const float* centroids, std::optional<size_t> num_threads) {
    check_trainable(*index_);
    index_->set_centroids(centroids, num_threads.value_or(0), *cp_);
}

void IvfSsdIndex::set_centroids(
    const float* centroids,
    const float* inner_centroids,
    size_t num_inner_clusters,
    const PID* inner_cluster_ids,
    std::optional<size_t> num_threads
) {
    check_trainable(*index_);
    if (index_->routing() != Routing::IRQ) {
        throw std::logic_error("IvfSsdIndex takes inner clusters only with IRQ routing");
    }
    if (num_inner_clusters == 0 || num_inner_clusters > index_->num_clusters()) {
        throw std::invalid_argument("num_inner_clusters must be in [1, num_clusters]");
    }
    index_->set_centroids(
        centroids,
        inner_centroids,
        num_inner_clusters,
        inner_cluster_ids,
        num_threads.value_or(0)
    );
}

Id IvfSsdIndex::add(const float* data, size_t num_points, const AddOptions& options) {
    return add_points(index_, *cp_, data, num_points, options);
}

Id IvfSsdIndex::add(const uint8_t* data, size_t num_points, const AddOptions& options) {
    return add_points(index_, *cp_, data, num_points, options);
}

void IvfSsdIndex::search(
    const float* queries,
    size_t num_queries,
    size_t k,
    Id* ids,
    float* distances,
    const IvfSsdSearchOptions& options,
    IvfSsdSearchStats* stats
) const {
    if (index_->phase() != Phase::Stored) {
        throw std::logic_error("IvfSsdIndex must be saved or loaded before search");
    }
    index_facade::check_k(k);
    index_facade::check_breadth(options.nprobe, "nprobe");
    index_facade::check_breadth(options.inner_nprobe, "inner_nprobe");
    if (options.queue_depth == 0 ||
        options.queue_depth > ivf_ssd::detail::kMaxReadsInFlight) {
        throw std::invalid_argument(
            "queue_depth must be in [1, " +
            std::to_string(ivf_ssd::detail::kMaxReadsInFlight) + "]"
        );
    }
    if (!(options.drain_alpha >= 0.0F && options.drain_alpha <= 1.0F)) {
        throw std::invalid_argument("drain_alpha must be in [0, 1]");
    }
    if (num_queries == 0) {
        return;
    }
    index_facade::check_outputs("IvfSsdIndex", num_queries, k, ids);
    if (queries == nullptr) {
        throw std::invalid_argument("IvfSsdIndex search queries must not be null");
    }
    const size_t dim = index_->dim();
    if (num_queries > std::numeric_limits<size_t>::max() / sizeof(float) / dim) {
        throw std::length_error("IvfSsdIndex query batch is too large");
    }
    check_coordinates(queries, num_queries * dim, dim, "IvfSsdIndex search queries");
    index_->search(queries, num_queries, k, ids, distances, options, stats);
}

size_t IvfSsdIndex::dim() const { return index_->dim(); }

size_t IvfSsdIndex::num_clusters() const { return index_->num_clusters(); }

size_t IvfSsdIndex::nbits() const { return index_->nbits(); }

MetricType IvfSsdIndex::metric() const { return index_->metric(); }

ivf_ssd::Routing IvfSsdIndex::routing() const { return index_->routing(); }

size_t IvfSsdIndex::mem_dim() const { return index_->mem_dim(); }

size_t IvfSsdIndex::num_inner_clusters() const { return index_->num_inner_clusters(); }

std::optional<uint64_t> IvfSsdIndex::seed() const { return index_->seed(); }

size_t IvfSsdIndex::num_points() const { return index_->num_points(); }

size_t IvfSsdIndex::num_stored_points() const { return index_->num_stored_points(); }

bool IvfSsdIndex::is_trained() const { return index_->is_trained(); }

}  // namespace rabitqlib
