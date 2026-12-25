#include "engine.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../clustering/kmeans_internal.hpp"
#include "../common/index_facade.hpp"
#include "../common/parallel_for.hpp"
#include "../format/file_replacement.hpp"
#include "codec.hpp"
#include "irq.hpp"
#include "persistence.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
using rabitqkmeans::RaBitQKMeansParameters;

// Point IDs are int64_t at the API.
constexpr uint64_t kMaxPoints = static_cast<uint64_t>(std::numeric_limits<Id>::max());
// Rows gathered per task when the training sample is copied.
constexpr size_t kRowsPerTask = 1024;

template <class T>
constexpr RawType element_type() {
    return std::is_same_v<T, uint8_t> ? RawType::Uint8 : RawType::Float32;
}

const char* element_name(RawType type) {
    return type == RawType::Uint8 ? "uint8" : "float32";
}

// IP probe terms need both the norm and squared norm of each rotated center.
void compute_center_norms(
    const float* rotated_centers,
    size_t num_clusters,
    size_t padded_dim,
    size_t num_threads,
    std::vector<float>& sqr_norms,
    std::vector<float>& norms
) {
    sqr_norms.resize(num_clusters);
    norms.resize(num_clusters);
    index_detail::parallel_for(
        0,
        num_clusters,
        num_threads,
        [&](size_t cluster, size_t /*thread*/) {
            sqr_norms[cluster] =
                l2norm_sqr<float>(rotated_centers + (cluster * padded_dim), padded_dim);
            norms[cluster] = std::sqrt(sqr_norms[cluster]);
        },
        /*reuse_workers=*/true
    );
}

// Reject a block if the resulting index would leave no working memory for save.
class AddBudget {
   public:
    AddBudget(
        const Layout& layout,
        const std::vector<uint64_t>& cluster_counts,
        uint64_t num_points,
        uint64_t fixed_bytes,
        size_t budget_bytes,
        size_t record_bytes
    )
        : layout_(layout)
        , counts_(cluster_counts)
        , num_points_(num_points)
        , fixed_bytes_(fixed_bytes)
        , budget_bytes_(budget_bytes)
        , record_bytes_(record_bytes)
        , num_workers_(resolve_num_threads(0)) {
        for (const uint64_t count : counts_) {
            num_blocks_ += num_blocks(count);
        }
    }

    // Reserve page buffers for the default number of save workers.
    [[nodiscard]] BudgetShare share() const {
        const uint64_t code_bytes = num_blocks_ * layout_.batch_bytes;
        const uint64_t id_bytes = num_points_ * (id_bits_for(num_points_) / 8);
        return share_budget(
            budget_bytes_,
            code_bytes + id_bytes + fixed_bytes_,
            num_workers_,
            save_worker_bytes(layout_),
            record_bytes_,
            layout_.padded_dim
        );
    }

    void count(const PID* cluster_ids, size_t num_points) {
        for (size_t i = 0; i < num_points; ++i) {
            const uint64_t size = counts_[cluster_ids[i]]++;
            num_blocks_ += num_blocks(size + 1) - num_blocks(size);
        }
        num_points_ += num_points;
        static_cast<void>(share());
    }

   private:
    Layout layout_;
    std::vector<uint64_t> counts_;
    uint64_t num_points_;
    uint64_t num_blocks_ = 0;  // FastScan blocks of counts_
    uint64_t fixed_bytes_;
    size_t budget_bytes_;
    size_t record_bytes_;
    size_t num_workers_;
};

bool on_same_file_system(const std::string& first, const std::string& second) {
    struct stat first_info{};
    struct stat second_info{};
    return ::stat(first.c_str(), &first_info) == 0 &&
           ::stat(second.c_str(), &second_info) == 0 &&
           first_info.st_dev == second_info.st_dev;
}

}  // namespace

template <class T>
std::vector<float> train_centers(
    const T* data,
    size_t num_points,
    size_t dim,
    size_t num_clusters,
    MetricType metric,
    const RaBitQKMeansParameters& cp
) {
    // Match LloydKMeans sampling before converting uint8 rows to float. At the
    // sample limit, k-means trains on these rows without sampling again.
    const size_t sample_ratio = cp.max_points_per_centroid;
    const bool sampled =
        sample_ratio != 0 && sample_ratio <= (num_points - 1) / num_clusters;
    std::vector<float> gathered;
    const float* rows = nullptr;
    size_t num_rows = num_points;
    if (sampled) {
        const std::vector<size_t> indices = clustering::detail::sample_training_points(
            num_points, num_clusters * sample_ratio, cp.seed
        );
        num_rows = indices.size();
        gathered.resize(num_rows * dim);
        index_detail::parallel_for(
            0,
            div_round_up(num_rows, kRowsPerTask),
            cp.num_threads,
            [&](size_t task, size_t /*thread*/) {
                const size_t end = std::min(num_rows, (task + 1) * kRowsPerTask);
                for (size_t row = task * kRowsPerTask; row < end; ++row) {
                    std::copy_n(data + (indices[row] * dim), dim, &gathered[row * dim]);
                }
            }
        );
        rows = gathered.data();
    } else if constexpr (std::is_same_v<T, float>) {
        rows = data;
    } else {
        gathered.assign(data, data + (num_points * dim));
        rows = gathered.data();
    }

    // Only IP needs assignments to rescale the centroids.
    const bool inner_product = metric == METRIC_IP;
    std::vector<float> centroids;
    std::vector<PID> assignments;
    const auto fit = [&](auto& kmeans) {
        if (inner_product) {
            kmeans.train(num_rows, rows);
        } else {
            kmeans.train_centroids(num_rows, rows);
        }
        centroids = std::move(kmeans.centroids);
        assignments = std::move(kmeans.assignments);
    };
    if (num_clusters <= ivf::kMaxRaBitQKMeansClusters) {
        rabitqkmeans::RaBitQKMeans kmeans(dim, num_clusters, cp);
        fit(kmeans);
    } else {
        qgkmeans::QGKMeansParameters qg_cp;  // Default graph settings
        clustering::detail::copy_shared_parameters(cp, qg_cp);
        qgkmeans::QGKMeans kmeans(dim, num_clusters, qg_cp);
        fit(kmeans);
    }
    if (!inner_product) {
        return centroids;
    }
    return inner_product_centers(
        centroids.data(),
        num_clusters,
        dim,
        rows,
        assignments.data(),
        num_rows,
        cp.num_threads
    );
}

std::vector<float> inner_product_centers(
    const float* centroids,
    size_t num_clusters,
    size_t dim,
    const float* rows,
    const PID* assignments,
    size_t num_rows,
    size_t num_threads
) {
    // Preserve row order within each cluster for reproducible sums.
    std::vector<size_t> starts(num_clusters + 1, 0);
    for (size_t row = 0; row < num_rows; ++row) {
        ++starts[assignments[row] + 1];
    }
    for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
        starts[cluster + 1] += starts[cluster];
    }
    std::vector<size_t> members(num_rows);
    {
        std::vector<size_t> next(starts.begin(), starts.end() - 1);
        for (size_t row = 0; row < num_rows; ++row) {
            members[next[assignments[row]]++] = row;
        }
    }
    // s = <mean of the cluster's rows, u> / <u, u>; 0 marks a cluster without one.
    std::vector<double> scales(num_clusters, 0.0);
    index_detail::parallel_for(
        0, num_clusters, num_threads, [&](size_t cluster, size_t /*thread*/) {
            const float* centroid = centroids + (cluster * dim);
            const double centroid_sqr = clustering::detail::l2norm_sqr_f64(centroid, dim);
            const size_t count = starts[cluster + 1] - starts[cluster];
            if (count == 0 || !(centroid_sqr > 0.0)) {
                return;
            }
            double sum = 0.0;
            for (size_t i = starts[cluster]; i < starts[cluster + 1]; ++i) {
                const float* row = rows + (members[i] * dim);
                double product = 0.0;
                for (size_t d = 0; d < dim; ++d) {
                    product += static_cast<double>(row[d]) * centroid[d];
                }
                sum += product;
            }
            const double scale = (sum / static_cast<double>(count)) / centroid_sqr;
            if (scale > 0.0 && std::isfinite(scale)) {
                scales[cluster] = scale;
            }
        }
    );
    double positive_sum = 0.0;
    size_t positive = 0;
    for (const double scale : scales) {
        if (scale > 0.0) {
            positive_sum += scale;
            ++positive;
        }
    }
    const double fallback =
        positive == 0 ? 1.0 : positive_sum / static_cast<double>(positive);
    std::vector<float> centers(num_clusters * dim);
    for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
        const double scale = scales[cluster] > 0.0 ? scales[cluster] : fallback;
        for (size_t d = 0; d < dim; ++d) {
            centers[(cluster * dim) + d] = static_cast<float>(
                scale * static_cast<double>(centroids[(cluster * dim) + d])
            );
        }
    }
    return centers;
}

template std::vector<float> train_centers(
    const float* data,
    size_t num_points,
    size_t dim,
    size_t num_clusters,
    MetricType metric,
    const RaBitQKMeansParameters& cp
);
template std::vector<float> train_centers(
    const uint8_t* data,
    size_t num_points,
    size_t dim,
    size_t num_clusters,
    MetricType metric,
    const RaBitQKMeansParameters& cp
);

IvfSsd::IvfSsd(const Settings& settings)
    : settings_(settings), padded_dim_(round_up_to_multiple(settings.dim, size_t{64})) {
    rotator_.reset(
        choose_rotator<float>(
            settings_.dim, RotatorType::FhtBlockRotator, padded_dim_, settings_.seed
        )
    );
}

IvfSsd::IvfSsd(const Settings& settings, std::unique_ptr<Rotator<float>> rotator)
    : settings_(settings)
    , padded_dim_(rotator->padded_dim())
    , rotator_(std::move(rotator)) {}

IvfSsd::~IvfSsd() = default;

std::unique_ptr<IvfSsd> IvfSsd::load(
    const std::string& filename, const IvfSsdLoadOptions& options
) {
    LoadedIndex loaded = read_index(filename, options);
    Settings settings;
    settings.dim = loaded.layout.dim;
    settings.num_clusters = loaded.clusters.num_clusters();
    settings.metric = loaded.metric;
    settings.nbits = loaded.layout.nbits;
    settings.routing = loaded.router->routing();
    settings.mem_dim = loaded.layout.mem_dim;
    settings.num_inner_clusters = loaded.router->num_inner_clusters();
    settings.seed = loaded.seed;
    std::unique_ptr<IvfSsd> engine(new IvfSsd(settings, std::move(loaded.rotator)));
    if (loaded.metric == METRIC_IP) {
        compute_center_norms(
            loaded.rotated_centers.data(),
            settings.num_clusters,
            engine->padded_dim_,
            options.num_threads.value_or(0),
            engine->center_sqr_norms_,
            engine->center_norms_
        );
    }
    engine->layout_ = loaded.layout;
    engine->router_ = std::move(loaded.router);
    engine->clusters_ = std::move(loaded.clusters);
    engine->codes_ = std::move(loaded.codes);
    engine->ids_ = std::move(loaded.ids);
    engine->file_ = std::move(loaded.file);
    engine->num_stored_points_ = engine->clusters_.num_points;
    engine->phase_ = Phase::Stored;
    // Only the norms need to outlive the loaded centers.
    return engine;
}

template <class T>
void IvfSsd::train(const T* data, size_t num_points, const RaBitQKMeansParameters& cp) {
    assert(phase_ == Phase::Untrained || phase_ == Phase::Trained);
    if (data == nullptr) {
        throw std::invalid_argument("IVF-SSD training data must not be null");
    }
    if (num_points < settings_.num_clusters) {
        throw std::invalid_argument("IVF-SSD training needs at least num_clusters points");
    }
    const size_t dim = settings_.dim;
    if (num_points > std::numeric_limits<size_t>::max() / sizeof(float) / dim) {
        throw std::invalid_argument("IVF-SSD training data exceeds addressable storage");
    }
    if constexpr (std::is_same_v<T, float>) {
        // Validate every row, including those outside the training sample.
        check_coordinates(data, num_points * dim, dim, "IVF-SSD training data");
    }
    const std::vector<float> centers =
        train_centers(data, num_points, dim, settings_.num_clusters, settings_.metric, cp);
    set_centers(centers.data(), cp.num_threads, &cp, nullptr);
}

template void IvfSsd::train<float>(
    const float*, size_t, const rabitqkmeans::RaBitQKMeansParameters&
);
template void IvfSsd::train<uint8_t>(
    const uint8_t*, size_t, const rabitqkmeans::RaBitQKMeansParameters&
);

void IvfSsd::set_centroids(
    const float* centroids, size_t num_threads, const RaBitQKMeansParameters& cp
) {
    assert(phase_ == Phase::Untrained || phase_ == Phase::Trained);
    if (centroids == nullptr) {
        throw std::invalid_argument("IVF-SSD centroids must not be null");
    }
    const size_t dim = settings_.dim;
    check_coordinates(centroids, settings_.num_clusters * dim, dim, "IVF-SSD centroids");
    set_centers(centroids, num_threads, &cp, nullptr);
}

void IvfSsd::set_centroids(
    const float* centroids,
    const float* inner_centroids,
    size_t num_inner_clusters,
    const PID* inner_cluster_ids,
    size_t num_threads
) {
    assert(phase_ == Phase::Untrained || phase_ == Phase::Trained);
    assert(settings_.routing == Routing::IRQ);
    const size_t num_clusters = settings_.num_clusters;
    assert(num_inner_clusters != 0 && num_inner_clusters <= num_clusters);
    if (centroids == nullptr) {
        throw std::invalid_argument("IVF-SSD centroids must not be null");
    }
    if (inner_centroids == nullptr) {
        throw std::invalid_argument("IVF-SSD inner centroids must not be null");
    }
    if (inner_cluster_ids == nullptr) {
        throw std::invalid_argument("IVF-SSD inner cluster IDs must not be null");
    }
    const size_t dim = settings_.dim;
    check_coordinates(centroids, num_clusters * dim, dim, "IVF-SSD centroids");
    check_coordinates(
        inner_centroids, num_inner_clusters * dim, dim, "IVF-SSD inner centroids"
    );
    for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
        if (inner_cluster_ids[cluster] >= num_inner_clusters) {
            throw std::invalid_argument("IVF-SSD inner cluster ID is out of range");
        }
    }
    InnerClustering inner;
    inner.num_inner_clusters = num_inner_clusters;
    inner.centroids.resize(num_inner_clusters * padded_dim_);
    index_detail::parallel_for(
        0,
        num_inner_clusters,
        num_threads,
        [&](size_t i, size_t /*thread*/) {
            rotator_->rotate(
                inner_centroids + (i * dim), inner.centroids.data() + (i * padded_dim_)
            );
        },
        /*reuse_workers=*/true
    );
    inner.assignments.assign(inner_cluster_ids, inner_cluster_ids + num_clusters);
    set_centers(centroids, num_threads, nullptr, &inner);
}

void IvfSsd::set_centers(
    const float* centers,
    size_t num_threads,
    const RaBitQKMeansParameters* cp,
    InnerClustering* inner
) {
    const size_t num_clusters = settings_.num_clusters;
    const size_t dim = settings_.dim;
    const MetricType metric = settings_.metric;
    // Use caller-supplied centers without rescaling.
    FloatStorage original(centers, centers + (num_clusters * dim));
    FloatStorage rotated(num_clusters * padded_dim_);
    index_detail::parallel_for(
        0,
        num_clusters,
        num_threads,
        [&](size_t cluster, size_t /*thread*/) {
            rotator_->rotate(
                centers + (cluster * dim), rotated.data() + (cluster * padded_dim_)
            );
        },
        /*reuse_workers=*/true
    );
    std::unique_ptr<Router> router;
    {
        const std::vector<float> routing_vectors = make_routing_vectors(
            rotated.data(), num_clusters, padded_dim_, metric, num_threads
        );
        InnerClustering trained;
        if (settings_.routing == Routing::IRQ && inner == nullptr) {
            const size_t num_inner_clusters =
                settings_.num_inner_clusters != 0
                    ? settings_.num_inner_clusters
                    : default_num_inner_clusters(num_clusters);
            trained = train_inner_clustering(
                routing_vectors.data(),
                num_clusters,
                padded_dim_,
                num_inner_clusters,
                metric,
                index_facade::with_num_threads(*cp, num_threads)
            );
            inner = &trained;
        }
        router = build_router(
            settings_.routing,
            metric,
            routing_vectors.data(),
            num_clusters,
            padded_dim_,
            settings_.routing == Routing::IRQ ? inner : nullptr,
            num_threads
        );
    }
    std::vector<float> sqr_norms;
    std::vector<float> norms;
    if (metric == METRIC_IP) {
        compute_center_norms(
            rotated.data(), num_clusters, padded_dim_, num_threads, sqr_norms, norms
        );
    }

    // Commit. Nothing below can throw.
    centers_ = std::move(original);
    rotated_centers_ = std::move(rotated);
    center_sqr_norms_ = std::move(sqr_norms);
    center_norms_ = std::move(norms);
    router_ = std::move(router);
    phase_ = Phase::Trained;
}

template <class T>
Id IvfSsd::add(const T* data, size_t num_points, const AddOptions& options) {
    assert(phase_ == Phase::Trained || phase_ == Phase::Collecting);
    const auto first_id = static_cast<Id>(num_stored_points_);
    if (num_points == 0) {
        return first_id;
    }
    assert(data != nullptr);
    constexpr RawType type = element_type<T>();
    if (point_type_.has_value() && *point_type_ != type) {
        throw std::invalid_argument(
            std::string("IVF-SSD add data is ") + element_name(type) +
            ", but earlier adds were " + element_name(*point_type_)
        );
    }
    const size_t dim = settings_.dim;
    const size_t num_clusters = settings_.num_clusters;
    if (num_points > std::numeric_limits<size_t>::max() / sizeof(float) / padded_dim_) {
        throw std::invalid_argument("IVF-SSD add data exceeds addressable storage");
    }
    if (num_points > kMaxPoints - num_stored_points_) {
        throw std::invalid_argument("IVF-SSD point count exceeds the supported ID range");
    }
    if constexpr (std::is_same_v<T, float>) {
        check_coordinates(data, num_points * dim, dim, "IVF-SSD add data");
    }
    if (options.cluster_ids != nullptr) {
        for (size_t i = 0; i < num_points; ++i) {
            if (options.cluster_ids[i] >= num_clusters) {
                throw std::invalid_argument("IVF-SSD cluster ID is out of range");
            }
        }
    }

    // The first add fixes the element type, and with it the layout and the records.
    Layout layout = layout_;
    std::unique_ptr<Collector> new_collector;
    Collector* collector = collector_.get();
    if (!point_type_.has_value()) {
        layout = make_layout(
            dim,
            padded_dim_,
            settings_.nbits,
            settings_.mem_dim,
            settings_.nbits == 32 ? std::optional<RawType>(type) : std::nullopt
        );
        std::optional<std::string> scratch_parent;
        if (settings_.memory_budget_bytes.has_value()) {
            scratch_parent = settings_.scratch_dir;
        }
        new_collector = std::make_unique<Collector>(
            num_clusters, KeptRecord(layout).bytes(), std::move(scratch_parent)
        );
        collector = new_collector.get();
    }
    const size_t record_bytes = collector->record_bytes();
    const size_t num_workers = resolve_num_threads(options.num_threads.value_or(0));
    std::optional<Collector::Mark> mark;
    if (new_collector == nullptr) {
        mark = collector->mark();
    }

    try {
        size_t block_rows =
            std::max<size_t>(1, kMaxComputeBlockBytes / (sizeof(float) * padded_dim_));
        std::optional<AddBudget> budget;
        if (settings_.memory_budget_bytes.has_value()) {
            budget.emplace(
                layout,
                collector->cluster_counts(),
                num_stored_points_,
                fixed_resident_bytes(),
                *settings_.memory_budget_bytes,
                record_bytes
            );
            const BudgetShare share = budget->share();
            block_rows = share.block_rows;
            // The stage need not hold more than this add's records.
            collector->set_stage_bytes(
                static_cast<size_t>(std::min<uint64_t>(
                    share.stage_bytes, checked_mul(num_points, record_bytes)
                ))
            );
        }
        block_rows = std::min(block_rows, num_points);

        quant::RabitqConfig config;
        if (options.fast_quantization && layout.ex_bits != 0) {
            config = quant::faster_config(padded_dim_, layout.ex_bits + 1);
        }
        std::vector<PointEncoder> encoders;
        encoders.reserve(num_workers);
        for (size_t worker = 0; worker < num_workers; ++worker) {
            encoders.emplace_back(layout, settings_.metric, config);
        }
        // uint8 rows are widened to float32 before rotation, one row per worker.
        std::vector<std::vector<float>> widened;
        if constexpr (std::is_same_v<T, uint8_t>) {
            widened.assign(num_workers, std::vector<float>(dim));
        }
        FloatStorage rotated(block_rows * padded_dim_);
        ByteStorage records(block_rows * record_bytes);
        std::vector<PID> assigned(options.cluster_ids == nullptr ? block_rows : 0);

        for (size_t first = 0; first < num_points; first += block_rows) {
            const size_t rows = std::min(block_rows, num_points - first);
            const T* block = data + (first * dim);
            index_detail::parallel_for(
                0, rows, num_workers, [&](size_t row, size_t worker) {
                    float* rotated_row = rotated.data() + (row * padded_dim_);
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        float* values = widened[worker].data();
                        std::copy_n(block + (row * dim), dim, values);
                        rotator_->rotate(values, rotated_row);
                    } else {
                        rotator_->rotate(block + (row * dim), rotated_row);
                    }
                }
            );
            const PID* cluster_ids = nullptr;
            if (options.cluster_ids != nullptr) {
                cluster_ids = options.cluster_ids + first;
            } else {
                router_->assign(rotated.data(), rows, num_workers, assigned.data());
                cluster_ids = assigned.data();
            }
            if (budget.has_value()) {
                budget->count(cluster_ids, rows);
            }
            const uint64_t block_id = num_stored_points_ + first;
            index_detail::parallel_for(
                0, rows, num_workers, [&](size_t row, size_t worker) {
                    const PID cluster = cluster_ids[row];
                    encoders[worker].encode(
                        block + (row * dim),
                        rotated.data() + (row * padded_dim_),
                        centers_.data() + (static_cast<size_t>(cluster) * dim),
                        rotated_centers_.data() +
                            (static_cast<size_t>(cluster) * padded_dim_),
                        cluster,
                        block_id + row,
                        records.data() + (row * record_bytes)
                    );
                }
            );
            collector->append(records.data(), rows, num_workers);
        }
        collector->flush(num_workers);
    } catch (...) {
        if (mark.has_value()) {
            collector->rollback(*mark);
        }
        throw;
    }

    // Commit. Nothing below can throw.
    if (new_collector != nullptr) {
        layout_ = layout;
        collector_ = std::move(new_collector);
        point_type_ = type;
    }
    num_stored_points_ += num_points;
    phase_ = Phase::Collecting;
    return first_id;
}

template Id IvfSsd::add<float>(const float*, size_t, const AddOptions&);
template Id IvfSsd::add<uint8_t>(const uint8_t*, size_t, const AddOptions&);

void IvfSsd::save(const std::string& filename, size_t num_threads) {
    assert(phase_ == Phase::Collecting);
    Collector& collector = *collector_;
    const size_t num_clusters = settings_.num_clusters;
    const std::vector<uint64_t>& counts = collector.cluster_counts();
    ClusterTable clusters = make_cluster_table(layout_, counts.data(), num_clusters);
    const unsigned id_bits =
        forced_id_bits_ != 0 ? forced_id_bits_ : id_bits_for(clusters.num_points);
    const size_t num_workers = resolve_num_threads(num_threads);
    const uint64_t list_bytes = clusters.code_bytes + (clusters.num_points * (id_bits / 8));
    std::optional<uint64_t> group_bytes;
    if (settings_.memory_budget_bytes.has_value()) {
        group_bytes = share_budget(
                          *settings_.memory_budget_bytes,
                          list_bytes + fixed_resident_bytes(),
                          num_workers,
                          save_worker_bytes(layout_),
                          collector.record_bytes(),
                          padded_dim_
        )
                          .group_bytes;
    }
    const SavePlan plan = plan_save(collector, group_bytes);
    const uint64_t fingerprint =
        centers_fingerprint(rotated_centers_.data(), rotated_centers_.size());

    BuiltLists built;
    std::unique_ptr<DirectFile> file;
    // Once build_lists starts, a budgeted save may have consumed scratch records. Find a
    // main file that cannot be opened and a lack of space before that.
    bool writing = false;
    try {
        // For regular files, any failure before the first rename leaves the old index
        // intact. Finish both writes, then rename the companion first.
        index_detail::save_replacing(filename, [&](const std::string& main_path) {
            index_detail::save_replacing(
                filename + kCompanionSuffix, [&](const std::string& companion_path) {
                    DirectWriter writer(companion_path);
                    std::ofstream main_file = open_main_file(main_path);
                    if (const auto available = writer.free_bytes()) {
                        uint64_t main_bytes = 0;
                        if (on_same_file_system(main_path, companion_path)) {
                            // The rest of the main file is negligible.
                            main_bytes =
                                list_bytes + (rotated_centers_.size() * sizeof(float));
                            for (const auto& section : router_->sections()) {
                                main_bytes += section.size;
                            }
                        }
                        const uint64_t needed = space_needed(
                            clusters,
                            plan,
                            main_bytes,
                            on_same_file_system(collector.scratch_dir(), companion_path)
                        );
                        if (*available < needed) {
                            throw std::runtime_error(
                                "IVF-SSD cannot save " + filename + ": " +
                                std::to_string(needed) + " bytes of free space needed, " +
                                std::to_string(*available) + " available"
                            );
                        }
                        // Leave a 1% margin when preallocating.
                        const uint64_t bytes = companion_bytes(clusters);
                        if (*available >= bytes + (bytes / 100)) {
                            writer.preallocate(bytes);
                        }
                    }
                    writing = true;
                    built = build_lists(
                        layout_,
                        clusters,
                        plan,
                        id_bits,
                        fingerprint,
                        collector,
                        [&writer](const char* pages, size_t size, uint64_t offset) {
                            writer.write_at(pages, size, offset);
                        },
                        num_workers
                    );
                    PageBuffer page(kPageBytes);
                    encode_header_page(
                        make_header_page(
                            layout_, clusters, settings_.metric, fingerprint, built.build_id
                        ),
                        page.data()
                    );
                    writer.write_at(page.data(), kPageBytes, 0);
                    writer.close();
                    // The descriptor remains valid across rename.
                    file = std::make_unique<DirectFile>(companion_path);

                    MainFileContents contents;
                    contents.layout = &layout_;
                    contents.clusters = &clusters;
                    contents.metric = settings_.metric;
                    contents.seed = settings_.seed;
                    contents.rotator = rotator_.get();
                    contents.rotated_centers = rotated_centers_.data();
                    contents.router = router_.get();
                    contents.codes = built.codes.data();
                    contents.ids = &built.ids;
                    contents.params.num_clusters = num_clusters;
                    contents.params.mem_dim = layout_.mem_dim;
                    contents.params.routing = settings_.routing;
                    contents.params.num_inner_clusters = router_->num_inner_clusters();
                    contents.params.data_pages = clusters.data_pages;
                    contents.params.build_id = built.build_id;
                    contents.companion.size = companion_bytes(clusters);
                    contents.companion.fingerprint = fingerprint;
                    write_main_file(main_file, contents);
                }
            );
        });
    } catch (...) {
        if (writing && collector.budgeted()) {
            drop_points();
        }
        throw;
    }

    // Commit. Nothing below can throw. Keep the router and IP center norms for
    // search and release the build records and encoding centers.
    clusters_ = std::move(clusters);
    codes_ = std::move(built.codes);
    ids_ = std::move(built.ids);
    file_ = std::move(file);
    collector_.reset();
    FloatStorage().swap(centers_);
    FloatStorage().swap(rotated_centers_);
    phase_ = Phase::Stored;
}

void IvfSsd::search(
    const float* queries,
    size_t num_queries,
    size_t k,
    Id* ids,
    float* distances,
    const IvfSsdSearchOptions& options,
    IvfSsdSearchStats* stats
) const {
    assert(phase_ == Phase::Stored);
    StoredIndex index;
    index.layout = &layout_;
    index.clusters = &clusters_;
    index.codes = codes_.data();
    index.ids = &ids_;
    index.metric = settings_.metric;
    index.rotator = rotator_.get();
    index.router = router_.get();
    index.file = file_.get();
    if (settings_.metric == METRIC_IP) {
        index.center_norms = center_norms_.data();
        index.center_sqr_norms = center_sqr_norms_.data();
    }
    ::rabitqlib::ivf_ssd::detail::search(
        index, workers_, queries, num_queries, k, ids, distances, options, stats
    );
}

size_t IvfSsd::num_inner_clusters() const {
    return router_ != nullptr ? router_->num_inner_clusters() : 0;
}

size_t IvfSsd::num_points() const {
    return phase_ == Phase::Stored ? static_cast<size_t>(num_stored_points_) : 0;
}

uint64_t IvfSsd::fixed_resident_bytes() const {
    const uint64_t num_floats = centers_.size() + rotated_centers_.size() +
                                center_sqr_norms_.size() + center_norms_.size();
    // The cluster table has four 64-bit values per cluster.
    return (num_floats * sizeof(float)) + (settings_.num_clusters * 4 * sizeof(uint64_t)) +
           router_->memory_bytes() + rotator_->dump_bytes();
}

void IvfSsd::drop_points() noexcept {
    collector_.reset();
    point_type_.reset();
    layout_ = Layout{};
    num_stored_points_ = 0;
    settings_.count_from_first_add = false;
    phase_ = Phase::Trained;
}

}  // namespace rabitqlib::ivf_ssd::detail
