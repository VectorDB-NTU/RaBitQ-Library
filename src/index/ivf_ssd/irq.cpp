#include "irq.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../clustering/kmeans_internal.hpp"
#include "../common/cosine.hpp"
#include "../common/parallel_for.hpp"
#include "../format/format2.hpp"
#include "persistence.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/estimator.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
namespace format2 = index_detail::format2;

struct IrqScratch final : RoutingScratch {
    FloatStorage normalized_query;       // METRIC_IP: the query scaled to unit norm
    std::vector<float> inner_distances;  // to each inner centroid
    std::vector<uint32_t> inner_order;   // inner clusters, nearest first
    std::vector<float> lut_scratch;
    std::vector<uint16_t> lut_u16_scratch;
    SplitBatchQuery<float> query_wrapper;
    NearestClusters nearest;
    std::array<float, fastscan::kBatchSize> estimated_distances{};
    std::array<float, fastscan::kBatchSize> lower_bounds{};
    std::array<float, fastscan::kBatchSize> ip_x0_qr{};
};

// Each array ends with a sentinel offset equal to the total size.
struct InnerOffsets {
    std::vector<uint64_t> members;
    std::vector<uint64_t> batches;  // bytes
    std::vector<uint64_t> records;  // bytes
};

InnerOffsets inner_offsets(const std::vector<uint64_t>& sizes, size_t padded_dim) {
    const uint64_t batch_bytes = BatchDataMap<float>::data_bytes(padded_dim);
    const uint64_t record_bytes = ExDataMap<float>::data_bytes(padded_dim, kIrqExBits);
    InnerOffsets offsets;
    offsets.members.assign(sizes.size() + 1, 0);
    offsets.batches.assign(sizes.size() + 1, 0);
    offsets.records.assign(sizes.size() + 1, 0);
    for (size_t inner = 0; inner < sizes.size(); ++inner) {
        offsets.members[inner + 1] = offsets.members[inner] + sizes[inner];
        offsets.batches[inner + 1] =
            offsets.batches[inner] + (num_blocks(sizes[inner]) * batch_bytes);
        offsets.records[inner + 1] = offsets.records[inner] + (sizes[inner] * record_bytes);
    }
    return offsets;
}

uint64_t routing_section_bytes(
    const InnerOffsets& offsets,
    size_t num_clusters,
    size_t padded_dim,
    size_t num_inner_clusters
) {
    return (num_inner_clusters * padded_dim * sizeof(float)) +
           (num_clusters * sizeof(PID)) + offsets.batches.back() + offsets.records.back();
}
}  // namespace

size_t default_num_inner_clusters(size_t num_clusters) {
    return std::max<size_t>(1, (num_clusters + 500) / 1000);
}

InnerClustering train_inner_clustering(
    const float* routing_vectors,
    size_t num_clusters,
    size_t padded_dim,
    size_t num_inner_clusters,
    MetricType metric,
    const rabitqkmeans::RaBitQKMeansParameters& cp
) {
    assert(num_inner_clusters != 0 && num_inner_clusters <= num_clusters);
    std::vector<float> centroids;
    if (num_inner_clusters <= ivf::kMaxRaBitQKMeansClusters) {
        rabitqkmeans::RaBitQKMeans kmeans(padded_dim, num_inner_clusters, cp);
        kmeans.train_centroids(num_clusters, routing_vectors);
        centroids = std::move(kmeans.centroids);
    } else {
        qgkmeans::QGKMeansParameters qg_cp;  // Default graph settings
        clustering::detail::copy_shared_parameters(cp, qg_cp);
        qgkmeans::QGKMeans kmeans(padded_dim, num_inner_clusters, qg_cp);
        kmeans.train_centroids(num_clusters, routing_vectors);
        centroids = std::move(kmeans.centroids);
    }

    InnerClustering inner;
    inner.num_inner_clusters = num_inner_clusters;
    inner.centroids.assign(centroids.begin(), centroids.end());
    inner.assignments.resize(num_clusters);
    // Assign exactly by minimum L2 distance or maximum inner product.
    std::vector<float> distances(num_clusters);
    clustering::detail::exact_assign(
        routing_vectors,
        inner.centroids.data(),
        num_clusters,
        padded_dim,
        num_inner_clusters,
        metric == METRIC_IP,
        static_cast<uint32_t>(resolve_num_threads(cp.num_threads)),
        inner.assignments.data(),
        distances.data()
    );
    return inner;
}

void NearestClusters::reset(size_t capacity) {
    heap_.clear();
    heap_.reserve(capacity);
    capacity_ = capacity;
}

float NearestClusters::top_distance() const {
    return capacity_ != 0 && heap_.size() == capacity_ ? heap_.front().distance
                                                       : std::numeric_limits<float>::max();
}

void NearestClusters::insert(PID cluster_id, float distance) {
    const auto farther = [](const Probe& a, const Probe& b) {
        return a.distance < b.distance;
    };
    if (heap_.size() < capacity_) {
        heap_.emplace_back(cluster_id, distance);
        std::push_heap(heap_.begin(), heap_.end(), farther);
    } else if (capacity_ != 0 && distance < heap_.front().distance) {
        std::pop_heap(heap_.begin(), heap_.end(), farther);
        heap_.back() = Probe(cluster_id, distance);
        std::push_heap(heap_.begin(), heap_.end(), farther);
    }
}

const std::vector<Probe>& NearestClusters::sort() {
    std::sort_heap(heap_.begin(), heap_.end(), [](const Probe& a, const Probe& b) {
        return a.distance < b.distance;
    });
    return heap_;
}

IrqRouter::IrqRouter(MetricType metric, size_t num_clusters, size_t padded_dim)
    : metric_(metric), num_clusters_(num_clusters), padded_dim_(padded_dim) {}

void IrqRouter::build(
    const float* routing_vectors, const InnerClustering& inner, size_t num_threads
) {
    const size_t num_inner_clusters = inner.num_inner_clusters;
    assert(num_inner_clusters != 0 && num_inner_clusters <= num_clusters_);
    assert(inner.centroids.size() == num_inner_clusters * padded_dim_);
    assert(inner.assignments.size() == num_clusters_);
    std::vector<uint64_t> sizes(num_inner_clusters, 0);
    for (const PID inner_cluster : inner.assignments) {
        assert(inner_cluster < num_inner_clusters);
        ++sizes[inner_cluster];
    }

    // Members of each inner cluster in increasing cluster ID.
    InnerOffsets offsets = inner_offsets(sizes, padded_dim_);
    std::vector<PID> members(num_clusters_);
    {
        std::vector<uint64_t> next(offsets.members.begin(), offsets.members.end() - 1);
        for (size_t cluster = 0; cluster < num_clusters_; ++cluster) {
            members[next[inner.assignments[cluster]]++] = static_cast<PID>(cluster);
        }
    }
    FloatStorage inner_centroids(inner.centroids.begin(), inner.centroids.end());
    // Keep unused lanes of tail blocks zero.
    ByteStorage batch_data(static_cast<size_t>(offsets.batches.back()));
    ByteStorage ex_data(static_cast<size_t>(offsets.records.back()));

    // Encode every member as an L2 residual, including for normalized IP routing.
    // Inner clusters write disjoint ranges, so thread scheduling cannot affect the codes.
    const size_t batch_bytes = BatchDataMap<float>::data_bytes(padded_dim_);
    const size_t record_bytes = ExDataMap<float>::data_bytes(padded_dim_, kIrqExBits);
    const size_t num_workers =
        std::min(resolve_num_threads(num_threads), num_inner_clusters);
    std::vector<FloatStorage> gathered(
        num_workers, FloatStorage(fastscan::kBatchSize * padded_dim_)
    );
    index_detail::omp_for_dynamic(
        num_inner_clusters, num_workers, [&](size_t inner_cluster, size_t worker) {
            const auto size = static_cast<size_t>(sizes[inner_cluster]);
            const float* centroid = inner_centroids.data() + (inner_cluster * padded_dim_);
            const PID* ids = members.data() + offsets.members[inner_cluster];
            char* batch = batch_data.data() + offsets.batches[inner_cluster];
            char* records = ex_data.data() + offsets.records[inner_cluster];
            float* rows = gathered[worker].data();
            for (size_t first = 0; first < size; first += fastscan::kBatchSize) {
                const size_t count = std::min(fastscan::kBatchSize, size - first);
                for (size_t row = 0; row < count; ++row) {
                    std::copy_n(
                        routing_vectors +
                            (static_cast<size_t>(ids[first + row]) * padded_dim_),
                        padded_dim_,
                        rows + (row * padded_dim_)
                    );
                }
                quant::quantize_split_batch(
                    rows,
                    centroid,
                    count,
                    padded_dim_,
                    kIrqExBits,
                    batch,
                    records,
                    METRIC_L2,
                    quant::RabitqConfig{}
                );
                batch += batch_bytes;
                records += count * record_bytes;
            }
        }
    );

    num_inner_clusters_ = num_inner_clusters;
    inner_centroids_ = std::move(inner_centroids);
    inner_sizes_ = std::move(sizes);
    batch_offsets_ = std::move(offsets.batches);
    ex_offsets_ = std::move(offsets.records);
    member_offsets_ = std::move(offsets.members);
    members_ = std::move(members);
    batch_data_ = std::move(batch_data);
    ex_data_ = std::move(ex_data);
}

void IrqRouter::read(size_t num_inner_clusters, format2::Reader& reader) {
    assert(num_inner_clusters != 0 && num_inner_clusters <= num_clusters_);
    // [u32 extra bits][u32 reserved][u64 size of each inner cluster], checksummed.
    const format2::Section& sizes_section =
        reader.require(kIrqSizesSection, 8 + (uint64_t{8} * num_inner_clusters));
    const std::vector<uint8_t> sizes_data = reader.read_all(sizes_section);
    const uint32_t ex_bits = format2::get_u32(sizes_data.data());
    if (ex_bits != kIrqExBits) {
        throw FormatError(
            "IVF-SSD IRQ routing has " + std::to_string(ex_bits) + " extra bits; only " +
            std::to_string(kIrqExBits) + " are supported"
        );
    }
    if (format2::get_u32(sizes_data.data() + 4) != 0) {
        throw FormatError("IVF-SSD IRQ routing has a non-zero reserved field");
    }
    std::vector<uint64_t> sizes(num_inner_clusters);
    uint64_t total = 0;
    bool fits = true;
    for (size_t inner = 0; inner < num_inner_clusters && fits; ++inner) {
        sizes[inner] = format2::get_u64(sizes_data.data() + 8 + (8 * inner));
        fits = sizes[inner] <= num_clusters_ - total;
        total += fits ? sizes[inner] : 0;
    }
    if (!fits || total != num_clusters_) {
        throw FormatError(
            "IVF-SSD IRQ inner cluster sizes do not sum to the cluster count"
        );
    }

    // The sizes sum to the cluster count, so no total overflows.
    InnerOffsets offsets = inner_offsets(sizes, padded_dim_);
    const format2::Section& routing_section = reader.require(
        kIrqRoutingSection,
        routing_section_bytes(offsets, num_clusters_, padded_dim_, num_inner_clusters)
    );

    // [inner centroids][member IDs][FastScan blocks][extra-bit records]
    FloatStorage inner_centroids(num_inner_clusters * padded_dim_);
    std::vector<PID> members(num_clusters_);
    ByteStorage batch_data(static_cast<size_t>(offsets.batches.back()));
    ByteStorage ex_data(static_cast<size_t>(offsets.records.back()));
    format2::SectionInput routing_input = reader.open(routing_section);
    routing_input.read(inner_centroids.data(), inner_centroids.size() * sizeof(float));
    routing_input.read(members.data(), members.size() * sizeof(PID));
    routing_input.read(batch_data.data(), batch_data.size());
    routing_input.read(ex_data.data(), ex_data.size());
    // Sorting by inner distance requires finite coordinates.
    if (!all_finite(inner_centroids.data(), inner_centroids.size())) {
        throw FormatError("IVF-SSD IRQ inner centroids must be finite");
    }
    std::vector<bool> seen(num_clusters_, false);
    for (const PID cluster : members) {
        if (cluster >= num_clusters_ || seen[cluster]) {
            throw FormatError(
                "IVF-SSD IRQ member IDs are not a permutation of the cluster IDs"
            );
        }
        seen[cluster] = true;
    }

    num_inner_clusters_ = num_inner_clusters;
    inner_centroids_ = std::move(inner_centroids);
    inner_sizes_ = std::move(sizes);
    batch_offsets_ = std::move(offsets.batches);
    ex_offsets_ = std::move(offsets.records);
    member_offsets_ = std::move(offsets.members);
    members_ = std::move(members);
    batch_data_ = std::move(batch_data);
    ex_data_ = std::move(ex_data);
}

std::unique_ptr<RoutingScratch> IrqRouter::make_scratch() const {
    return std::make_unique<IrqScratch>();
}

void IrqRouter::route(
    const float* rotated_query,
    size_t nprobe,
    size_t inner_nprobe,
    RoutingScratch& scratch,
    std::vector<Probe>& probes
) const {
    assert(nprobe != 0 && nprobe <= num_clusters_ && inner_nprobe != 0);
    assert(dynamic_cast<IrqScratch*>(&scratch) != nullptr);
    auto* state = static_cast<IrqScratch*>(&scratch);

    // For IP, normalize the query too so L2 ranks unit vectors by cosine similarity.
    const float* query = rotated_query;
    if (metric_ == METRIC_IP) {
        state->normalized_query.resize(padded_dim_);
        index_detail::normalize_vector(
            rotated_query, state->normalized_query.data(), padded_dim_
        );
        query = state->normalized_query.data();
    }

    // Inner clusters nearest first, by exact distance to their centroids.
    std::vector<float>& inner_distances = state->inner_distances;
    std::vector<uint32_t>& inner_order = state->inner_order;
    inner_distances.resize(num_inner_clusters_);
    inner_order.resize(num_inner_clusters_);
    for (size_t inner = 0; inner < num_inner_clusters_; ++inner) {
        inner_distances[inner] = std::sqrt(euclidean_sqr(
            query, inner_centroids_.data() + (inner * padded_dim_), padded_dim_
        ));
    }
    std::iota(inner_order.begin(), inner_order.end(), 0U);
    std::sort(inner_order.begin(), inner_order.end(), [&](uint32_t a, uint32_t b) {
        return inner_distances[a] < inner_distances[b];
    });

    // Scan the nearest inner_nprobe clusters, then more if they contain fewer than
    // nprobe members. Use the extra bits to refine a member only when its one-bit
    // lower bound is below the current nprobe-th distance.
    state->lut_scratch.resize(padded_dim_ * 4);
    state->lut_u16_scratch.resize(padded_dim_ * 4);
    SplitBatchQuery<float>& query_wrapper = state->query_wrapper;
    query_wrapper.reset(
        query,
        padded_dim_,
        kIrqExBits,
        state->lut_scratch.data(),
        state->lut_u16_scratch.data(),
        METRIC_L2,
        /*use_hacc=*/true
    );
    NearestClusters& nearest = state->nearest;
    nearest.reset(nprobe);
    const ex_ipfunc ip_func = select_excode_ipfunc(kIrqExBits);
    const size_t batch_bytes = BatchDataMap<float>::data_bytes(padded_dim_);
    const size_t record_bytes = ExDataMap<float>::data_bytes(padded_dim_, kIrqExBits);
    size_t members_scanned = 0;
    for (size_t rank = 0; rank < num_inner_clusters_; ++rank) {
        if (rank >= inner_nprobe && members_scanned >= nprobe) {
            break;
        }
        const uint32_t inner = inner_order[rank];
        const auto size = static_cast<size_t>(inner_sizes_[inner]);
        if (size == 0) {
            continue;
        }
        members_scanned += size;
        query_wrapper.set_g_add(inner_distances[inner]);
        const char* batch = batch_data_.data() + batch_offsets_[inner];
        const char* records = ex_data_.data() + ex_offsets_[inner];
        const PID* ids = members_.data() + member_offsets_[inner];
        for (size_t first = 0; first < size; first += fastscan::kBatchSize) {
            const size_t count = std::min(fastscan::kBatchSize, size - first);
            split_batch_estdist(
                batch,
                query_wrapper,
                padded_dim_,
                state->estimated_distances.data(),
                state->lower_bounds.data(),
                state->ip_x0_qr.data(),
                /*use_hacc=*/true
            );
            float dist_k = nearest.top_distance();
            for (size_t lane = 0; lane < count; ++lane) {
                if (state->lower_bounds[lane] < dist_k) {
                    const float distance = split_distance_boosting(
                        records + (lane * record_bytes),
                        ip_func,
                        query_wrapper,
                        padded_dim_,
                        kIrqExBits,
                        state->ip_x0_qr[lane]
                    );
                    nearest.insert(ids[first + lane], distance);
                    dist_k = nearest.top_distance();
                }
            }
            batch += batch_bytes;
            records += count * record_bytes;
        }
    }

    // The heap holds estimated squared distances; probes carry their square roots.
    const std::vector<Probe>& found = nearest.sort();
    if (found.size() < nprobe) {
        throw std::runtime_error(
            "IVF-SSD IRQ routing found " + std::to_string(found.size()) + " of " +
            std::to_string(nprobe) + " requested clusters"
        );
    }
    probes.resize(nprobe);
    for (size_t i = 0; i < nprobe; ++i) {
        probes[i] = Probe(found[i].id, std::sqrt(std::max(0.0F, found[i].distance)));
    }
}

void IrqRouter::assign(
    const float* rotated_points, size_t num_points, size_t num_threads, PID* cluster_ids
) const {
    // A route of one probe over every inner cluster, one scratch per worker.
    const size_t num_workers = std::min(resolve_num_threads(num_threads), num_points);
    std::vector<std::unique_ptr<RoutingScratch>> scratches(num_workers);
    std::vector<std::vector<Probe>> probes(num_workers);
    for (auto& scratch : scratches) {
        scratch = make_scratch();
    }
    index_detail::parallel_for(0, num_points, num_threads, [&](size_t row, size_t worker) {
        route(
            rotated_points + (row * padded_dim_),
            1,
            num_inner_clusters_,
            *scratches[worker],
            probes[worker]
        );
        cluster_ids[row] = probes[worker][0].id;
    });
}

uint64_t IrqRouter::memory_bytes() const {
    const uint64_t offset_count = inner_sizes_.size() + batch_offsets_.size() +
                                  ex_offsets_.size() + member_offsets_.size();
    return (inner_centroids_.size() * sizeof(float)) + (offset_count * sizeof(uint64_t)) +
           (members_.size() * sizeof(PID)) + batch_data_.size() + ex_data_.size();
}

std::vector<format2::SectionWrite> IrqRouter::sections() const {
    const uint64_t sizes_bytes = 8 + (uint64_t{8} * num_inner_clusters_);
    const uint64_t routing_bytes = (inner_centroids_.size() * sizeof(float)) +
                                   (members_.size() * sizeof(PID)) + batch_data_.size() +
                                   ex_data_.size();
    return {
        {kIrqSizesSection,
         format2::kSectionRequired | format2::kSectionChecksummed,
         sizes_bytes,
         [this](format2::SectionSink& sink) {
             std::array<uint8_t, 8> word{};
             format2::put_u32(word.data(), static_cast<uint32_t>(kIrqExBits));
             format2::put_u32(word.data() + 4, 0);
             sink.write(word.data(), word.size());
             for (const uint64_t size : inner_sizes_) {
                 format2::put_u64(word.data(), size);
                 sink.write(word.data(), word.size());
             }
         }},
        {kIrqRoutingSection,
         format2::kSectionRequired,
         routing_bytes,
         [this](format2::SectionSink& sink) {
             sink.write(inner_centroids_.data(), inner_centroids_.size() * sizeof(float));
             sink.write(members_.data(), members_.size() * sizeof(PID));
             sink.write(batch_data_.data(), batch_data_.size());
             sink.write(ex_data_.data(), ex_data_.size());
         }},
    };
}

}  // namespace rabitqlib::ivf_ssd::detail
