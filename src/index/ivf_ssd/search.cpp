#include "search.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "../common/parallel_for.hpp"
#include "aio.hpp"
#include "codec.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "routing.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
using Clock = std::chrono::steady_clock;

double microseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

constexpr uint32_t kNoSlot = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kNoProbe = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kNoRequest = std::numeric_limits<uint32_t>::max();
constexpr uint64_t kNoPage = std::numeric_limits<uint64_t>::max();

// Keep each candidate with its read unit until reranking.
template <class IdT>
struct Candidate {
    IdT id;
    uint16_t in_page_idx;  // record within the read unit
    float lower_bound;
    float ip_x0_qr;
};

// One slot follows a read unit from the scan through reranking.
struct PageSlot {
    float lower_bound = 0;          // least lower bound of its candidates
    uint32_t probe = kNoProbe;      // the probe that scanned it
    uint64_t page = kNoPage;        // first data page of the unit
    uint32_t request = kNoRequest;  // request slot of its read
    uint16_t num_candidates = 0;
};

enum class SlotState : uint8_t { Free, Reserved, Pending, InFlight };

// Scan position in one probed cluster.
struct ClusterScan {
    const char* block = nullptr;  // next FastScan block
    uint64_t num_points = 0;
    uint64_t num_blocks = 0;
    uint64_t page = 0;  // first page of the current read unit
    size_t in_page_idx = 0;
    size_t remaining_in_page = 0;
    uint64_t last_page = kNoPage;  // read unit of the open page slot
    uint32_t page_slot = kNoSlot;
};
}  // namespace

QuerySettings resolve_query_settings(
    const IvfSsdSearchOptions& options, size_t k, size_t num_queries, size_t num_clusters
) {
    QuerySettings settings;
    settings.k = k;
    settings.nprobe = std::min(
        options.nprobe.value_or(std::max<size_t>(1, (num_clusters + 8) / 16)), num_clusters
    );
    settings.inner_nprobe = options.inner_nprobe.value_or((settings.nprobe + 1) / 2);
    settings.queue_depth = options.queue_depth;
    settings.drain_alpha = options.drain_alpha;
    settings.high_accuracy = options.high_accuracy;
    settings.num_workers = std::min(resolve_num_threads(options.num_threads), num_queries);
    return settings;
}

template <class IdT>
void ResultBuffer<IdT>::reset(size_t capacity) {
    // One spare entry: an insert into a full buffer moves its last entry there.
    if (distances_.size() <= capacity) {
        ids_.resize(capacity + 1);
        distances_.resize(capacity + 1);
    }
    size_ = 0;
    capacity_ = capacity;
}

template <class IdT>
void ResultBuffer<IdT>::insert(IdT id, float distance) {
    if (distance > top_dist()) {
        return;
    }
    // Insert before equal distances to match buffer::SearchBuffer.
    size_t position = 0;
    size_t length = size_;
    while (length > 1) {
        const size_t half = length >> 1;
        length -= half;
        position += static_cast<size_t>(distances_[position + half - 1] < distance) * half;
    }
    if (position < size_ && distances_[position] < distance) {
        ++position;
    }
    std::copy_backward(
        ids_.begin() + static_cast<std::ptrdiff_t>(position),
        ids_.begin() + static_cast<std::ptrdiff_t>(size_),
        ids_.begin() + static_cast<std::ptrdiff_t>(size_ + 1)
    );
    std::copy_backward(
        distances_.begin() + static_cast<std::ptrdiff_t>(position),
        distances_.begin() + static_cast<std::ptrdiff_t>(size_),
        distances_.begin() + static_cast<std::ptrdiff_t>(size_ + 1)
    );
    ids_[position] = id;
    distances_[position] = distance;
    size_ += static_cast<size_t>(size_ < capacity_);
}

template <class IdT>
float ResultBuffer<IdT>::top_dist() const {
    if (capacity_ == 0) {
        return std::numeric_limits<float>::lowest();
    }
    return is_full() ? distances_[size_ - 1] : std::numeric_limits<float>::max();
}

template class ResultBuffer<uint32_t>;
template class ResultBuffer<uint64_t>;

template <class IdT>
float pruning_threshold(const ResultBuffer<IdT>& results, size_t k, float alpha) {
    if (alpha >= 1.0F || !results.is_full() || results.size() == 0) {
        return results.top_dist();
    }
    // 1-based rank of the alpha quantile, rounded to nearest.
    const long rank =
        std::clamp(std::lround(alpha * static_cast<double>(k)), 1L, static_cast<long>(k));
    return results.distance(std::min(static_cast<size_t>(rank), results.size()) - 1);
}

template float pruning_threshold<uint32_t>(const ResultBuffer<uint32_t>&, size_t, float);
template float pruning_threshold<uint64_t>(const ResultBuffer<uint64_t>&, size_t, float);

void PendingPages::reset() {
    entries_.clear();
    head_ = 0;
}

void PendingPages::insert(uint32_t slot, float lower_bound) {
    compact();
    const auto position = std::lower_bound(
        entries_.begin() + static_cast<std::ptrdiff_t>(head_),
        entries_.end(),
        lower_bound,
        [](const Entry& entry, float value) { return entry.lower_bound < value; }
    );
    entries_.insert(position, Entry{slot, lower_bound});
}

void PendingPages::pop_front() {
    ++head_;
    compact();
}

void PendingPages::prune_above(float threshold, std::vector<uint32_t>& pruned) {
    const auto first = std::upper_bound(
        entries_.begin() + static_cast<std::ptrdiff_t>(head_),
        entries_.end(),
        threshold,
        [](float value, const Entry& entry) { return value < entry.lower_bound; }
    );
    for (auto entry = first; entry != entries_.end(); ++entry) {
        pruned.push_back(entry->slot);
    }
    entries_.erase(first, entries_.end());
    if (head_ == entries_.size()) {
        entries_.clear();
        head_ = 0;
        return;
    }
    compact();
}

void PendingPages::compact() {
    if (head_ >= 256 && head_ * 2 >= entries_.size()) {
        entries_.erase(
            entries_.begin(), entries_.begin() + static_cast<std::ptrdiff_t>(head_)
        );
        head_ = 0;
    }
}

// A worker reuses its buffers and I/O context across queries on the same index.
// Page slots and candidate storage only grow.
class SearchWorker {
   public:
    SearchWorker(const StoredIndex& index, size_t queue_depth);

    // False after a query on this worker failed.
    [[nodiscard]] bool has_context() const { return context_.is_open(); }

    template <class IdT>
    void search_one(
        const StoredIndex& index,
        const QuerySettings& settings,
        const float* query,
        Id* ids,
        float* distances,
        IvfSsdSearchStats* stats
    );

   private:
    // Match the ID width of the stored index.
    template <class IdT>
    struct IdState {
        std::vector<Candidate<IdT>> candidates;  // records_per_read_ per page slot
        ResultBuffer<IdT> results;
    };

    template <class IdT>
    IdState<IdT>& id_state() {
        if constexpr (std::is_same_v<IdT, uint32_t>) {
            return narrow_;
        } else {
            return wide_;
        }
    }

    template <class IdT>
    void run_query(
        const StoredIndex& index,
        const QuerySettings& settings,
        const float* query,
        Id* ids,
        float* distances,
        IvfSsdSearchStats* stats
    );
    template <class IdT>
    void reset_queue();
    template <class IdT>
    void grow_page_slots(size_t target);
    template <class IdT>
    uint32_t acquire_page_slot();
    void release_page_slot(uint32_t slot);
    template <class IdT>
    void scan_batch(
        ClusterScan& scan,
        uint32_t probe,
        uint64_t block,
        float threshold,
        const IdT* cluster_ids
    );
    void finish_cluster(const ClusterScan& scan);
    void enqueue_page(uint32_t slot);
    void prune_pending_above(float threshold);
    void submit_reads(
        size_t budget, float threshold, const DirectFile* file, IvfSsdSearchStats& stats
    );
    template <class IdT>
    void harvest_reads(IvfSsdSearchStats& stats);
    template <class IdT>
    void rerank_page(uint32_t slot, IvfSsdSearchStats& stats);
    void release_read(uint32_t slot);
    [[nodiscard]] bool reads_done() const {
        return pending_.empty() && context_.in_flight() == 0;
    }
    [[nodiscard]] char* read_buffer(uint32_t request) {
        return read_buffers_.data() + (static_cast<size_t>(request) * read_bytes_);
    }

    size_t records_per_read_;
    size_t pages_per_read_;
    size_t read_bytes_;
    size_t record_bytes_;
    size_t batch_bytes_;
    bool raw_;

    FloatStorage rotated_query_;
    RawQuery raw_query_;
    PrefixQuery prefix_query_;
    std::unique_ptr<RoutingScratch> routing_scratch_;
    std::vector<Probe> probes_;
    std::vector<ProbeTerms> terms_;  // per probe
    std::array<float, fastscan::kBatchSize> estimated_distances_{};
    std::array<float, fastscan::kBatchSize> lower_bounds_{};
    std::array<float, fastscan::kBatchSize> ip_x0_qr_{};

    // kMaxReadsInFlight read buffers of read_bytes_ each, one per request slot.
    std::vector<char, memory::DefaultInitAlignedAllocator<char, kPageBytes, true>>
        read_buffers_;
    // Declare context_ after read_buffers_ so its destructor waits for outstanding
    // reads before the buffers are freed.
    AioContext context_;
    std::array<ReadRequest, kMaxReadsInFlight> staged_{};      // reads of one submit
    std::array<uint32_t, kMaxReadsInFlight> request_owner_{};  // page slot per request
    std::vector<uint32_t> free_requests_;
    std::array<uint32_t, kMaxReadsInFlight> completed_requests_{};

    std::vector<PageSlot> page_slots_;
    std::vector<SlotState> slot_states_;
    std::vector<uint32_t> free_page_slots_;
    PendingPages pending_;
    std::vector<uint32_t> pruned_;

    IdState<uint32_t> narrow_;
    IdState<uint64_t> wide_;
};

SearchWorker::SearchWorker(const StoredIndex& index, size_t queue_depth)
    : records_per_read_(index.layout->records_per_read)
    , pages_per_read_(index.layout->pages_per_read)
    , read_bytes_(index.layout->read_bytes)
    , record_bytes_(index.layout->record_bytes)
    , batch_bytes_(index.layout->batch_bytes)
    , raw_(index.layout->raw())
    , rotated_query_(index.layout->padded_dim)
    , routing_scratch_(index.router->make_scratch())
    , read_buffers_(kMaxReadsInFlight * read_bytes_) {
    // Candidates record their place in a read unit in 16 bits.
    assert(records_per_read_ <= std::numeric_limits<uint16_t>::max());
    free_requests_.reserve(kMaxReadsInFlight);
    if (index.ids->bits() == 32) {
        grow_page_slots<uint32_t>(kInitialPageSlots);
    } else {
        grow_page_slots<uint64_t>(kInitialPageSlots);
    }
    context_.open(queue_depth);
}

template <class IdT>
void SearchWorker::search_one(
    const StoredIndex& index,
    const QuerySettings& settings,
    const float* query,
    Id* ids,
    float* distances,
    IvfSsdSearchStats* stats
) {
    try {
        run_query<IdT>(index, settings, query, ids, distances, stats);
    } catch (...) {
        // Wait for the reads still in flight. The pool drops a worker without a context.
        context_.reset();
        throw;
    }
}

template <class IdT>
void SearchWorker::run_query(
    const StoredIndex& index,
    const QuerySettings& settings,
    const float* query,
    Id* ids,
    float* distances,
    IvfSsdSearchStats* stats
) {
    const bool timed = stats != nullptr;
    const Clock::time_point start = timed ? Clock::now() : Clock::time_point();
    const Layout& layout = *index.layout;
    const ClusterTable& clusters = *index.clusters;
    assert(
        layout.records_per_read == records_per_read_ && layout.read_bytes == read_bytes_
    );

    context_.open(settings.queue_depth);
    reset_queue<IdT>();

    index.rotator->rotate(query, rotated_query_.data());
    if (raw_) {
        raw_query_.reset(query, layout, index.metric);
    }

    const Clock::time_point routing_start = timed ? Clock::now() : Clock::time_point();
    index.router->route(
        rotated_query_.data(),
        settings.nprobe,
        settings.inner_nprobe,
        *routing_scratch_,
        probes_
    );
    const double routing_us = timed ? microseconds_since(routing_start) : 0.0;
    assert(probes_.size() == settings.nprobe);

    const Routing routing = index.router->routing();
    const bool inner_product = index.metric == METRIC_IP;
    assert(
        !inner_product ||
        (index.center_norms != nullptr && index.center_sqr_norms != nullptr)
    );
    const float norm =
        inner_product ? query_norm(rotated_query_.data(), layout.padded_dim) : 0.0F;
    terms_.resize(settings.nprobe);
    for (size_t probe = 0; probe < settings.nprobe; ++probe) {
        const PID cluster = probes_[probe].id;
        assert(cluster < clusters.num_clusters());
        terms_[probe] = probe_terms(
            index.metric,
            routing,
            probes_[probe].distance,
            norm,
            inner_product ? index.center_norms[cluster] : 0.0F,
            inner_product ? index.center_sqr_norms[cluster] : 0.0F
        );
    }

    ResultBuffer<IdT>& results = id_state<IdT>().results;
    results.reset(static_cast<size_t>(std::min<uint64_t>(settings.k, clusters.num_points)));
    prefix_query_.reset(
        rotated_query_.data(), layout, index.metric, settings.high_accuracy
    );

    const size_t k = settings.k;
    const size_t queue_depth = settings.queue_depth;
    const IdT* all_ids = index.ids->data<IdT>();
    IvfSsdSearchStats query_stats;
    for (size_t probe = 0; probe < settings.nprobe; ++probe) {
        const PID cluster = probes_[probe].id;
        ClusterScan scan;
        scan.block = index.codes + clusters.code_offsets[cluster];
        scan.num_points = clusters.sizes[cluster];
        scan.num_blocks = num_blocks(scan.num_points);
        scan.page = clusters.first_pages[cluster];
        scan.remaining_in_page = records_per_read_;
        query_stats.points_scanned += scan.num_points;
        prefix_query_.set_probe(terms_[probe]);
        const IdT* cluster_ids = all_ids + clusters.id_offsets[cluster];

        // Completed reads tighten the pruning threshold for subsequent blocks.
        for (uint64_t block = 0; block < scan.num_blocks; ++block) {
            scan_batch<IdT>(
                scan, static_cast<uint32_t>(probe), block, results.top_dist(), cluster_ids
            );
            harvest_reads<IdT>(query_stats);
            submit_reads(
                queue_depth - context_.in_flight(),
                results.top_dist(),
                index.file,
                query_stats
            );
        }
        finish_cluster(scan);
    }

    // Apply drain_alpha only to pending reads after the final scan.
    const Clock::time_point drain_start = timed ? Clock::now() : Clock::time_point();
    while (!reads_done()) {
        harvest_reads<IdT>(query_stats);
        submit_reads(
            queue_depth - context_.in_flight(),
            pruning_threshold(results, k, settings.drain_alpha),
            index.file,
            query_stats
        );
    }
    const double drain_us = timed ? microseconds_since(drain_start) : 0.0;

    const size_t found = results.size();
    for (size_t i = 0; i < k; ++i) {
        const bool filled = i < found;
        ids[i] = filled ? static_cast<Id>(results.id(i)) : kNoId;
        if (distances != nullptr) {
            distances[i] =
                filled ? results.distance(i) : std::numeric_limits<float>::infinity();
        }
    }

    if (stats != nullptr) {
        query_stats.total_us = microseconds_since(start);
        query_stats.routing_us = routing_us;
        query_stats.drain_us = drain_us;
        *stats = query_stats;
    }
}

template <class IdT>
void SearchWorker::reset_queue() {
    const size_t num_slots = page_slots_.size();
    // A failed allocation while growing can leave these shorter than page_slots_.
    slot_states_.resize(num_slots);
    std::vector<Candidate<IdT>>& candidates = id_state<IdT>().candidates;
    if (candidates.size() < num_slots * records_per_read_) {
        candidates.resize(num_slots * records_per_read_);
    }
    free_page_slots_.clear();
    free_page_slots_.reserve(num_slots);
    for (size_t slot = num_slots; slot > 0; --slot) {
        page_slots_[slot - 1] = PageSlot{};
        free_page_slots_.push_back(static_cast<uint32_t>(slot - 1));
    }
    std::fill(slot_states_.begin(), slot_states_.end(), SlotState::Free);

    free_requests_.clear();
    for (size_t request = kMaxReadsInFlight; request > 0; --request) {
        request_owner_[request - 1] = kNoSlot;
        free_requests_.push_back(static_cast<uint32_t>(request - 1));
    }
    pending_.reset();
}

template <class IdT>
void SearchWorker::grow_page_slots(size_t target) {
    const size_t old_size = page_slots_.size();
    page_slots_.resize(target);
    slot_states_.resize(target, SlotState::Free);
    id_state<IdT>().candidates.resize(target * records_per_read_);
    free_page_slots_.reserve(target);
    for (size_t slot = target; slot > old_size; --slot) {
        free_page_slots_.push_back(static_cast<uint32_t>(slot - 1));
    }
}

template <class IdT>
uint32_t SearchWorker::acquire_page_slot() {
    if (free_page_slots_.empty()) {
        const size_t old_size = page_slots_.size();
        grow_page_slots<IdT>(old_size + std::max(old_size, kInitialPageSlots));
    }
    const uint32_t slot = free_page_slots_.back();
    free_page_slots_.pop_back();
    page_slots_[slot] = PageSlot{};
    slot_states_[slot] = SlotState::Reserved;
    return slot;
}

void SearchWorker::release_page_slot(uint32_t slot) {
    page_slots_[slot] = PageSlot{};
    slot_states_[slot] = SlotState::Free;
    free_page_slots_.push_back(slot);
}

template <class IdT>
void SearchWorker::scan_batch(
    ClusterScan& scan,
    uint32_t probe,
    uint64_t block,
    float threshold,
    const IdT* cluster_ids
) {
    const uint64_t first_point = block * fastscan::kBatchSize;
    const auto batch_size = static_cast<size_t>(
        std::min<uint64_t>(fastscan::kBatchSize, scan.num_points - first_point)
    );
    prefix_query_.estimate(
        scan.block, estimated_distances_.data(), lower_bounds_.data(), ip_x0_qr_.data()
    );
    std::vector<Candidate<IdT>>& candidates = id_state<IdT>().candidates;
    for (size_t lane = 0; lane < batch_size; ++lane) {
        const uint64_t point = first_point + lane;
        // The read unit advances with every point, pruned or not.
        if (scan.remaining_in_page == 0) {
            scan.page += pages_per_read_;
            scan.remaining_in_page = records_per_read_;
            scan.in_page_idx = 0;
        }
        const uint64_t page = scan.page;
        const size_t in_page_idx = scan.in_page_idx;
        --scan.remaining_in_page;
        ++scan.in_page_idx;

        const float lower_bound = lower_bounds_[lane];
        if (lower_bound > threshold) {
            continue;
        }
        if (point + fastscan::kBatchSize < scan.num_points) {
            memory::prefetch_l2(cluster_ids + point + fastscan::kBatchSize);
        }
        const IdT id = cluster_ids[point];
        if (page != scan.last_page) {
            if (scan.last_page != kNoPage) {
                enqueue_page(scan.page_slot);
            }
            scan.last_page = page;
            scan.page_slot = acquire_page_slot<IdT>();
            PageSlot& opened = page_slots_[scan.page_slot];
            opened.probe = probe;
            opened.page = page;
            opened.num_candidates = 0;
            opened.lower_bound = lower_bound;
        }
        PageSlot& slot = page_slots_[scan.page_slot];
        Candidate<IdT>& candidate = candidates
            [(static_cast<size_t>(scan.page_slot) * records_per_read_) +
             slot.num_candidates++];
        candidate.id = id;
        candidate.in_page_idx = static_cast<uint16_t>(in_page_idx);
        candidate.lower_bound = lower_bound;
        candidate.ip_x0_qr = ip_x0_qr_[lane];
        slot.lower_bound = std::min(slot.lower_bound, lower_bound);
    }
    if (block + 1 < scan.num_blocks) {
        memory::prefetch_l2(scan.block + batch_bytes_);
    }
    scan.block += batch_bytes_;
}

void SearchWorker::finish_cluster(const ClusterScan& scan) {
    if (scan.last_page != kNoPage) {
        enqueue_page(scan.page_slot);
    }
}

void SearchWorker::enqueue_page(uint32_t slot) {
    assert(slot_states_[slot] == SlotState::Reserved);
    slot_states_[slot] = SlotState::Pending;
    pending_.insert(slot, page_slots_[slot].lower_bound);
}

void SearchWorker::prune_pending_above(float threshold) {
    pruned_.clear();
    pruned_.reserve(pending_.size());
    pending_.prune_above(threshold, pruned_);
    for (const uint32_t slot : pruned_) {
        assert(slot_states_[slot] == SlotState::Pending);
        release_page_slot(slot);
    }
}

void SearchWorker::submit_reads(
    size_t budget, float threshold, const DirectFile* file, IvfSsdSearchStats& stats
) {
    if (budget == 0 || pending_.empty()) {
        return;
    }
    prune_pending_above(threshold);

    size_t count = 0;
    while (count < budget && !pending_.empty()) {
        const uint32_t slot = pending_.front();
        pending_.pop_front();
        const uint32_t request = free_requests_.back();
        free_requests_.pop_back();

        PageSlot& page = page_slots_[slot];
        const uint64_t offset = page_offset(page.page);
        assert(offset <= file->size() && read_bytes_ <= file->size() - offset);
        ReadRequest& read = staged_[count];
        read.buffer = read_buffer(request);
        read.size = read_bytes_;
        read.offset = offset;
        read.tag = request;
        request_owner_[request] = slot;
        page.request = request;
        slot_states_[slot] = SlotState::InFlight;
        ++count;
        ++stats.read_requests;
        stats.read_pages += pages_per_read_;
    }
    context_.submit(file->fd(), staged_.data(), count);
}

template <class IdT>
void SearchWorker::harvest_reads(IvfSsdSearchStats& stats) {
    if (context_.in_flight() == 0) {
        return;
    }
    const size_t count =
        context_.poll(completed_requests_.data(), completed_requests_.size());
    for (size_t i = 0; i < count; ++i) {
        const uint32_t slot = request_owner_[completed_requests_[i]];
        assert(slot != kNoSlot && slot_states_[slot] == SlotState::InFlight);
        rerank_page<IdT>(slot, stats);
    }
}

template <class IdT>
void SearchWorker::rerank_page(uint32_t slot, IvfSsdSearchStats& stats) {
    const PageSlot& page = page_slots_[slot];
    IdState<IdT>& state = id_state<IdT>();
    const Candidate<IdT>* candidates =
        state.candidates.data() + (static_cast<size_t>(slot) * records_per_read_);
    ResultBuffer<IdT>& results = state.results;
    const ProbeTerms& terms = terms_[page.probe];
    const char* data = read_buffer(page.request);
    // drain_alpha only prunes pending reads. For pages already in memory,
    // rerank candidates against the current k-th distance.
    for (size_t i = 0; i < page.num_candidates; ++i) {
        const Candidate<IdT>& candidate = candidates[i];
        if (candidate.lower_bound > results.top_dist()) {
            continue;
        }
        const char* record = data + (candidate.in_page_idx * record_bytes_);
        const float distance =
            raw_ ? raw_query_.distance(record)
                 : prefix_query_.refine(record, terms, candidate.ip_x0_qr);
        ++stats.points_reranked;
        results.insert(candidate.id, distance);
    }
    release_read(slot);
}

void SearchWorker::release_read(uint32_t slot) {
    const uint32_t request = page_slots_[slot].request;
    request_owner_[request] = kNoSlot;
    free_requests_.push_back(request);
    release_page_slot(slot);
}

WorkerPool::WorkerPool() = default;

WorkerPool::~WorkerPool() = default;

WorkerPool::Lease::Lease(
    WorkerPool& pool, std::vector<std::unique_ptr<SearchWorker>> workers
)
    : pool_(&pool), workers_(std::move(workers)) {}

WorkerPool::Lease::Lease(Lease&& other) noexcept
    : pool_(other.pool_), workers_(std::move(other.workers_)) {
    other.pool_ = nullptr;
}

WorkerPool::Lease::~Lease() {
    if (pool_ != nullptr) {
        pool_->give_back(workers_);
    }
}

WorkerPool::Lease WorkerPool::acquire(
    size_t count, const StoredIndex& index, size_t queue_depth
) {
    std::vector<std::unique_ptr<SearchWorker>> taken;
    taken.reserve(count);
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        while (taken.size() < count && !idle_.empty()) {
            taken.push_back(std::move(idle_.back()));
            idle_.pop_back();
        }
    }
    // Return acquired workers even if creating another one fails.
    Lease lease(*this, std::move(taken));
    while (lease.workers_.size() < count) {
        auto worker = std::make_unique<SearchWorker>(index, queue_depth);
        const std::lock_guard<std::mutex> lock(mutex_);
        idle_.reserve(num_workers_ + 1);
        ++num_workers_;
        lease.workers_.push_back(std::move(worker));
    }
    return lease;
}

size_t WorkerPool::idle_workers() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return idle_.size();
}

void WorkerPool::give_back(std::vector<std::unique_ptr<SearchWorker>>& workers) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (std::unique_ptr<SearchWorker>& worker : workers) {
        // A worker without a context would fail again while idle workers hold every
        // context the system allows.
        if (worker->has_context()) {
            idle_.push_back(std::move(worker));
        } else {
            --num_workers_;
        }
    }
    workers.clear();
}

namespace {
template <class IdT>
void search_queries(
    const StoredIndex& index,
    WorkerPool::Lease& lease,
    const QuerySettings& settings,
    const float* queries,
    size_t num_queries,
    Id* ids,
    float* distances,
    IvfSsdSearchStats* stats
) {
    const size_t dim = index.layout->dim;
    const size_t k = settings.k;
    const auto search_query = [&](size_t i, size_t worker) {
        lease[worker].search_one<IdT>(
            index,
            settings,
            queries + (i * dim),
            ids + (i * k),
            distances == nullptr ? nullptr : distances + (i * k),
            stats == nullptr ? nullptr : stats + i
        );
    };
    if (settings.num_workers == 1) {
        for (size_t i = 0; i < num_queries; ++i) {
            search_query(i, 0);
        }
        return;
    }
    index_detail::omp_for_dynamic(num_queries, settings.num_workers, search_query);
}
}  // namespace

void search(
    const StoredIndex& index,
    WorkerPool& workers,
    const float* queries,
    size_t num_queries,
    size_t k,
    Id* ids,
    float* distances,
    const IvfSsdSearchOptions& options,
    IvfSsdSearchStats* stats
) {
    const QuerySettings settings =
        resolve_query_settings(options, k, num_queries, index.clusters->num_clusters());
    WorkerPool::Lease lease =
        workers.acquire(settings.num_workers, index, settings.queue_depth);
    if (index.ids->bits() == 32) {
        search_queries<uint32_t>(
            index, lease, settings, queries, num_queries, ids, distances, stats
        );
    } else {
        search_queries<uint64_t>(
            index, lease, settings, queries, num_queries, ids, distances, stats
        );
    }
}

}  // namespace rabitqlib::ivf_ssd::detail
