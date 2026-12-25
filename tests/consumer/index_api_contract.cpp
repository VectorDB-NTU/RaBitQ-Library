#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "rabitqlib/clustering/parameters.hpp"
#include "rabitqlib/index/hnsw_index.hpp"
#include "rabitqlib/index/ivf_index.hpp"
#include "rabitqlib/index/symqg_index.hpp"
// Installed only with the optional ivf_ssd component; the checks below need no library.
#if __has_include("rabitqlib/index/ivf_ssd_index.hpp")
#include "rabitqlib/index/ivf_ssd_index.hpp"
#define RABITQ_TEST_IVF_SSD
#endif

// The contract that the supported index classes share (docs/docs/index/usage.md, "Shared
// index class contract"), checked at compile time against the installed headers.
namespace {

using rabitqlib::AddOptions;
using rabitqlib::GraphSearchOptions;
using rabitqlib::HnswIndex;
using rabitqlib::Id;
using rabitqlib::IvfIndex;
using rabitqlib::IvfSearchOptions;
using rabitqlib::MetricType;
using rabitqlib::SymqgIndex;
using rabitqlib::rabitqkmeans::RaBitQKMeansParameters;

using ThreadCount = std::optional<size_t>;

// SavedIndex is how save takes the index: IvfSsdIndex::save changes it.
template <typename Index, typename SearchOptions, typename SavedIndex = const Index&>
constexpr bool has_shared_members() {
    static_assert(!std::is_copy_constructible_v<Index>);
    static_assert(!std::is_copy_assignable_v<Index>);
    static_assert(std::is_nothrow_move_constructible_v<Index>);
    static_assert(std::is_nothrow_move_assignable_v<Index>);

    static_assert(
        std::is_same_v<decltype(Index::load(std::declval<const char*>())), Index>
    );
    static_assert(std::is_same_v<
                  decltype(std::declval<SavedIndex>().save(std::declval<const char*>())),
                  void>);
    static_assert(std::is_same_v<
                  decltype(std::declval<const Index&>().search(
                      std::declval<const float*>(),
                      size_t{},
                      size_t{},
                      std::declval<Id*>(),
                      std::declval<float*>(),
                      std::declval<const SearchOptions&>()
                  )),
                  void>);
    static_assert(std::is_same_v<
                  decltype(std::declval<const Index&>().search(
                      std::declval<const float*>(),
                      size_t{},
                      size_t{},
                      std::declval<Id*>(),
                      std::declval<float*>()
                  )),
                  void>);

    static_assert(std::is_same_v<decltype(std::declval<const Index&>().dim()), size_t>);
    static_assert(std::is_same_v<decltype(std::declval<const Index&>().nbits()), size_t>);
    static_assert(
        std::is_same_v<decltype(std::declval<const Index&>().num_points()), size_t>
    );
    static_assert(
        std::is_same_v<decltype(std::declval<const Index&>().num_stored_points()), size_t>
    );
    static_assert(
        std::is_same_v<decltype(std::declval<const Index&>().metric()), MetricType>
    );
    static_assert(
        std::is_same_v<decltype(std::declval<const Index&>().is_trained()), bool>
    );
    static_assert(std::is_same_v<
                  decltype(std::declval<const Index&>().seed()),
                  std::optional<uint64_t>>);

    // Search runs on one thread unless told otherwise.
    static_assert(std::is_same_v<decltype(SearchOptions::num_threads), size_t>);
    static_assert(SearchOptions{}.num_threads == 1);
    return true;
}

static_assert(has_shared_members<IvfIndex, IvfSearchOptions>());
static_assert(has_shared_members<HnswIndex, GraphSearchOptions>());
static_assert(has_shared_members<SymqgIndex, GraphSearchOptions>());

// Every thread count of a building operation is optional; no value is the default.
static_assert(std::is_same_v<decltype(AddOptions::num_threads), ThreadCount>);
static_assert(std::is_same_v<
              decltype(&IvfIndex::add),
              Id (IvfIndex::*)(const float*, size_t, const AddOptions&)>);
static_assert(std::is_same_v<
              decltype(&HnswIndex::add),
              Id (HnswIndex::*)(const float*, size_t, const AddOptions&)>);
static_assert(std::is_same_v<
              decltype(&SymqgIndex::add),
              Id (SymqgIndex::*)(const float*, size_t, ThreadCount)>);
static_assert(std::is_same_v<
              decltype(&IvfIndex::train),
              void (IvfIndex::*)(const float*, size_t, ThreadCount)>);
static_assert(std::is_same_v<
              decltype(&HnswIndex::train),
              void (HnswIndex::*)(const float*, size_t, ThreadCount)>);
static_assert(std::is_same_v<
              decltype(&IvfIndex::set_centroids),
              void (IvfIndex::*)(const float*, ThreadCount)>);
// HNSW's centroid routing is built serially, so its set_centroids takes no count.
static_assert(
    std::is_same_v<decltype(&HnswIndex::set_centroids), void (HnswIndex::*)(const float*)>
);

// The thread counts may be left out.
static_assert(
    std::is_same_v<
        decltype(std::declval<SymqgIndex&>().add(std::declval<const float*>(), size_t{})),
        Id>
);
static_assert(
    std::is_same_v<
        decltype(std::declval<IvfIndex&>().set_centroids(std::declval<const float*>())),
        void>
);
static_assert(
    std::is_same_v<
        decltype(std::declval<IvfIndex&>().train(std::declval<const float*>(), size_t{})),
        void>
);

// cp() returns the k-means parameters from rabitqlib/clustering/parameters.hpp.
static_assert(
    std::is_same_v<decltype(std::declval<IvfIndex&>().cp()), RaBitQKMeansParameters&>
);
static_assert(std::is_same_v<
              decltype(std::declval<const IvfIndex&>().cp()),
              const RaBitQKMeansParameters&>);
static_assert(
    std::is_same_v<decltype(std::declval<HnswIndex&>().cp()), RaBitQKMeansParameters&>
);
static_assert(std::is_same_v<
              decltype(std::declval<const HnswIndex&>().cp()),
              const RaBitQKMeansParameters&>);

#if defined(RABITQ_TEST_IVF_SSD)
using rabitqlib::IvfSsdIndex;
using rabitqlib::IvfSsdLoadOptions;
using rabitqlib::IvfSsdSearchOptions;

static_assert(has_shared_members<IvfSsdIndex, IvfSsdSearchOptions, IvfSsdIndex&>());
static_assert(std::is_same_v<decltype(IvfSsdLoadOptions::num_threads), ThreadCount>);
static_assert(std::is_same_v<
              decltype(&IvfSsdIndex::train),
              void (IvfSsdIndex::*)(const float*, size_t, ThreadCount)>);
static_assert(std::is_same_v<
              decltype(&IvfSsdIndex::save),
              void (IvfSsdIndex::*)(const char*, ThreadCount)>);
// set_centroids is overloaded; the cast selects the overload with this signature.
using SetCentroids = void (IvfSsdIndex::*)(const float*, ThreadCount);
static_assert(std::is_same_v<
              decltype(static_cast<SetCentroids>(&IvfSsdIndex::set_centroids)),
              SetCentroids>);
#endif

}  // namespace

// The training parameters can be read and changed with only the index headers and
// clustering/parameters.hpp; the k-means implementation headers are poisoned. This
// checks that the headers suffice, not what training does with the parameters.
int index_api_parameters_smoke() {
    constexpr size_t kDim = 64;
    constexpr size_t kNumPoints = 40;
    std::mt19937 rng(2);
    std::normal_distribution<float> normal;
    std::vector<float> data(kNumPoints * kDim);
    for (auto& value : data) {
        value = normal(rng);
    }
    rabitqlib::IvfOptions ivf_options;
    ivf_options.seed = 4;
    IvfIndex ivf(kDim, 2, ivf_options);
    ivf.cp().niter = 3;
    ivf.cp().final_assignment = rabitqlib::clustering::FinalAssignmentMode::Exact;
    ivf.add(data.data(), kNumPoints);

    rabitqlib::HnswOptions hnsw_options;
    hnsw_options.num_clusters = 2;
    hnsw_options.seed = 4;
    HnswIndex hnsw(kDim, hnsw_options);
    hnsw.cp().niter = 3;
    hnsw.add(data.data(), kNumPoints);
    return ivf.cp().niter == 3 && ivf.is_trained() && hnsw.cp().niter == 3 &&
                   hnsw.is_trained()
               ? 0
               : 1;
}
