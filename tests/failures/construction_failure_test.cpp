#include <gtest/gtest.h>
#include <gtest/internal/gtest-port.h>
#include <omp.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

#include "hnsw/hnsw.hpp"
#include "ivf/ivf.hpp"
#include "rabitqlib/clustering/qgemeans.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/symqg_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "symqg/symqg.hpp"
#include "symqg/symqg_builder.hpp"

namespace {
std::atomic<bool> fail_parallel{false};
std::atomic<size_t> remaining{0};
std::atomic<bool> fail_constructor{false};
bool tracking = false;
std::array<void*, 4096> live{};
size_t live_count = 0;

bool should_fail() {
    // OpenMP initialization may allocate through this hook. Do not re-enter the
    // runtime unless parallel failure injection is actually enabled.
#if _OPENMP >= 200805
    const bool in_region = fail_parallel && omp_get_level() > 0;
#else
    const bool in_region = fail_parallel && omp_in_parallel() != 0;
#endif
    if (fail_constructor || (fail_parallel && in_region)) {
        if (remaining.fetch_sub(1) == 0) {
            fail_constructor = false;
            fail_parallel = false;
            return true;
        }
    }
    return false;
}
void record(void* ptr) {
    if (tracking && ptr != nullptr) {
        if (live_count == live.size()) {
            std::abort();
        }
        live[live_count++] = ptr;
    }
}
void forget(void* ptr) {
    if (!tracking) {
        return;
    }
    for (size_t i = 0; i < live_count; ++i) {
        if (live[i] == ptr) {
            live[i] = live[--live_count];
            return;
        }
    }
}
}  // namespace

#if defined(RABITQ_WRAP_CONSTRUCTION_ALLOCATIONS)
extern "C" void* __real_malloc(size_t);
extern "C" void* __real_aligned_alloc(size_t, size_t);
extern "C" void __real_free(void*);
extern "C" void* __wrap_malloc(size_t size) {
    if (fail_constructor && should_fail()) {
        return nullptr;
    }
    void* ptr = __real_malloc(size);
    record(ptr);
    return ptr;
}
extern "C" void* __wrap_aligned_alloc(size_t alignment, size_t size) {
    if (fail_constructor && should_fail()) {
        return nullptr;
    }
    void* ptr = __real_aligned_alloc(alignment, size);
    record(ptr);
    return ptr;
}
extern "C" void __wrap_free(void* ptr) {
    forget(ptr);
    __real_free(ptr);
}
#endif

GTEST_NO_INLINE_ void* operator new(size_t size) {
    if (should_fail()) {
        throw std::bad_alloc();
    }
#if defined(RABITQ_WRAP_CONSTRUCTION_ALLOCATIONS)
    void* ptr = __real_malloc(size == 0 ? 1 : size);
#else
    void* ptr = std::malloc(size == 0 ? 1 : size);
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    record(ptr);
    return ptr;
}
GTEST_NO_INLINE_ void* operator new[](size_t size) { return ::operator new(size); }
GTEST_NO_INLINE_ void* operator new(size_t size, const std::nothrow_t&) noexcept {
    try {
        return ::operator new(size);
    } catch (...) { return nullptr; }
}
GTEST_NO_INLINE_ void* operator new[](size_t size, const std::nothrow_t&) noexcept {
    try {
        return ::operator new[](size);
    } catch (...) { return nullptr; }
}
GTEST_NO_INLINE_ void operator delete(void* ptr) noexcept {
#if !defined(RABITQ_WRAP_CONSTRUCTION_ALLOCATIONS)
    forget(ptr);
#endif
    std::free(ptr);  // NOLINT(clang-analyzer-cplusplus.NewDelete)
}
GTEST_NO_INLINE_ void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
GTEST_NO_INLINE_ void operator delete(void* ptr, size_t) noexcept {
    ::operator delete(ptr);
}
GTEST_NO_INLINE_ void operator delete[](void* ptr, size_t) noexcept {
    ::operator delete(ptr);
}

namespace {
template <typename Function>
void expect_parallel_failure(Function fn, size_t skip = 0) {
    remaining = skip;
    fail_parallel = true;
    bool caught = false;
    try {
        fn();
    } catch (const std::bad_alloc&) { caught = true; }
    fail_parallel = false;
    EXPECT_TRUE(caught);
}

std::vector<float> vectors() {
    std::vector<float> data(64 * 64);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(i % 37) / 37.0F;
    }
    return data;
}

// A failed copy assignment leaves the rotator as it was: dimensions, saved state and
// rotation.
template <typename Rotator>
void expect_failed_assignment_keeps_rotator(Rotator& target, const Rotator& source) {
    const size_t dim = target.dim();
    const size_t padded_dim = target.padded_dim();
    std::vector<char> before(target.dump_bytes());
    target.save(before.data());
    std::vector<float> input(dim, 0.5F), expected(padded_dim), actual(padded_dim);
    target.rotate(input.data(), expected.data());

    remaining = 0;
    fail_constructor = true;
    EXPECT_THROW(target = source, std::bad_alloc);
    fail_constructor = false;

    EXPECT_EQ(target.dim(), dim);
    EXPECT_EQ(target.padded_dim(), padded_dim);
    ASSERT_EQ(target.dump_bytes(), before.size());
    std::vector<char> after(target.dump_bytes());
    target.save(after.data());
    EXPECT_EQ(after, before);
    target.rotate(input.data(), actual.data());
    EXPECT_EQ(actual, expected);
}

TEST(ConstructionFailure, FailedRotatorAssignmentKeepsTheRotator) {
    using namespace rabitqlib::rotator_impl;
    FhtKacRotator kac(64, 64, 1);
    expect_failed_assignment_keeps_rotator(kac, FhtKacRotator(128, 128, 2));
    FhtBlockRotator block(64, 64, 1);
    expect_failed_assignment_keeps_rotator(block, FhtBlockRotator(128, 128, 2));
#if defined(RABITQ_WRAP_CONSTRUCTION_ALLOCATIONS)
    // The matrix storage comes from aligned_alloc, wrapped only on Linux.
    MatrixRotator<float> matrix(8, 32, 1);
    expect_failed_assignment_keeps_rotator(matrix, MatrixRotator<float>(16, 64, 2));
#endif
}

// A failed copy assignment leaves the k-means model as it was: results and the model
// state assign() uses. The source is larger in every vector, so a member-wise copy
// would allocate, and could fail, after replacing earlier members.
template <typename Model, typename Parameters>
void expect_failed_assignment_keeps_kmeans(
    size_t d, size_t k, size_t other_d, size_t other_k
) {
    const auto train = [](size_t dim, size_t clusters, size_t niter, uint32_t seed) {
        // Distinct points: before #293, duplicate centroids made the QG builder divide by
        // zero.
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        std::vector<float> data(30 * clusters * dim);
        for (float& value : data) {
            value = normal(rng);
        }
        Parameters parameters;
        parameters.niter = niter;
        parameters.seed = seed;
        parameters.num_threads = 1;
        Model model(dim, clusters, parameters);
        model.train(data.size() / dim, data.data());
        return model;
    };
    Model target = train(d, k, 1, 1);
    const Model source = train(other_d, other_k, 3, 2);
    std::vector<float> queries(8 * d, 0.25F);
    std::vector<rabitqlib::PID> ids(8), expected_ids(8);
    std::vector<float> distances(8), expected_distances(8);
    target.assign(8, queries.data(), expected_ids.data(), expected_distances.data());
    const auto centroids = target.centroids;
    const auto assignments = target.assignments;
    const auto point_distances = target.distances;
    const size_t iterations = target.iteration_stats.size();
    const double final_obj = target.final_obj;

    size_t failures = 0;
    for (size_t skip = 0;; ++skip) {
        SCOPED_TRACE(skip);
        remaining = skip;
        fail_constructor = true;
        bool failed = false;
        try {
            target = source;
        } catch (const std::bad_alloc&) { failed = true; }
        fail_constructor = false;
        if (!failed) {
            break;
        }
        ++failures;
        EXPECT_EQ(target.d, d);
        EXPECT_EQ(target.k, k);
        EXPECT_EQ(target.centroids, centroids);
        EXPECT_EQ(target.assignments, assignments);
        EXPECT_EQ(target.distances, point_distances);
        EXPECT_EQ(target.iteration_stats.size(), iterations);
        EXPECT_EQ(target.final_obj, final_obj);
        target.assign(8, queries.data(), ids.data(), distances.data());
        EXPECT_EQ(ids, expected_ids);
        EXPECT_EQ(distances, expected_distances);
    }
    // Each of centroids, assignments, distances and iteration_stats needs a new
    // allocation, and so does RaBitQKMeans' encoding center.
    EXPECT_GE(failures, 4U);
    EXPECT_EQ(target.centroids, source.centroids);
    EXPECT_EQ(target.assignments, source.assignments);
}

TEST(ConstructionFailure, FailedKMeansAssignmentKeepsTheModel) {
    using namespace rabitqlib;
    expect_failed_assignment_keeps_kmeans<
        rabitqkmeans::RaBitQKMeans,
        rabitqkmeans::RaBitQKMeansParameters>(64, 4, 128, 8);
    expect_failed_assignment_keeps_kmeans<qgkmeans::QGKMeans, qgkmeans::QGKMeansParameters>(
        64, 40, 128, 48
    );
    expect_failed_assignment_keeps_kmeans<qgemeans::QGEMeans, qgemeans::QGEMeansParameters>(
        64, 40, 128, 48
    );
}

TEST(ConstructionFailure, HnswConstructorReleasesEveryAllocation) {
#if !defined(RABITQ_WRAP_CONSTRUCTION_ALLOCATIONS)
    GTEST_SKIP() << "C allocation ownership tracking requires linker wrapping";
#else
    remaining = std::numeric_limits<size_t>::max();
    fail_constructor = true;
    { rabitqlib::hnsw::HierarchicalNSW index(32, 64, 4, 4, 16, 100); }
    fail_constructor = false;
    const size_t allocation_count = std::numeric_limits<size_t>::max() - remaining;
    RecordProperty("constructor_allocations", static_cast<int>(allocation_count));
    size_t failures = 0;
    bool completed = false;
    for (size_t allocation = 0; allocation <= allocation_count; ++allocation) {
        SCOPED_TRACE(allocation);
        remaining = allocation;
        tracking = true;
        fail_constructor = true;
        bool caught = false;
        try {
            rabitqlib::hnsw::HierarchicalNSW index(32, 64, 4, 4, 16, 100);
        } catch (const std::bad_alloc&) {
            caught = true;
        } catch (const std::runtime_error&) { caught = true; }
        fail_constructor = false;
        tracking = false;
        ASSERT_EQ(live_count, 0U);
        if (!caught) {
            completed = true;
            break;
        }
        ++failures;
    }
    EXPECT_TRUE(completed);
    EXPECT_GT(failures, 5U);
#endif
}

class ConstructionWorkerFailure : public ::testing::TestWithParam<size_t> {
    void SetUp() override {
#if _OPENMP < 200805
        if (GetParam() == 1) {
            bool detectable = false;
#pragma omp parallel num_threads(1)
            { detectable = omp_in_parallel() != 0; }
            if (!detectable) {
                GTEST_SKIP() << "This OpenMP runtime cannot identify one-thread regions";
            }
        }
#endif
        omp_set_dynamic(0);
    }
};

INSTANTIATE_TEST_SUITE_P(Threads, ConstructionWorkerFailure, ::testing::Values(1U, 4U));

TEST_P(ConstructionWorkerFailure, IvfWorkerErrorsReachCallerAndAllowRetry) {
    const auto data = vectors();
    std::vector<float> centers(2 * 64, 0.0F);
    std::vector<rabitqlib::PID> ids(64);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i % 2;
    }
    const size_t threads = GetParam();
    {
        for (const size_t bits : {1U, 4U, 32U}) {
            rabitqlib::ivf::IVF index(64, 2, bits, rabitqlib::METRIC_L2, 42);
            index.set_centroids(centers.data(), threads);
            expect_parallel_failure([&] {
                index.add(data.data(), 64, ids.data(), false, threads);
            });
            EXPECT_EQ(index.max_elements(), 0U);
            EXPECT_EQ(index.num_stored_points(), 0U);
            EXPECT_EQ(index.num_points(), 0U);
            ASSERT_NO_THROW(index.add(data.data(), 64, ids.data(), false, threads));
            EXPECT_EQ(index.num_stored_points(), 64U);
            EXPECT_EQ(index.num_points(), 64U);
            rabitqlib::PID id = 0;
            float distance = 0;
            ASSERT_NO_THROW(index.search(data.data(), 1, 1, &id, &distance));
        }
    }
}

TEST_P(ConstructionWorkerFailure, QgInitializationWorkerErrorsReachCaller) {
    using namespace rabitqlib;
    const auto data = vectors();
    const size_t threads = GetParam();
    {
        for (const auto init :
             {symqg::QGInitialization::Random, symqg::QGInitialization::PiPNN}) {
            for (const size_t bits : {0U, 4U, 8U}) {
                symqg::QuantizedGraph<float> graph(
                    64, 64, 32, METRIC_L2, RotatorType::FhtKacRotator, bits, 42
                );
                expect_parallel_failure([&] {
                    symqg::QGBuilder builder(
                        graph, 32, data.data(), threads, init, 42, true
                    );
                });
                EXPECT_EQ(graph.max_elements(), 64U);
                EXPECT_EQ(graph.num_stored_points(), 0U);
                EXPECT_EQ(graph.num_points(), 0U);
                ASSERT_NO_THROW(
                    (symqg::QGBuilder(graph, 32, data.data(), threads, init, 42, true))
                );
            }
        }
    }
}

TEST_P(ConstructionWorkerFailure, QgRefinementWorkerErrorsReachCaller) {
    using namespace rabitqlib;
    const auto data = vectors();
    const size_t threads = GetParam();
    {
        for (const size_t skip : {0U, 4U, 64U}) {
            symqg::QuantizedGraph<float> graph(
                64, 64, 32, METRIC_L2, RotatorType::FhtKacRotator, 4, 42
            );
            symqg::QGBuilder builder(
                graph, 32, data.data(), threads, symqg::QGInitialization::Random, 42
            );
            expect_parallel_failure([&] { builder.build(); }, skip);
            EXPECT_EQ(graph.num_stored_points(), 0U);
            EXPECT_EQ(graph.num_points(), 0U);
            ASSERT_NO_THROW(builder.reset(data.data()));
            ASSERT_NO_THROW(builder.build());
            EXPECT_EQ(graph.num_stored_points(), 64U);
            EXPECT_EQ(graph.num_points(), 64U);
        }
    }
}

// Fail the first, a middle and the last worker allocation of SymqgIndex::add; the last
// is in refinement, after the builder is constructed. The index keeps no graph, so a later
// add builds one.
TEST_P(ConstructionWorkerFailure, FailedSymqgIndexAddKeepsNoGraph) {
    using namespace rabitqlib;
    const auto data = vectors();
    const size_t threads = GetParam();
    for (const auto init :
         {symqg::QGInitialization::Random, symqg::QGInitialization::PiPNN}) {
        SymqgOptions options;
        options.nbits = 4;
        options.ef_construction = 32;
        options.init = init;
        options.seed = 42;
        // The first add of a process also allocates one-time runtime state, so count
        // the second.
        constexpr size_t kNever = std::numeric_limits<size_t>::max() / 2;
        size_t allocations = 0;
        for (int run = 0; run < 2; ++run) {
            SymqgIndex counted(64, options);
            remaining = kNever;
            fail_parallel = true;
            counted.add(data.data(), 64, threads);
            fail_parallel = false;
            allocations = kNever - remaining;
        }
        ASSERT_GT(allocations, 2U);
        size_t failures = 0;
        for (const size_t skip : {size_t{0}, allocations / 2, allocations - 1}) {
            SCOPED_TRACE(skip);
            SymqgIndex index(64, options);
            remaining = skip;
            fail_parallel = true;
            bool failed = false;
            try {
                index.add(data.data(), 64, threads);
            } catch (const std::bad_alloc&) { failed = true; }
            fail_parallel = false;
            if (!failed) {
                // Concurrent workers may allocate a little less than the counted add.
                EXPECT_GT(threads, 1U);
                continue;
            }
            ++failures;
            ASSERT_EQ(index.num_points(), 0U);
            ASSERT_NO_THROW(index.add(data.data(), 64, threads));
            ASSERT_EQ(index.num_points(), 64U);
        }
        EXPECT_GE(failures, 2U);
    }
}

// Fail each worker allocation of a QGEMeans refit in turn. Every failure must reach the
// caller, not terminate inside an OpenMP region, and keep the previous model; a later
// refit then succeeds.
TEST_P(ConstructionWorkerFailure, FailedQGEMeansWorkerAllocationKeepsTheModel) {
    using namespace rabitqlib;
    constexpr size_t kDim = 67;
    constexpr size_t kClusters = 33;
    constexpr size_t kCount = 33;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 113) % 257) / 257.0F;
    }
    qgemeans::QGEMeansParameters parameters;
    parameters.niter = 1;
    parameters.batch_size = kCount;
    parameters.ef_construction = 40;
    parameters.num_threads = static_cast<uint32_t>(GetParam());
    qgemeans::QGEMeans model(kDim, kClusters, parameters);
    // The first fit of a process also allocates one-time runtime state, so count the
    // worker allocations of the second. Every refit with the same seed gives this model.
    model.train(kCount, data.data());
    constexpr size_t kNever = std::numeric_limits<size_t>::max() / 2;
    remaining = kNever;
    fail_parallel = true;
    model.train(kCount, data.data());
    fail_parallel = false;
    const size_t allocations = kNever - remaining;
    ASSERT_GT(allocations, 0U);
    ASSERT_LT(allocations, 1000U);
    const auto centroids = model.centroids;
    const auto assignments = model.assignments;
    const auto distances = model.distances;
    const size_t iterations = model.iteration_stats.size();
    const double final_obj = model.final_obj;

    size_t failures = 0;
    for (size_t skip = 0; skip < allocations; ++skip) {
        SCOPED_TRACE(skip);
        remaining = skip;
        fail_parallel = true;
        bool failed = false;
        try {
            model.train(kCount, data.data());
        } catch (const std::bad_alloc&) { failed = true; }
        fail_parallel = false;
        if (!failed) {
            // Concurrent workers may allocate a little less than the counted fit.
            EXPECT_GT(GetParam(), 1U);
            continue;
        }
        ++failures;
        EXPECT_EQ(model.centroids, centroids);
        EXPECT_EQ(model.assignments, assignments);
        EXPECT_EQ(model.distances, distances);
        EXPECT_EQ(model.iteration_stats.size(), iterations);
        EXPECT_EQ(model.final_obj, final_obj);
    }
    if (GetParam() == 1) {
        EXPECT_EQ(failures, allocations);
    } else {
        EXPECT_GE(failures, allocations / 2);
    }
    ASSERT_NO_THROW(model.train(kCount, data.data()));
    EXPECT_EQ(model.centroids, centroids);
}
}  // namespace
