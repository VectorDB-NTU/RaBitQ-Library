// Build, load and search IvfIndex, HnswIndex and SymqgIndex through their public classes
// only, so one source builds against every release that has them (0.9 and later).
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common.hpp"
#include "rabitqlib/index/hnsw_index.hpp"
#include "rabitqlib/index/ivf_index.hpp"
#include "rabitqlib/index/symqg_index.hpp"

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {
using rabitqlib::Id;
using rabitqlib::PID;

constexpr size_t kTopK = 10;
constexpr size_t kWarmupQueries = 20;

struct Matrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<float> values;
    [[nodiscard]] const float* row(size_t index) const {
        return values.data() + index * cols;
    }
};

// .fvecs and .ivecs share one layout: each row is an int32 width followed by 4-byte values.
template <typename T>
std::vector<T> read_vecs(const std::string& path, size_t& rows, size_t& cols) {
    static_assert(sizeof(T) == 4);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("Cannot open " + path);
    }
    const auto bytes = static_cast<size_t>(input.tellg());
    input.seekg(0);
    int32_t width = 0;
    if (bytes < sizeof(width) ||
        !input.read(reinterpret_cast<char*>(&width), sizeof(width)) || width <= 0) {
        throw std::runtime_error(path + " has no valid first row");
    }
    cols = static_cast<size_t>(width);
    const size_t row_bytes = sizeof(int32_t) + cols * sizeof(T);
    if (bytes % row_bytes != 0) {
        throw std::runtime_error(path + " is not a whole number of rows");
    }
    rows = bytes / row_bytes;
    std::vector<T> values(bench::product(rows, cols));
    input.seekg(0);
    for (size_t row = 0; row < rows; ++row) {
        if (!input.read(reinterpret_cast<char*>(&width), sizeof(width)) ||
            static_cast<size_t>(width) != cols ||
            !input.read(
                reinterpret_cast<char*>(values.data() + row * cols),
                static_cast<std::streamsize>(cols * sizeof(T))
            )) {
            throw std::runtime_error(path + " has rows of different widths");
        }
    }
    return values;
}

Matrix read_fvecs(const std::string& path) {
    Matrix matrix;
    matrix.values = read_vecs<float>(path, matrix.rows, matrix.cols);
    return matrix;
}

// Random access to single rows of a large .fvecs file, for exact distances after timing.
class FvecsRows {
   public:
    explicit FvecsRows(const std::string& path)
        : input_(path, std::ios::binary | std::ios::ate), path_(path) {
        if (!input_) {
            throw std::runtime_error("Cannot open " + path);
        }
        const auto bytes = static_cast<size_t>(input_.tellg());
        int32_t width = 0;
        input_.seekg(0);
        if (!input_.read(reinterpret_cast<char*>(&width), sizeof(width)) || width <= 0) {
            throw std::runtime_error(path + " has no valid first row");
        }
        cols_ = static_cast<size_t>(width);
        row_bytes_ = sizeof(int32_t) + cols_ * sizeof(float);
        if (bytes % row_bytes_ != 0) {
            throw std::runtime_error(path + " is not a whole number of rows");
        }
        rows_ = bytes / row_bytes_;
    }

    [[nodiscard]] size_t rows() const { return rows_; }
    [[nodiscard]] size_t cols() const { return cols_; }

    const std::vector<float>& row(size_t index) {
        if (index >= rows_) {
            throw std::runtime_error(
                "Row " + std::to_string(index) + " is outside " + path_
            );
        }
        buffer_.resize(cols_);
        int32_t width = 0;
        input_.seekg(static_cast<std::streamoff>(index * row_bytes_));
        if (!input_.read(reinterpret_cast<char*>(&width), sizeof(width)) ||
            static_cast<size_t>(width) != cols_ ||
            !input_.read(
                reinterpret_cast<char*>(buffer_.data()),
                static_cast<std::streamsize>(cols_ * sizeof(float))
            )) {
            throw std::runtime_error(path_ + " has rows of different widths");
        }
        return buffer_;
    }

   private:
    std::ifstream input_;
    std::string path_;
    size_t rows_ = 0;
    size_t cols_ = 0;
    size_t row_bytes_ = 0;
    std::vector<float> buffer_;
};

// --name value pairs after the two positional words.
class Arguments {
   public:
    Arguments(int argc, char** argv, int first) {
        for (int i = first; i < argc; i += 2) {
            const std::string key = argv[i];
            if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
                throw std::invalid_argument("Expected --name value pairs, got " + key);
            }
            if (!values_.emplace(key.substr(2), argv[i + 1]).second) {
                throw std::invalid_argument("Repeated argument " + key);
            }
        }
    }

    std::string text(const std::string& key) {
        const auto found = values_.find(key);
        if (found == values_.end()) {
            throw std::invalid_argument("Missing --" + key);
        }
        used_.push_back(key);
        return found->second;
    }

    std::optional<std::string> optional_text(const std::string& key) {
        if (values_.count(key) == 0) {
            return std::nullopt;
        }
        return text(key);
    }

    size_t number(const std::string& key, std::optional<size_t> fallback = std::nullopt) {
        const auto value = optional_text(key);
        if (!value) {
            if (!fallback) {
                throw std::invalid_argument("Missing --" + key);
            }
            return *fallback;
        }
        return bench::number(value->c_str());
    }

    // "none" leaves the seed unset, so the library draws one.
    std::optional<uint32_t> seed() {
        const std::string value = optional_text("seed").value_or("42");
        if (value == "none") {
            return std::nullopt;
        }
        const size_t parsed = value == "0" ? 0 : bench::number(value.c_str());
        if (parsed > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("--seed must fit in 32 bits");
        }
        return static_cast<uint32_t>(parsed);
    }

    void finish() const {
        for (const auto& entry : values_) {
            if (std::find(used_.begin(), used_.end(), entry.first) == used_.end()) {
                throw std::invalid_argument("Unknown argument --" + entry.first);
            }
        }
    }

   private:
    std::map<std::string, std::string> values_;
    std::vector<std::string> used_;
};

rabitqlib::MetricType parse_metric(const std::string& name) {
    if (name == "l2") {
        return rabitqlib::METRIC_L2;
    }
    if (name == "ip") {
        return rabitqlib::METRIC_IP;
    }
    if (name == "cosine") {
        return rabitqlib::METRIC_COSINE;
    }
    throw std::invalid_argument("--metric must be l2, ip or cosine");
}

const char* metric_name(rabitqlib::MetricType metric) {
    switch (metric) {
        case rabitqlib::METRIC_L2:
            return "l2";
        case rabitqlib::METRIC_IP:
            return "ip";
        case rabitqlib::METRIC_COSINE:
            return "cosine";
    }
    return "unknown";
}

rabitqlib::ivf::Routing parse_routing(const std::string& name) {
    if (name == "auto") {
        return rabitqlib::ivf::Routing::Auto;
    }
    if (name == "flat") {
        return rabitqlib::ivf::Routing::Flat;
    }
    if (name == "flatrabitq") {
        return rabitqlib::ivf::Routing::FlatRaBitQ;
    }
    if (name == "hnsw") {
        return rabitqlib::ivf::Routing::HNSW;
    }
    throw std::invalid_argument("--routing must be auto, flat, flatrabitq or hnsw");
}

const char* routing_name(rabitqlib::ivf::Routing routing) {
    switch (routing) {
        case rabitqlib::ivf::Routing::Auto:
            return "auto";
        case rabitqlib::ivf::Routing::Flat:
            return "flat";
        case rabitqlib::ivf::Routing::FlatRaBitQ:
            return "flatrabitq";
        case rabitqlib::ivf::Routing::HNSW:
            return "hnsw";
    }
    return "unknown";
}

// 0.9 and 0.10 return seeds of different widths.
template <typename Seed>
std::string seed_text(const std::optional<Seed>& seed) {
    return seed ? std::to_string(*seed) : "unknown";
}

// User-mode cycles of this process and the threads it creates, counted only while enabled.
class UserCycles {
   public:
    UserCycles() {
#if defined(__linux__)
        perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = PERF_TYPE_HARDWARE;
        attr.config = PERF_COUNT_HW_CPU_CYCLES;
        attr.disabled = 1;
        attr.inherit = 1;  // OpenMP workers are created after this counter
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        fd_ = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
        if (fd_ < 0) {
            status_ = std::string("unavailable (") + std::strerror(errno) + ")";
        } else {
            status_ = "user-mode cycles of the timed region";
        }
#else
        status_ = "unavailable (not Linux)";
#endif
    }
    UserCycles(const UserCycles&) = delete;
    UserCycles& operator=(const UserCycles&) = delete;
    ~UserCycles() {
#if defined(__linux__)
        if (fd_ >= 0) {
            close(fd_);
        }
#endif
    }

    [[nodiscard]] const std::string& status() const { return status_; }

    // The kernel's reset leaves the counts of exited threads and the enabled/running
    // times, so each region is the difference of reads taken around it.
    void start() {
#if defined(__linux__)
        started_ =
            fd_ >= 0 && read_counter(start_) && ioctl(fd_, PERF_EVENT_IOC_ENABLE, 0) == 0;
#endif
    }

    // -1 when unavailable or when the counter was multiplexed off part of the region.
    [[nodiscard]] int64_t stop() {
#if defined(__linux__)
        if (started_) {
            ioctl(fd_, PERF_EVENT_IOC_DISABLE, 0);
            started_ = false;
            uint64_t end[3] = {};
            if (read_counter(end) && end[1] - start_[1] == end[2] - start_[2]) {
                return static_cast<int64_t>(end[0] - start_[0]);
            }
        }
#endif
        return -1;
    }

   private:
#if defined(__linux__)
    // Count, time enabled and time running, summed over inherited threads.
    bool read_counter(uint64_t (&values)[3]) const {
        return read(fd_, values, sizeof(values)) == static_cast<ssize_t>(sizeof(values));
    }

    uint64_t start_[3] = {};
    bool started_ = false;
#endif
    int fd_ = -1;
    std::string status_;
};

double exact_distance(
    const float* query, const std::vector<float>& point, rabitqlib::MetricType metric
) {
    double l2 = 0.0;
    double dot = 0.0;
    double query_norm = 0.0;
    double point_norm = 0.0;
    for (size_t i = 0; i < point.size(); ++i) {
        const double q = query[i];
        const double p = point[i];
        l2 += (q - p) * (q - p);
        dot += q * p;
        query_norm += q * q;
        point_norm += p * p;
    }
    switch (metric) {
        case rabitqlib::METRIC_L2:
            return l2;
        case rabitqlib::METRIC_IP:
            return -dot;
        case rabitqlib::METRIC_COSINE:
            return query_norm > 0.0 && point_norm > 0.0
                       ? -dot / std::sqrt(query_norm * point_norm)
                       : 0.0;
    }
    return l2;
}

struct Recall {
    double standard = 0.0;
    std::optional<double> tie_aware;
};

// Recall@10 by set intersection with the first ten valid ground-truth IDs. With base
// vectors, also tie-aware recall: a returned point within (1 + 1e-6) of the tenth true
// distance counts.
Recall recall(
    const Matrix& queries,
    size_t rows,
    const std::vector<int32_t>& truth,
    size_t truth_cols,
    const std::vector<Id>& ids,
    rabitqlib::MetricType metric,
    const std::optional<std::string>& base_path
) {
    std::optional<FvecsRows> base;
    if (base_path) {
        base.emplace(*base_path);
        if (base->cols() != queries.cols) {
            throw std::invalid_argument("Base and query dimensions differ");
        }
    }
    double standard = 0.0;
    double tie_aware = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        const int32_t* expected = truth.data() + row * truth_cols;
        const Id* found = ids.data() + row * kTopK;
        size_t hits = 0;
        size_t valid = 0;
        std::optional<int32_t> last_valid;
        for (size_t i = 0; i < kTopK; ++i) {
            if (expected[i] >= 0) {
                ++valid;
                last_valid = expected[i];
                hits += std::find(found, found + kTopK, static_cast<Id>(expected[i])) !=
                        found + kTopK;
            }
        }
        if (valid == 0) {
            throw std::invalid_argument(
                "Recall requires a valid ground-truth ID for every query"
            );
        }
        standard += static_cast<double>(hits) / static_cast<double>(valid);
        if (base) {
            const double bound =
                exact_distance(queries.row(row), base->row(*last_valid), metric);
            const double threshold = bound + 1e-6 * std::abs(bound);
            size_t close = 0;
            for (size_t i = 0; i < kTopK; ++i) {
                if (found[i] >= 0) {
                    close += exact_distance(
                                 queries.row(row),
                                 base->row(static_cast<size_t>(found[i])),
                                 metric
                             ) <= threshold;
                }
            }
            tie_aware +=
                static_cast<double>(std::min(close, valid)) / static_cast<double>(valid);
        }
    }
    Recall result;
    result.standard = standard / static_cast<double>(rows);
    if (base) {
        result.tie_aware = tie_aware / static_cast<double>(rows);
    }
    return result;
}

#if defined(__VERSION__)
constexpr const char* kCompiler = __VERSION__;
#else
constexpr const char* kCompiler = "unknown";
#endif

// Search and load pass the counter; builds do not count cycles.
void print_metadata(const std::vector<std::string>& lines, const UserCycles* cycles) {
    std::cout << "# driver=facade compiler=" << kCompiler << " openmp=" << RABITQ_USE_OPENMP
              << " avx2=" << rabitqlib::cpu::has_avx2()
              << " avx512=" << rabitqlib::cpu::has_avx512_core()
              << " avx512_popcnt=" << rabitqlib::cpu::has_avx512_popcnt()
              << " neon=" << rabitqlib::cpu::has_neon() << '\n';
    if (cycles != nullptr) {
        std::cout << "# cycles=" << cycles->status() << '\n';
    }
    for (const auto& line : lines) {
        std::cout << "# " << line << '\n';
    }
}

uint64_t file_hash(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    std::vector<char> buffer(1 << 20);
    uint64_t hash = bench::hash(nullptr, 0);
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        hash = bench::hash(buffer.data(), static_cast<size_t>(input.gcount()), hash);
    }
    return hash;
}

void print_build_row(const char* operation, size_t points, double seconds, uint64_t hash) {
    std::cout << std::setprecision(12)
              << "operation,repetition,operations,seconds,ns_per_operation,hash\n";
    bench::row(operation, 0, points, seconds, hash);
}

std::vector<PID> read_cluster_ids(const std::string& path, size_t expected_rows) {
    size_t rows = 0;
    size_t cols = 0;
    auto values = read_vecs<int32_t>(path, rows, cols);
    if (rows != expected_rows || cols != 1) {
        throw std::invalid_argument(
            "Cluster IDs must be one column with one row per point"
        );
    }
    std::vector<PID> ids(rows);
    for (size_t i = 0; i < rows; ++i) {
        if (values[i] < 0) {
            throw std::invalid_argument("Cluster IDs must be non-negative");
        }
        ids[i] = static_cast<PID>(values[i]);
    }
    return ids;
}

void build(const std::string& kind, Arguments& args) {
    const Matrix base = read_fvecs(args.text("base"));
    const std::string output = args.text("output");
    const auto metric = parse_metric(args.optional_text("metric").value_or("l2"));
    const size_t threads = args.number("threads", 1);
    const auto seed = args.seed();
    std::vector<std::string> metadata{
        "kind=" + kind + " points=" + std::to_string(base.rows) +
        " dim=" + std::to_string(base.cols) + " metric=" + metric_name(metric) +
        " threads=" + std::to_string(threads) + " seed=" + seed_text(seed)};
    double seconds = 0.0;
    if (kind == "ivf") {
        rabitqlib::IvfOptions options;
        options.metric = metric;
        options.nbits = args.number("nbits", 5);
        options.routing = parse_routing(args.optional_text("routing").value_or("flat"));
        options.seed = seed;
        const auto centroid_path = args.optional_text("centroids");
        const auto cluster_path = args.optional_text("cluster-ids");
        if (centroid_path.has_value() != cluster_path.has_value()) {
            throw std::invalid_argument("--centroids and --cluster-ids go together");
        }
        std::optional<Matrix> centroids;
        std::vector<PID> cluster_ids;
        if (centroid_path) {
            centroids = read_fvecs(*centroid_path);
            if (centroids->cols != base.cols) {
                throw std::invalid_argument("Centroid and base dimensions differ");
            }
            cluster_ids = read_cluster_ids(*cluster_path, base.rows);
        }
        const size_t clusters = centroids ? centroids->rows : args.number("clusters");
        args.finish();
        rabitqlib::IvfIndex index(base.cols, clusters, options);
        const auto start = bench::Clock::now();
        rabitqlib::AddOptions add;
        add.num_threads = threads;
        if (centroids) {
            index.set_centroids(centroids->values.data(), threads);
            add.cluster_ids = cluster_ids.data();
        }
        index.add(base.values.data(), base.rows, add);
        seconds = std::chrono::duration<double>(bench::Clock::now() - start).count();
        index.save(output.c_str());
        metadata.push_back(
            "clusters=" + std::to_string(index.num_clusters()) + " nbits=" +
            std::to_string(index.nbits()) + " routing=" + routing_name(index.routing()) +
            " centroids=" + (centroid_path ? *centroid_path : std::string("trained"))
        );
    } else if (kind == "hnsw") {
        rabitqlib::HnswOptions options;
        options.metric = metric;
        options.nbits = args.number("nbits", 5);
        options.num_clusters = args.number("clusters", 16);
        options.M = args.number("M", 16);
        options.ef_construction = args.number("ef-construction", 200);
        options.seed = seed;
        args.finish();
        rabitqlib::HnswIndex index(base.cols, options);
        const auto start = bench::Clock::now();
        rabitqlib::AddOptions add;
        add.num_threads = threads;
        index.add(base.values.data(), base.rows, add);
        seconds = std::chrono::duration<double>(bench::Clock::now() - start).count();
        index.save(output.c_str());
        metadata.push_back(
            "clusters=" + std::to_string(index.num_clusters()) +
            " nbits=" + std::to_string(index.nbits()) + " M=" + std::to_string(index.M()) +
            " ef_construction=" + std::to_string(index.ef_construction())
        );
    } else if (kind == "symqg") {
        rabitqlib::SymqgOptions options;
        options.metric = metric;
        options.nbits = args.number("nbits", 32);
        options.max_degree = args.number("degree", 32);
        options.ef_construction = args.number("ef-construction", 200);
        options.seed = seed;
        args.finish();
        rabitqlib::SymqgIndex index(base.cols, options);
        const auto start = bench::Clock::now();
        index.add(base.values.data(), base.rows, threads);
        seconds = std::chrono::duration<double>(bench::Clock::now() - start).count();
        index.save(output.c_str());
        metadata.push_back(
            "nbits=" + std::to_string(index.nbits()) +
            " degree=" + std::to_string(index.max_degree())
        );
    } else {
        throw std::invalid_argument("Index kind must be ivf, hnsw or symqg");
    }
    metadata.push_back("output=" + output + " timed=add (and set_centroids), not save");
    print_metadata(metadata, nullptr);
    print_build_row((kind + "_build").c_str(), base.rows, seconds, file_hash(output));
}

std::vector<std::string> index_metadata(const rabitqlib::IvfIndex& index) {
    return {
        "kind=ivf dim=" + std::to_string(index.dim()) +
        " points=" + std::to_string(index.num_points()) + " clusters=" +
        std::to_string(index.num_clusters()) + " nbits=" + std::to_string(index.nbits()) +
        " metric=" + metric_name(index.metric()) +
        " routing=" + routing_name(index.routing()) + " seed=" + seed_text(index.seed())};
}

std::vector<std::string> index_metadata(const rabitqlib::HnswIndex& index) {
    return {
        "kind=hnsw dim=" + std::to_string(index.dim()) +
        " points=" + std::to_string(index.num_points()) + " clusters=" +
        std::to_string(index.num_clusters()) + " nbits=" + std::to_string(index.nbits()) +
        " metric=" + metric_name(index.metric()) + " M=" + std::to_string(index.M()) +
        " ef_construction=" + std::to_string(index.ef_construction()) +
        " seed=" + seed_text(index.seed())};
}

std::vector<std::string> index_metadata(const rabitqlib::SymqgIndex& index) {
    return {
        "kind=symqg dim=" + std::to_string(index.dim()) + " points=" +
        std::to_string(index.num_points()) + " nbits=" + std::to_string(index.nbits()) +
        " metric=" + metric_name(index.metric()) + " degree=" +
        std::to_string(index.max_degree()) + " seed=" + seed_text(index.seed())};
}

struct SearchSettings {
    std::string index_path;
    Matrix queries;
    std::vector<int32_t> truth;
    size_t truth_cols = 0;
    size_t rows = 0;
    size_t batch = 0;
    size_t param = 0;
    size_t threads = 0;
    size_t reps = 0;
    std::optional<std::string> base;
    std::optional<std::string> latency;
    std::optional<std::string> results;
};

double percentile(std::vector<int64_t> values, double fraction) {
    std::sort(values.begin(), values.end());
    const auto rank =
        static_cast<size_t>(std::ceil(fraction * static_cast<double>(values.size())));
    return static_cast<double>(values[std::max<size_t>(rank, 1) - 1]);
}

template <typename Index>
void search_index(
    const std::string& kind,
    const Index& index,
    const std::function<void(const float*, size_t, Id*, float*)>& search,
    const SearchSettings& settings,
    UserCycles& cycles
) {
    if (index.dim() != settings.queries.cols) {
        throw std::invalid_argument("Query and index dimensions differ");
    }
    const size_t rows = settings.rows;
    std::vector<Id> ids(bench::product(rows, kTopK));
    std::vector<float> distances(ids.size());
    auto metadata = index_metadata(index);
    metadata.push_back(
        "index=" + settings.index_path + " queries=" + std::to_string(rows) +
        " batch=" + std::to_string(settings.batch) + (kind == "ivf" ? " nprobe=" : " ef=") +
        std::to_string(settings.param) + " threads=" + std::to_string(settings.threads) +
        " k=" + std::to_string(kTopK) + " warmup=" +
        std::to_string(std::min(std::max(kWarmupQueries, settings.batch), rows)) +
        " timed=search calls (rotation, routing, scan)"
    );
    print_metadata(metadata, &cycles);
    const std::string operation = kind + "_search_b" + std::to_string(settings.batch) +
                                  (kind == "ivf" ? "_p" : "_ef") +
                                  std::to_string(settings.param) + "_t" +
                                  std::to_string(settings.threads);
    std::cout << std::setprecision(12)
              << "operation,repetition,operations,seconds,ns_per_operation,hash,calls,"
                 "call_p50_ns,call_p99_ns,call_max_ns,user_cycles\n";

    // At least one full batch, so a blocked batch path is warm before the first repetition.
    const size_t warmup = std::min(std::max(kWarmupQueries, settings.batch), rows);
    for (size_t first = 0; first < warmup; first += settings.batch) {
        const size_t count = std::min(settings.batch, warmup - first);
        search(
            settings.queries.row(first),
            count,
            ids.data() + first * kTopK,
            distances.data() + first * kTopK
        );
    }

    const size_t calls = (rows + settings.batch - 1) / settings.batch;
    std::vector<int64_t> latencies(calls);
    std::ofstream latency_file;
    if (settings.latency) {
        latency_file.open(*settings.latency);
        latency_file << "repetition,call,queries,ns\n";
    }
    std::optional<uint64_t> expected;
    for (size_t rep = 0; rep < settings.reps; ++rep) {
        cycles.start();
        const auto start = bench::Clock::now();
        for (size_t call = 0; call < calls; ++call) {
            const size_t first = call * settings.batch;
            const size_t count = std::min(settings.batch, rows - first);
            const auto call_start = bench::Clock::now();
            search(
                settings.queries.row(first),
                count,
                ids.data() + first * kTopK,
                distances.data() + first * kTopK
            );
            latencies[call] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  bench::Clock::now() - call_start
            )
                                  .count();
        }
        const double seconds =
            std::chrono::duration<double>(bench::Clock::now() - start).count();
        const int64_t user_cycles = cycles.stop();
        const uint64_t hash = bench::hash(
            distances.data(),
            distances.size() * sizeof(float),
            bench::hash(ids.data(), ids.size() * sizeof(Id))
        );
        bench::sink = hash;
        std::cout << operation << ',' << rep << ',' << rows << ',' << seconds << ','
                  << seconds * 1e9 / static_cast<double>(rows) << ',' << hash << ','
                  << calls << ',' << percentile(latencies, 0.50) << ','
                  << percentile(latencies, 0.99) << ','
                  << *std::max_element(latencies.begin(), latencies.end()) << ','
                  << user_cycles << '\n';
        if (latency_file.is_open()) {
            for (size_t call = 0; call < calls; ++call) {
                latency_file << rep << ',' << call << ','
                             << std::min(settings.batch, rows - call * settings.batch)
                             << ',' << latencies[call] << '\n';
            }
        }
        if (expected && *expected != hash) {
            throw std::runtime_error("Search results changed between repetitions");
        }
        expected = hash;
    }
    if (latency_file.is_open() && !latency_file.flush()) {
        throw std::runtime_error("Cannot write " + *settings.latency);
    }

    if (settings.results) {
        // One line per query: IDs, then distances as exact hexadecimal floats.
        std::ofstream output(*settings.results);
        char text[64];
        for (size_t row = 0; row < rows; ++row) {
            output << row;
            for (size_t i = 0; i < kTopK; ++i) {
                output << ',' << ids[row * kTopK + i];
            }
            for (size_t i = 0; i < kTopK; ++i) {
                std::snprintf(text, sizeof(text), ",%a", distances[row * kTopK + i]);
                output << text;
            }
            output << '\n';
        }
        if (!output.flush()) {
            throw std::runtime_error("Cannot write " + *settings.results);
        }
    }
    const Recall measured = recall(
        settings.queries,
        rows,
        settings.truth,
        settings.truth_cols,
        ids,
        index.metric(),
        settings.base
    );
    std::cout << "# recall_at_10=" << measured.standard << '\n';
    if (measured.tie_aware) {
        std::cout << "# tie_aware_recall_at_10=" << *measured.tie_aware << '\n';
    }
}

void search(const std::string& kind, Arguments& args, UserCycles& cycles) {
    SearchSettings settings;
    settings.index_path = args.text("index");
    settings.queries = read_fvecs(args.text("queries"));
    size_t truth_rows = 0;
    settings.truth =
        read_vecs<int32_t>(args.text("truth"), truth_rows, settings.truth_cols);
    if (truth_rows != settings.queries.rows || settings.truth_cols < kTopK) {
        throw std::invalid_argument("Ground truth needs ten columns and one row per query");
    }
    settings.rows =
        std::min(args.number("max-queries", settings.queries.rows), settings.queries.rows);
    settings.batch = args.number("batch");
    settings.param = args.number(kind == "ivf" ? "nprobe" : "ef");
    settings.threads = args.number("threads", 1);
    settings.reps = args.number("reps", 3);
    settings.base = args.optional_text("base");
    settings.latency = args.optional_text("latency");
    settings.results = args.optional_text("results");
    args.finish();
    if (kind == "ivf") {
        const auto index = rabitqlib::IvfIndex::load(settings.index_path.c_str());
        rabitqlib::IvfSearchOptions options;
        options.nprobe = settings.param;
        options.num_threads = settings.threads;
        search_index(
            kind,
            index,
            [&](const float* q, size_t n, Id* ids, float* d) {
                index.search(q, n, kTopK, ids, d, options);
            },
            settings,
            cycles
        );
        return;
    }
    rabitqlib::GraphSearchOptions options;
    options.ef_search = settings.param;
    options.num_threads = settings.threads;
    if (kind == "hnsw") {
        const auto index = rabitqlib::HnswIndex::load(settings.index_path.c_str());
        search_index(
            kind,
            index,
            [&](const float* q, size_t n, Id* ids, float* d) {
                index.search(q, n, kTopK, ids, d, options);
            },
            settings,
            cycles
        );
    } else if (kind == "symqg") {
        const auto index = rabitqlib::SymqgIndex::load(settings.index_path.c_str());
        search_index(
            kind,
            index,
            [&](const float* q, size_t n, Id* ids, float* d) {
                index.search(q, n, kTopK, ids, d, options);
            },
            settings,
            cycles
        );
    } else {
        throw std::invalid_argument("Index kind must be ivf, hnsw or symqg");
    }
}

template <typename Index>
void time_load(
    const std::string& kind, const std::string& path, size_t reps, UserCycles& cycles
) {
    // The first, untimed load warms the file cache.
    std::vector<std::string> metadata = index_metadata(Index::load(path.c_str()));
    metadata.push_back("index=" + path + " timed=load");
    print_metadata(metadata, &cycles);
    std::cout
        << std::setprecision(12)
        << "operation,repetition,operations,seconds,ns_per_operation,hash,user_cycles\n";
    for (size_t rep = 0; rep < reps; ++rep) {
        cycles.start();
        const auto start = bench::Clock::now();
        const auto index = Index::load(path.c_str());
        const double seconds =
            std::chrono::duration<double>(bench::Clock::now() - start).count();
        const int64_t user_cycles = cycles.stop();
        const size_t counts[] = {index.dim(), index.num_points(), index.nbits()};
        const uint64_t hash = bench::hash(counts, sizeof(counts));
        std::cout << kind << "_load," << rep << ",1," << seconds << ',' << seconds * 1e9
                  << ',' << hash << ',' << user_cycles << '\n';
    }
}

void load(const std::string& kind, Arguments& args, UserCycles& cycles) {
    const std::string path = args.text("index");
    const size_t reps = args.number("reps", 3);
    args.finish();
    if (kind == "ivf") {
        time_load<rabitqlib::IvfIndex>(kind, path, reps, cycles);
    } else if (kind == "hnsw") {
        time_load<rabitqlib::HnswIndex>(kind, path, reps, cycles);
    } else if (kind == "symqg") {
        time_load<rabitqlib::SymqgIndex>(kind, path, reps, cycles);
    } else {
        throw std::invalid_argument("Index kind must be ivf, hnsw or symqg");
    }
}

void run(int argc, char** argv) {
    if (argc < 3) {
        throw std::invalid_argument(
            "Usage: rabitq_facade_benchmark build|search|load ivf|hnsw|symqg --name value "
            "..."
        );
    }
    // Open the counter before any OpenMP worker starts, so it inherits to all of them.
    UserCycles cycles;
    const std::string command = argv[1];
    const std::string kind = argv[2];
    Arguments args(argc, argv, 3);
    if (command == "build") {
        build(kind, args);
    } else if (command == "search") {
        search(kind, args, cycles);
    } else if (command == "load") {
        load(kind, args, cycles);
    } else {
        throw std::invalid_argument("Command must be build, search or load");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
