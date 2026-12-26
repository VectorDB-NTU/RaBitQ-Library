#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "querying_example.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/stopw.hpp"
#include "vecs_example.hpp"

using index_type = rabitqlib::IvfSsdIndex;
using data_type = vecs_example::Matrix<float>;
using gt_type = vecs_example::Matrix<uint32_t>;

static std::vector<size_t> get_nprobes(
    const index_type& index,
    const std::vector<size_t>& all_nprobes,
    const data_type& query,
    const gt_type& gt
);
static size_t count_correct(
    const std::vector<rabitqlib::Id>& results, const gt_type& gt, size_t nq
);

static size_t topk = 100;
static size_t test_round = 5;

namespace {

rabitqlib::ivf_ssd::Routing parse_routing(const std::string& name) {
    if (name == "flat") {
        return rabitqlib::ivf_ssd::Routing::Flat;
    }
    if (name == "hnsw") {
        return rabitqlib::ivf_ssd::Routing::HNSW;
    }
    if (name == "irq") {
        return rabitqlib::ivf_ssd::Routing::IRQ;
    }
    throw std::invalid_argument("Routing must be flat, hnsw or irq");
}

// Queries are float32, also for an index of uint8 points: .bvecs files are converted.
data_type load_queries(const char* query_file) {
    if (std::filesystem::path(query_file).extension() != ".bvecs") {
        return vecs_example::read_vecs<float>(query_file);
    }
    const auto bytes = vecs_example::read_vecs<uint8_t>(query_file);
    return {bytes.rows, bytes.cols, {bytes.values.begin(), bytes.values.end()}};
}

}  // namespace

int run(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <arg1> <arg2> <arg3> [arg4]\n"
                  << "arg1: path for index; <arg1>.ssd must be beside it\n"
                  << "arg2: path for query file, format .fvecs or .bvecs\n"
                  << "arg3: path for groundtruth file, format .ivecs\n"
                  << "arg4: centroid routing to search with (\"flat\", \"hnsw\" or "
                     "\"irq\"), built when the index is loaded; the stored routing by "
                     "default\n\n";
        return 1;
    }

    const std::string index_file = vecs_example::index_path(argv[1]);
    char* query_file = argv[2];
    char* gt_file = argv[3];
    rabitqlib::IvfSsdLoadOptions load_options;
    if (argc > 4) {
        load_options.routing = parse_routing(argv[4]);
    }

    const auto query = load_queries(query_file);
    const auto gt = vecs_example::read_vecs<uint32_t>(gt_file);
    size_t nq = query.rows;
    size_t total_count = nq * topk;

    auto index = index_type::load(index_file.c_str(), load_options);

    std::vector<size_t> all_nprobes;
    all_nprobes.push_back(5);
    for (size_t i = 10; i < 200; i += 10) {
        all_nprobes.push_back(i);
    }
    for (size_t i = 200; i < 400; i += 40) {
        all_nprobes.push_back(i);
    }
    for (size_t i = 400; i <= 1500; i += 100) {
        all_nprobes.push_back(i);
    }
    for (size_t i = 2000; i <= 4000; i += 500) {
        all_nprobes.push_back(i);
    }

    rabitqlib::StopW stopw;

    auto nprobes = get_nprobes(index, all_nprobes, query, gt);
    size_t length = nprobes.size();

    std::vector<std::vector<float>> all_qps(test_round, std::vector<float>(length));
    std::vector<std::vector<float>> all_recall(test_round, std::vector<float>(length));
    std::vector<std::vector<float>> all_pages(test_round, std::vector<float>(length));

    for (size_t r = 0; r < test_round; r++) {
        for (size_t l = 0; l < length; ++l) {
            std::vector<rabitqlib::Id> results(nq * topk);
            std::vector<rabitqlib::IvfSsdSearchStats> stats(nq);
            rabitqlib::IvfSsdSearchOptions options;
            options.nprobe = nprobes[l];
            stopw.reset();
            index.search(
                query.data(), nq, topk, results.data(), nullptr, options, stats.data()
            );
            const float total_time = stopw.get_elapsed_micro();
            const size_t total_correct = count_correct(results, gt, nq);
            float qps = static_cast<float>(nq) / (total_time / 1e6F);
            float recall =
                static_cast<float>(total_correct) / static_cast<float>(total_count);
            uint64_t pages = 0;
            for (const auto& query_stats : stats) {
                pages += query_stats.read_pages;
            }

            all_qps[r][l] = qps;
            all_recall[r][l] = recall;
            all_pages[r][l] = static_cast<float>(pages) / static_cast<float>(nq);
        }
    }

    auto avg_qps = querying_example::column_averages(all_qps);
    auto avg_recall = querying_example::column_averages(all_recall);
    auto avg_pages = querying_example::column_averages(all_pages);

    std::cout << "nprobe\tQPS\trecall\tpages per query" << '\n';

    for (size_t i = 0; i < length; ++i) {
        std::cout << nprobes[i] << '\t' << avg_qps[i] << '\t' << avg_recall[i] << '\t'
                  << avg_pages[i] << '\n';
    }

    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

// Count the results of each query that appear in its top-k ground truth.
static size_t count_correct(
    const std::vector<rabitqlib::Id>& results, const gt_type& gt, size_t nq
) {
    size_t total_correct = 0;
    for (size_t i = 0; i < nq; i++) {
        for (size_t j = 0; j < topk; j++) {
            for (size_t k = 0; k < topk; k++) {
                if (static_cast<rabitqlib::Id>(gt(i, k)) == results[i * topk + j]) {
                    total_correct++;
                    break;
                }
            }
        }
    }
    return total_correct;
}

// Stop increasing nprobe when recall saturates or nprobe reaches the cluster count.
static std::vector<size_t> get_nprobes(
    const index_type& index,
    const std::vector<size_t>& all_nprobes,
    const data_type& query,
    const gt_type& gt
) {
    size_t nq = query.rows;
    size_t total_count = topk * nq;
    float old_recall = 0;
    std::vector<size_t> nprobes;

    for (auto nprobe : all_nprobes) {
        const bool probes_all = nprobe >= index.num_clusters();
        if (probes_all) {
            nprobe = index.num_clusters();
        }
        nprobes.push_back(nprobe);

        std::vector<rabitqlib::Id> results(nq * topk);
        rabitqlib::IvfSsdSearchOptions options;
        options.nprobe = nprobe;
        index.search(query.data(), nq, topk, results.data(), nullptr, options);
        const size_t total_correct = count_correct(results, gt, nq);
        float recall = static_cast<float>(total_correct) / static_cast<float>(total_count);
        if (probes_all || recall > 0.997 || recall - old_recall < 1e-5) {
            break;
        }
        std::cout << recall << '\t' << nprobe << std::endl << std::flush;
        old_recall = recall;
    }

    return nprobes;
}
