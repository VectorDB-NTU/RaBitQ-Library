#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "querying_example.hpp"
#include "rabitqlib/index/symqg_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/stopw.hpp"
#include "vecs_example.hpp"

using index_type = rabitqlib::SymqgIndex;

std::vector<size_t> efs = {
    10,
    20,
    40,
    50,
    60,
    80,
    100,
    150,
    170,
    190,
    200,
    250,
    300,
    400,
    500,
    600,
    700,
    800,
    1500};
size_t test_round = 3;
size_t topk = 10;

int run(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " <arg1> <arg2> <arg3>\n"
                  << "arg1: path for index \n"
                  << "arg2: path for query file, format .fvecs\n"
                  << "arg3: path for groundtruth file format .ivecs\n";
        return 1;
    }

    const std::string index_file = vecs_example::index_path(argv[1]);
    char* query_file = argv[2];
    char* gt_file = argv[3];

    const auto query = vecs_example::read_vecs<float>(query_file);
    const auto gt = vecs_example::read_vecs<uint32_t>(gt_file);
    size_t nq = query.rows;
    size_t total_count = nq * topk;

    auto qg = index_type::load(index_file.c_str());

    rabitqlib::StopW stopw;

    std::vector<std::vector<float>> all_qps(test_round, std::vector<float>(efs.size()));
    std::vector<std::vector<float>> all_recall(test_round, std::vector<float>(efs.size()));

    for (size_t r = 0; r < test_round; r++) {
        for (size_t i = 0; i < efs.size(); ++i) {
            size_t ef = efs[i];
            size_t total_correct = 0;
            float total_time = 0;
            rabitqlib::GraphSearchOptions options;
            options.ef_search = ef;
            std::vector<rabitqlib::Id> results(total_count);
            std::vector<float> dists(total_count);
            stopw.reset();
            qg.search(query.data(), nq, topk, results.data(), dists.data(), options);
            total_time = stopw.get_elapsed_micro();
            for (size_t z = 0; z < nq; z++) {
                for (size_t y = 0; y < topk; y++) {
                    for (size_t k = 0; k < topk; k++) {
                        if (static_cast<rabitqlib::Id>(gt(z, k)) == results[z * topk + y]) {
                            total_correct++;
                            break;
                        }
                    }
                }
            }
            float qps = static_cast<float>(nq) / (total_time / 1e6F);
            float recall =
                static_cast<float>(total_correct) / static_cast<float>(total_count);

            all_qps[r][i] = qps;
            all_recall[r][i] = recall;
        }
    }

    auto avg_qps = querying_example::column_averages(all_qps);
    auto avg_recall = querying_example::column_averages(all_recall);

    std::cout << "EF\tQPS\tRecall\n";
    for (size_t i = 0; i < avg_qps.size(); ++i) {
        std::cout << efs[i] << '\t' << avg_qps[i] << '\t' << avg_recall[i] << '\n';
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
