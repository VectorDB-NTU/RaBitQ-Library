#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/utils/stopw.hpp"
#include "vecs_example.hpp"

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

template <class T>
void build(
    const char* data_file,
    size_t num_clusters,
    const rabitqlib::IvfSsdOptions& options,
    const std::string& index_file
) {
    const auto data = vecs_example::read_vecs<T>(data_file);
    const size_t num_points = data.rows;
    const size_t dim = data.cols;
    std::cout << "data loaded\n";
    std::cout << "\tN: " << num_points << '\n';
    std::cout << "\tDIM: " << dim << '\n';

    rabitqlib::StopW stopw;
    rabitqlib::IvfSsdIndex index(dim, num_clusters, options);
    index.add(data.data(), num_points);  // The first add also trains the centroids.
    std::cout << "points added\n";
    index.save(index_file.c_str());
    const float minutes = stopw.get_elapsed_sec() / 60;
    std::cout << "index saved: " << index_file << " and " << index_file << ".ssd\n";
    std::cout << "Indexing time " << minutes << " min\n";
}

}  // namespace

int run(int argc, char** argv) {
    if (argc < 5 || argc > 8) {
        std::cerr << "Usage: " << argv[0] << " <arg1> <arg2> <arg3> <arg4> [arg5] [arg6] "
                  << "[arg7]\n"
                  << "arg1: path for data file, format .fvecs (float32) or .bvecs (uint8)\n"
                  << "arg2: number of clusters\n"
                  << "arg3: total number of bits for quantization (2-9), or 32 to keep "
                     "the vectors\n"
                  << "arg4: path for saving index; the index also writes <arg4>.ssd\n"
                  << "arg5: metric type (\"l2\" or \"ip\"), l2 by default\n"
                  << "arg6: centroid routing (\"flat\", \"hnsw\" or \"irq\"), irq by "
                     "default\n"
                  << "arg7: leading rotated dimensions whose one-bit codes stay in memory, "
                     "a multiple of 64; 0, the default, keeps them all\n";
        return 1;
    }

    rabitqlib::IvfSsdOptions options;
    const std::string metric_str = argc > 5 ? argv[5] : "l2";
    if (metric_str == "ip" || metric_str == "IP") {
        options.metric = rabitqlib::METRIC_IP;
    } else if (metric_str != "l2" && metric_str != "L2") {
        throw std::invalid_argument("Metric type must be l2 or ip");
    }
    std::cout << "Metric Type: " << (options.metric == rabitqlib::METRIC_IP ? "IP" : "L2")
              << '\n';
    if (argc > 6) {
        options.routing = parse_routing(argv[6]);
    }
    if (argc > 7) {
        const size_t mem_dim = std::stoull(argv[7]);
        if (mem_dim != 0) {
            options.mem_dim = mem_dim;
        }
    }

    const char* data_file = argv[1];
    const size_t num_clusters = std::stoull(argv[2]);
    options.nbits = std::stoull(argv[3]);
    const std::string index_file = vecs_example::index_path(argv[4]);

    if (std::filesystem::path(data_file).extension() == ".bvecs") {
        build<uint8_t>(data_file, num_clusters, options, index_file);
    } else {
        build<float>(data_file, num_clusters, options, index_file);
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
