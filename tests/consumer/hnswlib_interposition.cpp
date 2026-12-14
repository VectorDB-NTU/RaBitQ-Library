// A program that also uses upstream hnswlib defines hnswlib's inline functions too. The
// library compiles its vendored copy under a namespace of its own, so the linker must
// not bind the library's calls to the program's definitions. This program defines one
// that HNSW routing reaches on every add and search, as an ordinary (strong) function.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "rabitqlib/index/ivf/types.hpp"
#include "rabitqlib/index/ivf_index.hpp"
#include "rabitqlib/index/types.hpp"

namespace hnswlib {
class VisitedList;
class VisitedListPool {
   public:
    VisitedList* getFreeVisitedList();
};
VisitedList* VisitedListPool::getFreeVisitedList() {
    std::fputs("the library called the program's hnswlib\n", stderr);
    // OpenMP workers may get here together, and exit() must not run twice.
    std::_Exit(EXIT_FAILURE);
}
}  // namespace hnswlib

int main() {
    constexpr size_t kDimension = 64;
    constexpr size_t kPoints = 500;
    std::mt19937 generator(1);
    std::normal_distribution<float> normal;
    std::vector<float> data(kDimension * kPoints);
    for (float& value : data) {
        value = normal(generator);
    }
    rabitqlib::IvfOptions options;
    options.routing = rabitqlib::ivf::Routing::HNSW;
    rabitqlib::IvfIndex index(kDimension, 16, options);
    index.add(data.data(), kPoints);
    rabitqlib::Id id = kPoints;
    index.search(data.data(), 1, 1, &id, nullptr);
    if (id >= kPoints) {
        std::fputs("search returned no point\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
