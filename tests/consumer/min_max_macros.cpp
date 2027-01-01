// <windows.h> defines function-like min and max macros unless NOMINMAX is set. The public
// headers must compile after it. Two internal ones that include the bundled Eigen,
// core/detail/eigen.hpp and core/detail/random_matrix.hpp, cannot and are left out.
// Standard headers come first because some implementations reject such macros.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <ratio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#undef min
#undef max
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))

// These include every other installed header except the two above.
#include "rabitqlib/clustering/qgemeans.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/estimator.hpp"
#include "rabitqlib/core/provisional/quantize.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/fastscan/highacc_fastscan.hpp"
#include "rabitqlib/fastscan/provisional/quantize.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/hnsw_index.hpp"
#include "rabitqlib/index/ivf_index.hpp"
#include "rabitqlib/index/symqg_index.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/io.hpp"
#include "rabitqlib/utils/stopw.hpp"
#if __has_include("rabitqlib/index/ivf_ssd_index.hpp")
#include "rabitqlib/index/ivf_ssd_index.hpp"
#endif
