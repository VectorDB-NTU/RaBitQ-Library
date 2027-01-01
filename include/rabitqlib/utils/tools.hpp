#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace rabitqlib {
template <typename T>
constexpr T div_round_up(T x, T divisor) {
    static_assert(std::is_integral_v<T>, "T must be an integral type");
    return (x / divisor) + static_cast<T>((x % divisor) != 0);
}

constexpr size_t div_round_up(size_t val, size_t div) {
    return div_round_up<size_t>(val, div);
}

constexpr size_t round_up_to_multiple(size_t val, size_t multiple_of) {
    return multiple_of * div_round_up(val, multiple_of);
}

inline size_t floor_log2(size_t x) {
    size_t ret = 0;
    while (x > 1) {
        ++ret;
        x >>= 1;
    }
    return ret;
}

inline size_t ceil_log2(size_t x) {
    size_t ret = floor_log2(x);
    return (size_t{1} << ret) < x ? ret + 1 : ret;
}

// Available logical CPUs in the calling context, with a hardware-count fallback.
size_t total_threads();

// total_threads() capped by the OpenMP thread limit (OMP_NUM_THREADS or
// omp_set_num_threads), so applications can limit every automatic team.
size_t default_threads();

// Zero selects default_threads(); explicit requests cannot exceed total_threads().
inline size_t resolve_num_threads(size_t requested) {
    if (requested == 1) {
        return 1;
    }
    if (requested == 0) {
        return default_threads();
    }
    return (std::min)(requested, total_threads());
}

namespace detail {
// OpenMP team size for work_items items: at least one and representable as int.
inline int openmp_team_size(size_t requested, size_t work_items) {
    constexpr auto kMaxTeam = static_cast<size_t>((std::numeric_limits<int>::max)());
    const size_t team = (std::min)({resolve_num_threads(requested), work_items, kMaxTeam});
    return static_cast<int>((std::max)(team, size_t{1}));
}
}  // namespace detail

}  // namespace rabitqlib
