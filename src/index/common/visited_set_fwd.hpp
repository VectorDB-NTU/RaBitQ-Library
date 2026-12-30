#pragma once

namespace rabitqlib {
// The library names its visited-set backend only here. HashBasedVisitedSet starts
// sublinear in the ID space and grows with the number of visited IDs.
// EpochBasedVisitedSet, in visited_set_epoch.hpp, is kept as the alternative: it never
// allocates during search, at 2 bytes per ID. Both clear in amortized O(1) and satisfy
// detail::CheckVisitedSet, and tests keep them behaviorally equivalent.
class HashBasedVisitedSet;
using VisitedSet = HashBasedVisitedSet;
}  // namespace rabitqlib
