#pragma once

namespace rabitqlib {
// The library names its visited-set backend only here. HashBasedVisitedSet keeps
// memory sublinear in the ID space. EpochBasedVisitedSet, in the private
// src/index/visited_set_epoch.hpp, is kept as the alternative: it clears in
// amortized O(1) and never allocates during search, at 2 bytes per ID. Both satisfy
// detail::CheckVisitedSet, and tests keep them behaviorally equivalent. Switching
// this alias to it would also require installing that header again, because
// installed headers name the alias.
class HashBasedVisitedSet;
using VisitedSet = HashBasedVisitedSet;
}  // namespace rabitqlib
