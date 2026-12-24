# Validation, state and shared helpers

Rules for checking inputs, updating owned state and sharing numerical code.
Part of the [development reference](../development.md).

## Validation, ownership, and numerical preparation

Keep validation at the public operation boundary and reuse only invariants established
for that operation. Buffer contents and per-record factors may change between calls:
validate them again even when reusing a query or workspace.

**Index inputs**

Every index entry point that accepts float data, centroids or queries calls
`check_coordinates` from `utils/input_checks.hpp` after its shape checks and before
mutating state: non-finite values and magnitudes above the clustering bound raise
`std::invalid_argument`. The core `quantize_*` encoders and `Lut` rely on that (the
LUT additionally rejects non-finite rotated queries) because quantization converts
floats to integers, which is undefined for NaN. Keep the check at the boundary rather
than inside per-vector kernels. IVF and HNSW `train` are the exception: they pass
training data only to k-means, which applies the same rule and bound in parallel
before using it, so they skip the serial pass; `set_centroids` still checks the
trained centroids. Cosine `train` keeps the serial check, because it normalizes the
data before k-means sees it.

**Python conversion**

`ensure_*` returns a normalized NumPy owner retained across GIL release;
`checked_cluster_ids` validates every ID while making the owned PID copy required by
builders.

Native calls borrow those arrays only within their established lifetime.

**Stable core v1**

Callers own codes, factors, queries and workspace; each operation checks its buffers and
ranges.

Prepared queries retain validated dimensions, bit width, metric and kernel selection;
conversion checks both layouts and each logical code before writing output.

**FastScan LUT preparation**

`Lut` owns prepared bytes; constructor/reset check shape once, then check borrowed scratch
and resize owned storage.

Private `build_lut` performs preparation with the established shape and scratch; reset
reuses capacity.

**Query correction**

`BatchQuery` owns its LUT and scalar corrections; `SplitBatchQuery` additionally borrows the
rotated query for reranking.

Complete LUT reset before updating the query's metric and correction metadata.

Keep the v1 `compute` checks for each code view, finite factors, unpacked code values,
and finite output. Keep scratch APIs allocation-bounded as documented; pointer reuse
alone is not permission to skip validation. The FastScan scratch pointers are borrowed
only during preparation and must never become retained query storage. Test rejected
resets, scratch reuse, and changed records alongside normal numerical parity.

## Exception-safe state updates

Keep owned storage and its dimensions, masks, pointers and correction metadata
consistent when allocation or copying throws. For query/LUT, rotator and visited-set
assignment, perform potentially throwing storage work before publishing metadata.
When several owned containers must change together, prepare a complete replacement
and commit it with a non-throwing move or swap. Do not replace these assignments
with memberwise defaults without checking failure ordering and borrowed pointers.

The `load` of `ivf::IVF`, `hnsw::HierarchicalNSW` and `symqg::QuantizedGraph` reads the
file into a new object (`read_format2` or `read_legacy`) and commits it with the class's
defaulted move assignment, so a failed load leaves the index unchanged and a new member
cannot be left out. Every member must be nothrow move-assignable: IVF and HNSW declare the
operator `noexcept` and default it in their `.cpp` files (`hnsw.hpp` is included by
ISA-flagged sources, where an inline definition could be compiled with their flags), so a
member whose move can throw still compiles but terminates the load. HNSW holds its entry-point mutex through a pointer for
this.

The supported index classes (`IvfIndex`, `HnswIndex`, `SymqgIndex`, `IvfSsdIndex`) document a failure
contract per operation in their headers. For example, a failed IVF `add` leaves the index
unchanged, while a failed HNSW `add` may leave part of the batch in the index, which stays
safe to search, save and destroy. The Python classes are bindings over the first three classes and
keep no index data of their own, only a copy of the training parameters and an access lock. Inside, the unsupported `construct` of
`hnsw::HierarchicalNSW` can fail early, keeping the old index, or later, invalidating it.
IVF checks IDs against the stored count, not the live count, because all points may have
been removed. Do not promise rollback for every index mutation. When changing these paths,
keep the header comments true and test the documented post-failure state and subsequent
reuse (`tests/failures/` covers allocation failures, and IVF-SSD write failures).

Exceptions from parallel loops are captured inside each iteration and rethrown after all
workers join. `rabitqlib.quant` (`FirstFailure` in `python_bindings/quant_bindings.cpp`)
rethrows the exception of the lowest failing row, so the error a Python call raises does
not depend on the thread schedule. Elsewhere the rethrown exception can differ between
runs when several rows fail: `index_detail::ParallelException` (OpenMP loops in indexes
and clustering) and the parallel core encoders (`one_bit_compact_codes`, through an
`omp critical` section) keep the first exception captured, while the native-thread path
of `index_detail::parallel_for`, which HNSW insertion and IVF `add` use by
default, keeps the last. Keep each behaviour where it is; use the lowest-row rule for new
code whose error message users compare across runs.

## Reuse numerical helpers without changing contracts

Share an existing calculation in its owning module rather than copying it into
each caller or ISA backend. QG batch correction lives in the private
`src/fastscan/qg_estimator.hpp`; callers explicitly select the accumulator
compatible with the prepared LUT. Scalar word-interleaved binary query scoring
(`detail::ip_x0_q_impl`, used only by deprecated helpers) is compiled once in
`src/utils/warmup_space.cpp`; its layout is distinct from the 512-coordinate warmup
layout. Retain translation-unit-local linkage for shared implementation bodies
compiled under different ISA flags.

Prefer standard value copying and existing size/layout helpers over new wrappers
or cached values derivable from authoritative state. Preserve arithmetic order,
precision and ownership while consolidating code. In templated numerical paths,
retain the computation type (`T`) for norms and correction intermediates; do not
narrow a supported double path to float. Verify supported non-float paths as well
as dispatched float kernels when changing shared formulas.
