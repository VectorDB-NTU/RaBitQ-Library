# Index API, files and search

Rules for the index classes, their files, removal and concurrent insertion.
Part of the [development reference](../development.md).

## Change an index API

The supported C++ index API is `IvfIndex`, `HnswIndex` and `SymqgIndex` in
`include/rabitqlib/index/*_index.hpp`, with the names, defaults and behaviour of the Python
classes, and their messages where those do not name Python values; the bindings wrap them.
The `ivf_ssd` component adds `IvfSsdIndex`, which has no Python binding; its engine is
private to `src/index/ivf_ssd/` and is not installed.
The classes the others wrap, `ivf::IVF`, `hnsw::HierarchicalNSW`, `symqg::QuantizedGraph` and
`QGBuilder`, are private since 0.10 (`src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg,symqg/symqg_builder}.hpp`), without
documentation or a compatibility promise; the clustering sources use the graph classes, and
tests and the IVF search hot-path benchmark include them through `src/index`. They are also
the only writers of matrix-rotator files, which the supported classes do not offer but
readers must keep loading (`tests/fixtures/persistence/v0.9.0/`; see the
[fixture README](../../tests/fixtures/persistence/README.md) for writing them from a later
release). Samples and docs use the supported classes.

Update the C++ declaration/implementation, the corresponding file in `python_bindings/`, Python
type stubs, tests, samples, and the relevant page under `docs/docs/index/`. Preserve public signatures where
possible; add a forwarding overload when evolving an API compatibly. Index construction
and buffer changes must also preserve the [ID marker](#search-buffer-id-marker) and
[borrowed-input lifetimes](#ownership-during-construction).

The four classes share the [index class contract](../docs/index/usage.md#shared-index-class-contract):
thread counts, seed types, errors and null pointers. `tests/consumer/index_api_contract.cpp`
checks its C++ types at compile time against the installed headers, and the
`rabitqlib.VectorIndex` protocol (`python_bindings/__init__.py` and `__init__.pyi`, with
conformance checks in `tests/python/typing/public_api.py`) types the shared Python
members; change a shared member in all four classes and in both checks. A building
operation takes `std::optional<size_t> num_threads` and resolves no value in the class, to
0 or, for training, to `cp().num_threads`, never to the internal classes' default, which
ignores `OMP_NUM_THREADS`. The constructor
and the staged first `add` of `IvfIndex` and `HnswIndex` create the internal index from one
`IvfConfig` or `HnswConfig` (in their `src/index/*/*_index.cpp`); add a new creation setting
there, not as another getter read.

## Filesystem paths

Filesystem path strings are UTF-8 on Windows and native path bytes on POSIX. Use
`io_impl::filesystem_path` from `utils/path.hpp` before opening files or querying
filesystem metadata, including the HNSW sidecar of earlier IVF files. It converts UTF-8 to native Unicode
on Windows and preserves existing path bytes on Linux/macOS.
When an IVF, HNSW or SymphonyQG file cannot be opened, the error names the path string the
caller passed, not a converted or temporary path. On POSIX, the Python bindings decode
the messages of `std::runtime_error` and `std::filesystem::filesystem_error` with the file
system encoding, since the path may not be UTF-8.

For path-only changes, check path conversion and the affected I/O operations; the
format audit below applies when serialized data or its interpretation changes.
Python path callbacks also follow the [binding rules](python-bindings.md#change-python-bindings).

## Change persistence

Use the [path conversion helper](#filesystem-paths) for file access. Preserve
[removal markers](#removal-markers-and-search) and [stored rotation/dimensions](quantization.md#rotation-and-padded-dimensions).

Frozen release-produced indexes and reference searches live in `tests/fixtures/persistence/`;
keep their provenance and hashes, and do not regenerate them with the current writer.
`tests/python/fixtures/` holds further frozen legacy index files and, under `quant/`, the
`rabitqlib.quant` byte formats; the same rule applies.

Index files are trusted input (see the [usage guide](../docs/index/usage.md)): validate structure and sizes so
that corrupt or mismatched files are reported before allocation, without treating a
crafted file as a supported input.
Readers throw `rabitqlib::FormatError` (`include/rabitqlib/index/format_error.hpp`) for
any truncated, corrupt, mismatched or unsupported content, including errors raised by
shared validators while loading; only a file that cannot be opened throws a plain
`std::runtime_error`. Python maps it to `rabitqlib.FormatError`; rejection tests assert it.

A change to stored records or rotator bytes also belongs in the release notes for downstream
engines ([layout invariants](quantization.md#layout-invariants)). Do not silently reinterpret an old file. Every index writes index format 2
([`docs/formats.md`](../formats.md#index-format-2), container in `src/index/format/format2.*`); each
index's format 2 reader and writer are in `src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg}_format.cpp` or
`src/index/ivf_ssd/persistence.cpp`, and its readers of earlier layouts in
`src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg}_legacy.cpp`. Change the format
only by its [compatibility rules](../formats.md#compatibility-rules): an additive change appends
header fields, adds sections, adds feature bits, or gives a nested blob's field a value that
its readers reject when unknown (such as a new rotator `method`), and keeps `version = 2`, because every 0.9
reader rejects any other `version`; a change an older reader cannot detect needs
`version = 3`. Each released format change adds a frozen fixture, plus synthetic "future"
fixtures for the rules (`tests/unit/rabitqlib/index/format2_test.cpp`). Use fixed-width fields
(earlier layouts store several `size_t` fields; keep their readers unchanged), validate sizes
before allocation, check every read, and keep a compatibility fixture or an explicit rejection
path. Changes to shared serialization helpers require auditing every format using them.
Every `save` writes through `index_detail::save_replacing` (`src/index/format/file_replacement.hpp`),
which writes a temporary sibling and renames it into place, so a failed save leaves an existing
regular file unchanged (a symlink or other non-regular destination is written in place); a new
writer must use it too. The sibling's name has a fixed length (`rabitqlib-<16 hex digits>.tmp`),
because a name that appends to the destination's can exceed the file system's limit. The
digits mix a random number with a hash of the destination, and the writer's own open creates
the file: creating it first and opening it again fails under a umask without owner write.
Every index still reads its earlier layouts: IVF-RaBitQ's `RABQIDX1` versions, its raw-vector
layout `RBFQRAW1` and unversioned files, HNSW-RaBitQ's unversioned layout, and SymphonyQG's
versioned quantized layout and raw fallback. Preserve those readers unless a breaking change is explicitly requested. When a writer moves to
a new format, freeze the last files of the old writer as release-produced fixtures first.

### IVF formats and initialization

New IVF files use index format 2 (`docs/formats.md`): the resolved initializer type
is in `ivf_params`, and the routing data, including the HNSW graph, is a section of
the one file. Earlier `RABQIDX1` v2 files store the initializer type; files without it
(`RABQIDX1` v1, `RBFQRAW1` and unversioned files) infer the historical Flat/HNSW choice at
20,000 clusters, independently of current auto selection. Those layouts keep HNSW routing in the `<file>.hnsw` sidecar. New IVF auto
routing uses Flat below 5,000 clusters, Flat RaBitQ below 60,000, and HNSW otherwise.
These thresholds are kept together in `src/index/ivf/ivf_initializer.hpp`.
Legacy quantized files and raw v1 files infer 64-dimension padding.

## Search-buffer ID marker

`SearchBuffer` uses the top bit of `PID` as an internal checked marker. Real point IDs therefore
must remain below `buffer::kSearchBufferMaxPointCount`. An empty result slot holds `kPidMax`
inside; the supported index classes return it as `kNoId` (-1). Do not change `PID`, sentinel values, or
checked-bit manipulation independently. IVF-SSD uses no marker in its result buffer.
It uses 32-bit IDs up to 2^32 points and 64-bit IDs above that, and returns `kNoId`
for empty slots.

## Ownership during construction

Some index builders retain non-owning access to input vectors only during synchronous construction.
Do not extend such a pointer's lifetime without introducing explicit ownership. The Python
wrappers pass `add` an owned, validated copy of the cluster IDs.

## Removal markers and search

Apply the relevant index's rules when changing estimators, scans, graph traversal,
updates or persistence. These markers affect live search as well as saved files.

### IVF removal

IVF-RaBitQ `remove` stores a removed point as `f_add = +inf` inside the existing batch data, so it needs no
discriminator. No index written before `remove` existed has an infinite `f_add`, so nothing in an old
file is reinterpreted. In the legacy file formats readable by release 0.5.0, that reader also
excludes removed points. This compatibility of the removal marker does not extend to index
format 2, which the current writer uses: releases up to 0.8 cannot read current saves, even when
resaving a loaded legacy index. Keep this convention when touching IVF-RaBitQ code:

- Every estimator and scan path must turn `f_add = +inf` into an infinite estimated distance and an
  infinite lower bound, and never into NaN. A NaN distance would enter the result buffer.
- `fastscan::unpack_codes` must stay the exact inverse of `pack_codes`; `IVF::add` uses it to refill
  the partial last batch of a cluster.
- `IvfRemoveTest.ExcludesRemovedPointsOnEveryScanPath`, `IvfRemoveTest.SurvivesSaveLoadAndLaterAdds`,
  and `FastScanPackingTest.UnpackInvertsPackIncludingTailsAndDoesNotOverrun` guard these rules.

### HNSW removal

HNSW-RaBitQ `remove` sets the high bit (`kRemovedMask`) of the stored cluster ID. `construct` and `load`
cap the number of clusters at 2^31, so no index written before `remove` existed has that bit set and
nothing in an old file is reinterpreted. A file that has removals is rejected by releases 0.3.7
through 0.5.1, whose `load` range-checks every cluster ID; that rejection is the compatibility path.
It does not extend to index format 2, which the current writer uses: releases up to 0.8 cannot read
current saves. This mark is unrelated to the `SearchBuffer` ID marker. Keep these rules when touching HNSW-RaBitQ code:

- Read cluster IDs only through the masking accessors. Internal code (estimators,
  routing, and the `add` reconstruction) uses the unchecked private `stored_cluster_id`;
  the public `cluster_id_of` adds storage and label checks, so it must stay out of the
  per-candidate search kernels.
- A removed point stays in the graph: base-layer search still inserts it into `search_pool`, and
  `add` may link to it. Only the result buffer skips it, including when it is the entry point.
- `load` masks the bit before range-checking the cluster ID.
- `HnswRemoveTest.SearchReachesLivePointsThroughRemovedOnes`,
  `HnswRemoveTest.SurvivesSaveLoadResizeAndLaterAdds`, and
  `HnswRemoveTest.LoadRejectsAnOutOfRangeClusterEvenWithTheMark` guard these rules.

## HNSW insertion locks

Concurrent HNSW-RaBitQ insertion (`add_point` and `add_point_quant` in `src/index/hnsw/hnsw.cpp`)
is deadlock-free only because of the following protocol; keep it when changing insertion:

- Each insertion holds its own node's mutex (`link_list_locks_[new_node_id]`) for the
  whole insertion.
- While holding it, the insertion takes at most one other node mutex at a time: one per
  visited node while searching a layer, one per selected neighbour while linking.
- Layers are processed from the top down, and a new node becomes reachable on layer L only
  after its own insertion has finished searching layer L. An insertion on layer L therefore
  waits only for insertions that finished searching layer L before it did; they may still
  be linking on L. Those never wait for it: they chose their layer-L neighbours before it
  became reachable on L, and it is not yet reachable on any lower layer.
- `entry_point_mutex_` is taken right after the node mutex, before the new node is
  reachable, and is held for the whole insertion when the node raises the top layer. An
  insertion waiting for it holds only its own unreachable node, so no cycle can form.

Do not replace the per-node mutexes with striped locks: two nodes sharing a mutex would let
an insertion block on the mutex it already holds. Keep one mutex per capacity slot for the
life of the index; creating them for each `add` call instead would cost O(capacity) per call.

Insertion must not introduce shared random state. A point's level stays a pure function of
the seed and its label (`point_level` in `src/index/hnsw/hnsw.cpp`; 100 for a file without a
seed), so levels do not depend on thread scheduling, on save and load, or on an earlier
failed attempt, and a single-threaded build stays deterministic.
