# Index usage contracts

Shared input, count, concurrency and persistence conventions for IVF-RaBitQ, HNSW-RaBitQ and
SymphonyQG. Start with the [Python quick start](../quick_start.md) for a complete example.
For IVF-SSD, see its [usage contracts](ivf_ssd.md#usage-contracts).

## Input requirements

`IvfIndex`, `HnswIndex`, and `SymqgIndex` accept data and query arrays with shape
`(count, dim)`, converted to contiguous float32; the C++ classes of the same names
take row-major float32 buffers. Their FHT/block rotation requires
`64 <= dim <= 65536`. Supply the original dimension; the indexes pad internally
to a multiple of 32. Queries and centroids must have the same original dimension
as the indexed data.

Arrays whose data pointers are not aligned for float32 are copied into aligned
storage before native processing; inputs remain unchanged.

Data, centroids and queries must be finite. Coordinates are also limited to the
magnitude the clustering APIs accept, `sqrt(sqrt(FLT_MAX) / (64 * dim))` (about
`5e7` for `dim = 128`), so that squared distances and their products stay inside
float32. `train`, `set_centroids`, `add` and `search` raise `ValueError` (C++:
`std::invalid_argument`) for NaN, infinite, or larger coordinates before changing
the index. The C++ `quantize_*` encoders in `core/encoder.hpp` assume their
callers have validated the input.

These limits apply to the index classes in both languages. The C++ [stable core API](../rabitq/core_api.md)
accepts working dimensions from 2, with multiples of 32 required for `SplitPacked`.
C++ [MatrixRotator](../rabitq/rotator.md) has separate dimension and storage requirements;
the index classes do not expose a rotator choice.

## The cosine metric

With `metric="cosine"` (C++ `METRIC_COSINE`), every index scales data and queries to
unit length, stores the inner-product codes of the scaled vectors, and returns
`1 - cos` as the distance, the inner-product distance `1 - dot` of unit vectors.
IVF-RaBitQ and HNSW-RaBitQ also scale centroids passed to `set_centroids`.
Their codes represent residuals against these centroids, so centroids far from
the unit sphere, such as the means of unscaled data, would distort the estimates.
`train`, and the first `add` that trains,
compute centroids from the scaled vectors with spherical k-means and use them as
computed. Results equal those of a `metric="ip"` index built from the same vectors,
and given the same centroids, after this scaling. A zero vector stays zero, as in
hnswlib and Faiss: its true distance to every vector is 1, which quantized storage
estimates like any other distance.

Every index checks the original coordinates before scaling them. Because IVF-RaBitQ
and HNSW-RaBitQ then train on scaled copies, invalid training data is reported as
`IVF training data ...` or `HNSW training data ...` rather than with the k-means
message of the other metrics.
Each `train` or `add` call temporarily needs a float32 copy of its input for
normalization. To limit that memory, call `train` on a representative sample,
then `add` the vectors in batches. IDs continue across `add` calls, so adding the
batches in order gives each vector its row number as ID.

[SymphonyQG](qg.md) builds its graph in a single `add` call. Pass the entire
dataset at once and allow for a temporary float32 copy of all vectors during
normalization.

The metric is stored in the [index file](#index-file-compatibility), so a loaded index
keeps scaling its inputs. Releases up to 0.8 have no cosine metric: there, normalize
vectors yourself and use `metric="ip"`. The core quantization APIs, FastScan queries
and clustering reject `METRIC_COSINE`.

## Index counts

`num_points` and `num_stored_points` were unified in **0.7.0**, when HNSW-RaBitQ's
`num_points` started to exclude removed records; see the
[count migration guide](../modular_migration.md#unified-index-counts) when upgrading
from an earlier release. `capacity` is the property 0.7.0 called `max_elements`:
Python renamed it in 0.8.5, and the C++ `HnswIndex` provides `capacity()` from 0.9.

IVF-RaBitQ, HNSW-RaBitQ, and SymphonyQG expose these read-only Python properties
(the C++ classes use the same names with `()`):

| Property | Meaning |
| --- | --- |
| `num_points` | Nonremoved points |
| `num_stored_points` | Stored records, including removed ones |
| `capacity` (HNSW-RaBitQ only) | Logical record capacity, excluding SIMD padding |

`0 <= num_points <= num_stored_points`, and `num_stored_points <= capacity` for
HNSW-RaBitQ. Python's `max_elements` property, which 0.9 removed, was this capacity
on `HnswIndex` and equal to `num_stored_points` on the other two classes. Before
vectors are added, both point counts are zero; configured capacity may be nonzero. For
all three indexes, `len(index)` equals `num_points`. `is_trained` reports
whether IVF-RaBitQ or HNSW-RaBitQ centroids are set (by `train`, `set_centroids`,
the first `add`, or `load`), and is always `True` for SymphonyQG.

Removal decreases only `num_points`; slots and IDs remain occupied. Append IDs
start at the previous `num_stored_points`. Use this stored count for ID bounds,
and `num_points` for a live count. Counts survive save/load.

IVF-RaBitQ grows automatically and has no spare logical capacity after an append.
HNSW-RaBitQ's `add` grows its capacity geometrically, `reserve` preallocates
it, and `shrink_to_fit` reduces it to the stored count, or to 1 for an empty index. SymphonyQG has no incremental
updates: `add` builds the graph once, and both counts are equal afterwards.

`repr(index)` shows dimension, metric, quantization bits and live point count,
plus the training state for IVF/HNSW. IVF/HNSW also show stored count and centroid count; HNSW includes
its capacity, IVF the resolved routing strategy, and SymphonyQG its degree bound. The summary
reads only metadata and follows the same concurrency rules as property reads.

## Estimate storage

The following estimates describe the main float32 index storage, not total process
memory or peak construction memory. Let `d` be the original dimension, `D` the
stored padded dimension, and `B` the total quantized bits per dimension. New
indexes use `D = 32 * ceil(d / 32)`; loaded indexes retain their saved padding.

For IVF-RaBitQ/HNSW-RaBitQ, codes and factors occupy `V(B)` bytes per vector:

- One bit: `V(1) = D / 8 + 12` (three float32 factors).
- Two through nine bits: `V(B) = D * B / 8 + 20` (three binary and two extra-code factors).

| Index / mode | Main bytes per stored point or capacity slot |
| --- | --- |
| IVF-RaBitQ quantized | Approximately `V(B) + 4`, including the point ID |
| IVF-RaBitQ raw (`nbits=32`) | Approximately `D / 8 + 12 + 4*d + 4`, including filtering codes, raw vector and ID |
| HNSW-RaBitQ | `V(B) + 8*M + 12` per **capacity slot** for base-layer records: up to `2*M` neighbor IDs, a link count, cluster ID and label |
| SymphonyQG raw | `4*d + R*(D/8 + 12)`, where `R = max_degree` |
| SymphonyQG quantized | `D*B/8 + 8 + R*(D/8 + 12)`, with `B` equal to 4 or 8 |

IVF-RaBitQ allocates one-bit codes and their three factors in full batches of 32
**per cluster**. For cluster sizes `n_c`, that part costs
`sum(32 * ceil(n_c / 32)) * (D/8 + 12)` bytes. Extra codes/raw vectors and IDs
use the stored point count. Small clusters therefore increase padding overhead.
Centroids, routing structures and cluster metadata are additional.

HNSW-RaBitQ allocates base-layer records for its whole `capacity`, including unused capacity.
Upper-layer edges, locks, visited lists and other bookkeeping are
additional. Removing points does not reclaim their storage in either IVF-RaBitQ or HNSW-RaBitQ.

SymphonyQG stores a one-bit code and two factors **for each neighbor in each row**,
plus a four-byte neighbor ID. This accounts for `R*(D/8 + 12)` bytes per row,
even in quantized mode: reducing the vector's own code width does not shrink
these neighborhood copies.

For example, with `d=D=128`, four-bit storage, `M=16` and `R=32`, the terms above
are about 88 bytes per IVF-RaBitQ point before batch padding, 224 bytes per HNSW-RaBitQ capacity
slot, and 968 bytes per SymphonyQG row. These are layout calculations, not measured
RSS. All indexes also retain rotation state; construction, query scratch,
allocator overhead and update workspaces add to memory use. Measure process
memory on the intended workload when sizing a deployment.

These formulas follow `BatchDataMap` / `QGBatchDataMap` in
`fastscan/data_layout.hpp`, `BinDataMap` / `ExDataMap` in `core/data_layout.hpp`,
and the index record layouts described in the individual guides. Applications
allocating code buffers should call the corresponding `data_bytes()` helpers
rather than hardcode these estimates.

## Threading and file paths

The library releases the Python GIL during native index search,
construction, updates, and file I/O. The following contract applies to
`IvfIndex`, `HnswIndex`, and `SymqgIndex`:

| Operation on the same index | Concurrent access |
| --- | --- |
| `search`, `save`, `repr`, property reads, and HNSW-RaBitQ's `cluster_id_of` | May run together |
| `train`, `set_centroids`, `add`, `remove`, `reserve`, `reserve_cluster`, `shrink_to_fit`, and setting `cp`, where available | Require exclusive access, except SymphonyQG's `train`, which only checks its input, and an HNSW-RaBitQ `reserve` within the current capacity, which changes nothing; both may run with reads |

A conflicting call immediately raises
`RuntimeError("Index is busy: conflicting operation in progress")`.
It does not wait or queue an update. Access protection includes Python input
conversion and is released when the operation returns or raises an exception.
Different index objects can operate independently. Concurrent saves must use
different output paths.

Search parameters such as `ef_search`, `nprobe`, precision, and `num_threads` belong to
each call. When using a Python thread pool, consider `num_threads=1` to avoid
starting multiple native worker pools. Keep input arrays and any shared backing
storage unchanged for the entire call; do not resize or modify them from another
thread. Returned result arrays own their storage.

These access checks belong to the Python wrappers. C++ callers must synchronize
index updates themselves and use separate search output buffers.

`num_threads=0` selects the detected available logical CPU count, capped by the
OpenMP thread limit (`OMP_NUM_THREADS`, or `omp_set_num_threads` in C++). Positive
values set an upper limit, capped at the CPU count only; small workloads may use
fewer workers. On macOS, OpenMP runtimes bundled by different packages (for
example Faiss or PyTorch wheels) can crash when more than one of them starts
worker threads in the same process; set `OMP_NUM_THREADS=1` before the first
native call, or pass `num_threads=1`, in such processes.
`train` and `add` on every index, and IVF-RaBitQ `set_centroids`, default to all
CPUs (`None` or `0`); the clustering classes default to `0`. `search` defaults to one thread (`None` or `1`).
Multithreaded HNSW-RaBitQ `add` links points in a nondeterministic order, and so
does a multithreaded build of IVF-RaBitQ's HNSW centroid routing by `train`,
`set_centroids` or the first `add`. HNSW-RaBitQ training and IVF-RaBitQ training of up
to 2,000 clusters use `RaBitQKMeans`, whose result can depend on the thread count.
Pass `num_threads=1`, and `seed=` to the constructor, when a build must be reproducible.
On Linux, CPU detection accounts for affinity and OpenMP binding. Apply binding
before starting the program.

C++ paths use UTF-8 on Windows and native path bytes on POSIX.
Python `save`/`load` accept strings, `pathlib.Path` and `os.PathLike` objects;
existing `bytes` and `bytearray` paths remain supported. POSIX paths preserve native
bytes, but non-UTF-8 filenames require filesystem support. Windows byte paths use
UTF-8. Embedded null characters are rejected before file access. The HNSW sidecars
of IVF files from earlier releases use the same path conversion.

`save` writes a temporary file beside the destination and renames it into place, so a
failed save leaves an existing index unchanged. The temporary file is named
`rabitqlib-<16 hexadecimal digits>.tmp`, whatever the destination is called, so a
destination with the longest name the file system allows can be saved. A save that is
killed can leave such a file behind; it can be deleted when no save to that directory is
running. A replaced file keeps its permission
bits, but not its owner or other hard links. Symbolic links and other non-regular
destinations are written in place. IVF-RaBitQ writes one file that includes its HNSW
routing graph. IVF-SSD replaces two files, and a process killed between the two renames
leaves a pair that no longer loads; [save it to a new name](ivf_ssd.md#persistence)
instead.

## Shared index class contract

`IvfIndex`, `HnswIndex` and `SymqgIndex` follow these rules in C++
(`rabitqlib/index/*_index.hpp`) and in Python. A compile-time test checks the C++
types against the installed headers. In Python, the `rabitqlib.VectorIndex`
protocol types the members all three share: `len`, `dim`, `num_points`,
`num_stored_points`, `is_trained`, `metric`, `nbits`, `seed`, `train`, `add`,
`search` without its breadth argument, and `save`. It is a static type only;
`isinstance` does not accept it.

The C++ class [`IvfSsdIndex`](ivf_ssd.md#usage-contracts) follows the same rules,
except that `save` changes the index and needs exclusive access. Its `save` and
`load` also take a thread count, defaulting to every available CPU up to
`OMP_NUM_THREADS`.

**Thread counts.** Every `num_threads` argument has the same meaning:

| Value | Effect |
| --- | --- |
| None (C++ `std::nullopt`, or the field left unset) | The operation's default, below |
| 0 | Every available logical CPU, capped by `OMP_NUM_THREADS` |
| Positive | An upper limit; small workloads may use fewer workers |

Building operations take `std::optional<size_t>` in C++: `train`, IVF-RaBitQ
`set_centroids`, `AddOptions::num_threads` for IVF-RaBitQ and HNSW-RaBitQ `add`,
and the third argument of `SymqgIndex::add`. They default to every available CPU,
except that `train`, and the training in a first `add`, default to
`cp().num_threads`, which is 0 unless changed. Search defaults to one thread:
`IvfSearchOptions::num_threads` and `GraphSearchOptions::num_threads` are `size_t`
with default 1, and Python's `None` means 1. HNSW-RaBitQ `set_centroids` takes no
thread count, because it rotates the centroids serially; C++ `SymqgIndex::train`
takes none either, and the Python method accepts one and ignores it.

**Seeds.** The option structs take `std::optional<uint32_t> seed`; `seed()` returns
`std::optional<uint64_t>` on all three classes (Python `int | None`), with no value
for a file that does not record one: from a release up to 0.8 or re-saved from one, and
for IVF-RaBitQ also one the 0.9 C++ `ivf::IVF` class wrote when created with a point
count. IVF-RaBitQ and SymphonyQG seeds always fit in
32 bits, so `options.seed = index.seed()` recreates the settings. An HNSW-RaBitQ
file written by the C++ `hnsw::HierarchicalNSW` class of 0.9, which 0.10 no longer
installs, may hold a larger seed. The
same assignment still compiles, through `std::optional`'s converting assignment,
and silently keeps only the low 32 bits; check
`index.seed() && *index.seed() <= UINT32_MAX` before passing an HNSW-RaBitQ seed back.

**Errors.** An argument outside its documented range throws `std::invalid_argument`
(Python `ValueError`), a call in the wrong state `std::logic_error` (Python
`RuntimeError`), a file that loading finds damaged or unsupported
`rabitqlib::FormatError` (Python
`rabitqlib.FormatError`), and an allocation failure `std::bad_alloc` (Python
`MemoryError`). A C++ search batch whose output size overflows `size_t` throws
`std::length_error`. Messages are the Python ones, except where those name Python
values such as `None`. C++ data, centroid, query and ID pointers may be null only
when their count is 0; `distances` may always be null, and a null
`AddOptions::cluster_ids` routes the points. `add` and `remove` reject a null input with
a nonzero count, and a nonempty `search` a null `ids`, with `std::invalid_argument`
naming the class; `add` checks its data before the row count of a first `add`.

**Kept on purpose.** These differences and defaults are deliberate:

- A first IVF-RaBitQ `add` with fewer rows than `num_clusters` throws; a first
  HNSW-RaBitQ `add` trains `min(num_clusters, rows)` centroids.
- A first `add` without a thread count trains with `cp().num_threads` and then
  adds with every available CPU.
- SymphonyQG has no `cp`, `set_centroids`, `remove` or incremental `add`, and
  nothing to train.
- `load` returns the class itself, and the search breadth is `nprobe` for
  IVF-RaBitQ and `ef_search` for the graphs, so `VectorIndex` leaves both out.

## Index file compatibility

The compatibility suite loads frozen files written by v0.5.2, v0.7.2, v0.8.3, v0.9.0,
v0.10.0 and, for IVF-SSD, v0.11.0, compares search IDs and distances, and verifies
save/load migration and rejection of truncated or unsupported versions. Every index saves in
[index format 2](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#index-format-2),
which records the construction seed. See the
[fixture provenance and coverage](https://github.com/VectorDB-NTU/RaBitQ-Library/tree/main/tests/fixtures/persistence).

Which release can read a file depends on the direction:

| File | Read by 0.10 and 0.11 | Read by 0.9 | Read by 0.8 and earlier |
| --- | --- | --- | --- |
| Saved by 0.8 or earlier | Yes | Yes | See each index's format notes |
| Saved by 0.9 | Yes | Yes | No: format 2 |
| An earlier file loaded and saved again by 0.10 or 0.11 | Yes | Yes: it keeps its FHT/Kac or matrix rotation | No: format 2 |
| A new index created by 0.10 or 0.11 | Yes | No: `unknown rotator method 3` | No: format 2 |

[IVF-SSD](ivf_ssd.md) files, a main file and its `.ssd` companion, are new in 0.11: earlier
releases reject them with an error, and so do the other index classes.

New indexes use the FHT/block rotation, which index files and `rabitqlib.quant` blobs
store as rotator method 3 and which 0.9 rejects with `FormatError`. Preserving old
readers' ability to open new files is not guaranteed, so if you may downgrade, keep a
copy of each file saved by the older release before you upgrade.

A truncated, mismatched or unsupported file, or a corrupt one that the checks detect
([bulk data has no checksum](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#section-table)),
raises `rabitqlib.FormatError`,
a subclass of both `ValueError` and `RuntimeError`, so `except RuntimeError`
handlers still catch it. A file that cannot be opened raises a plain `RuntimeError`;
a read that fails after opening looks like truncation and raises `FormatError`.
C++ loaders throw `rabitqlib::FormatError` from `rabitqlib/index/format_error.hpp`,
a subclass of `std::runtime_error`.

Index files are trusted input. Loaders validate structure and reject truncated,
inconsistent, or unsupported files so that mistakes are reported, but they are
not a security boundary: a crafted file can make `load` allocate its stored
capacity or violate invariants that later `add` and `remove` calls rely on.
Load only files written by this library.
