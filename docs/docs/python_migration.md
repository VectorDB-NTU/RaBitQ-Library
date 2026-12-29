# Python migration guide

Since 0.8, `IvfIndex`, `HnswIndex` and `SymqgIndex` follow a `train` → `add` →
`search` workflow, as Faiss indexes do; since 0.8.2 the first `add` trains, so
construct → `add` → `search` is enough, and `train` remains for training on a
sample. IVF-RaBitQ and HNSW-RaBitQ learn their own centroids, so you no longer
run k-means and pass the centroids and assignments to `build`; SymphonyQG has
nothing to train and builds its graph in `add`. Code written for 0.7
still runs in 0.8, where each old form raises a `DeprecationWarning` at your call
site. **0.9 removes those forms**: a removed call raises `TypeError`, and a removed
attribute `AttributeError`.

If your code already uses the 0.8 forms, go to
[From 0.8 to 0.9](#from-08-to-09): 0.9 renames some of them. Code that runs on 0.9
runs on 0.10, with one exception that
[From 0.9 to 0.10](#from-09-to-010) describes with the other changes, and code that runs on
0.10 runs on 0.11, apart from one [input check](#from-010-to-011). 0.8.5 accepts both
spellings, so you can make every change on 0.8.5, with its warnings as a guide,
before upgrading.

The tables below give each replacement in its 0.9 spelling. In 0.8, a 0.7 call
that raises a deprecation warning keeps its 0.7 behavior unless an item says
otherwise, and calls that are valid in both versions, such as `add(x)` and
`search`, follow the 0.8 rules.

## IVF-RaBitQ and HNSW-RaBitQ

### Old and new calls

| 0.7 | Since 0.8 |
| --- | --- |
| `IvfIndex(dim, max_elements, num_clusters, nbits, metric, initializer)` | `IvfIndex(dim, num_clusters, nbits=..., metric=..., routing=..., seed=None)` (`initializer=` before 0.8.5); storage grows on `add` |
| `IvfIndex(dim=..., max_elements=..., num_clusters=..., nbits=...)` | the same, without `max_elements` |
| `HnswIndex(dim, max_elements, M=16, ef_construction=200, nbits=8, metric="l2", random_seed=100)` | `HnswIndex(dim, nbits=..., num_clusters=16, M=16, ef_construction=200, metric="l2", seed=None)` (`seed=100` in 0.8); capacity grows on `add`, and `reserve(n)` preallocates it (`resize(n)` before 0.8.5) |
| `HnswIndex(..., random_seed=s)` | `HnswIndex(..., seed=s)` |
| `kmeans = RaBitQKMeans(dim, k)`<br>`kmeans.train(x)`<br>`index.build(x, kmeans.centroids, kmeans.assignments)` | `index.add(x)`, which trains on `x` first (since 0.8.2; in 0.8.0 and 0.8.1, call `index.train(x)` first) |
| `index.build(x, centroids, cluster_ids)` | `index.set_centroids(centroids)`<br>`index.add(x, cluster_ids=cluster_ids)` |
| `index.add(x, cluster_ids, num_threads, fast_quantization)` | `index.add(x, cluster_ids=..., num_threads=..., fast_quantization=...)` |
| `index.is_built` | `index.is_trained`, or `len(index) > 0` for "holds vectors" |

Except for `dim` and IVF-RaBitQ's `num_clusters`, constructor arguments are
keyword-only since 0.8. Since 0.8.2, `nbits` defaults to 7 (0.8.0 and 0.8.1 required
it). HNSW-RaBitQ used to default to `nbits=8`.

`train` uses the settings in `index.cp`: 10 iterations (25 before 0.8.2), at most 256 sampled
vectors per centroid, spherical k-means for `metric="ip"` (and, from 0.9, `"cosine"`), and the index seed.
See [IVF-RaBitQ training](index/ivf.md#training-centroids-in-python) for the
details and for `set_centroids`. The [clustering classes](clustering.md) still
work if you want to run k-means yourself.

### Behavior changes

- **Thread defaults.** `train` and `add` now default to every available CPU,
  capped by `OMP_NUM_THREADS` since 0.8.1; 0.7 `build` and `add` defaulted to one thread.
  With `num_threads=None`, `add` uses `0`, every available CPU, and training, in `train`
  or in a first `add`, uses `cp.num_threads`, which is also 0 unless you change it. Since 0.8.5, IVF-RaBitQ `set_centroids` follows
  the same default and takes `num_threads`; before, it always used every CPU and
  ignored `OMP_NUM_THREADS`. This applies to every `add` call that does not
  pass `num_threads`, including 0.7 code such as `index.add(x)`, without a
  warning. `search` still defaults to one thread.
- **HNSW-RaBitQ builds are not reproducible by default.** With more than one
  thread, `add` links points in a nondeterministic order. Pass `num_threads=1`
  to `add`, and since 0.9 a `seed`, for the same graph on every run. The same seed
  no longer reproduces the graph of 0.7 `build`: 0.10 changed the rotation and how
  each point's level is chosen.
- **IVF-RaBitQ HNSW routing builds are not reproducible by default.** 0.7 `build`
  built the routing graph with its own thread count, one by default. With more
  than one thread, `set_centroids`, `train` and a training `add` build it in a
  nondeterministic order; pass `num_threads=1` (to `set_centroids` since 0.8.5)
  and a fixed `seed` for the same graph on every run.
- **`k` above the point count.** 0.8.0 and 0.8.1 raised `ValueError` when `k`
  exceeded `num_stored_points` (HNSW-RaBitQ) or the point count (IVF-RaBitQ,
  SymphonyQG). Since 0.8.2, every index accepts any `k >= 1` and fills missing
  slots with ID `2**32 - 1` (`-1` since 0.9) and distance `inf`; test
  `np.isfinite(distances)`, which works in both.
- **HNSW-RaBitQ capacity grows.** `add` resizes the index, at least doubling it,
  instead of raising `ValueError` when the batch does not fit.
- **State errors.** Calling `add` with `cluster_ids`, `search`, `remove`,
  `reserve_cluster` (`reserve` before 0.8.5) or `save` before training raises `RuntimeError("IvfIndex must be
  trained or loaded before ...")`; the 0.7 message said "built". Since 0.8.2,
  `add` without `cluster_ids` trains first. A trained index without vectors
  cannot be saved. `repr` shows `is_trained` instead of `is_built`.
- **Seeds.** `IvfIndex` still draws a random rotation seed by default, and now
  reports it as `index.seed`; pass it back as `seed=` to reproduce an index with the same
  release, build, data and parameters. Also pass `num_threads=1` wherever training runs
  (`train` or a training first `add`; up to 2,000 clusters training uses `RaBitQKMeans`,
  whose result can depend on the thread count) and, with HNSW routing, wherever the
  routing graph is built.
  Indexes loaded from files written by releases up to 0.8 report `seed=None`.
- **HNSW-RaBitQ `num_clusters`** reports the configured count (16 by default)
  before training, where 0.7 reported 0 before `build`.

## SymphonyQG

| 0.7 | Since 0.8 |
| --- | --- |
| `SymqgIndex(dim, max_degree, metric, quantization_bits)` | `SymqgIndex(dim, max_degree=..., metric=..., nbits=...)`; every argument after `dim` is keyword-only |
| `quantization_bits=0` (raw vectors), `4`, `8` | `nbits=32` (raw vectors, the default), `4`, `8` |
| `index.build(x, ef_construction, num_threads, init)` | `SymqgIndex(dim, ef_construction=..., init=..., seed=...)`<br>`index.add(x, num_threads=...)` |
| `index.search_batch(q, k, ef)` | `index.search(q, k, ef_search)`; the breadth is now optional |
| `index.quantization_bits` | `index.nbits` (32 instead of 0 for raw vectors) |
| `index.is_built` | `len(index) > 0` |

`train(x)` exists for a uniform workflow but only checks `x` as `add` would,
and `is_trained` is always `True`. `add` builds the graph from all vectors and can run only once;
a second `add`, or `add` on a loaded index, raises `RuntimeError`, as Faiss's
NSG index does; create a new index to rebuild, where 0.7 `build` replaced the
existing graph.

`search` now treats its breadth (`ef_search`; `ef` before 0.8.5) like HNSW-RaBitQ:
omitted, it uses
`max(k, 64)` (`max(k, 10)` before 0.8.2), and a smaller one is raised to `k`. In 0.7, both raised
`ValueError`. `add` uses every CPU by default, where `build` used one thread.
The seed now also drives graph construction: without `seed`,
each index draws one random seed and reports it as `index.seed`; 0.7 drew
separate random seeds for the rotation and the graph. Before vectors are added,
`search` and `save` raise `RuntimeError("SymqgIndex has no vectors; ...")`.

## Files and C++

Saved files are unchanged in 0.8, and so is the `max_elements` property up to 0.8.4 (see
[From 0.8 to 0.9](#from-08-to-09)). `HnswIndex.search`
without a search breadth uses `max(k, 64)` since 0.8.2 (`max(k, 10)` before), which changes
its results and latency; pass the breadth as the third argument to keep the old window. Files written by 0.7
load as trained indexes, except empty, untrained HNSW-RaBitQ files, which need
`train` before `add`.

For C++ in 0.8, the existing index constructors and `construct` are unchanged, and
`IVF::train` and `HierarchicalNSW::train` are the new training entry points; from
0.9 the [IVF-RaBitQ](index/ivf.md#training-centroids-in-c) and
[HNSW-RaBitQ](index/hnsw.md#training-centroids-in-c) pages describe `IvfIndex` and
`HnswIndex` instead, and the [full 0.9 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.9.0.md#c-changes) map the
0.8 classes to `IvfIndex`, `HnswIndex` and `SymqgIndex`. 0.10 no longer installs the 0.8
classes; see the [C++ migration guide](modular_migration.md#index-classes-no-longer-installed). C++ behavior changes: since 0.8.0, saving an index without stored points
throws `std::logic_error`; since 0.8.2, IVF and SymphonyQG searches pad `k` above
the point count instead of throwing, and `default_training_parameters` runs 10
iterations. See the [0.8.2 notes](releases/0.8.2.md#c-changes).

## From 0.8 to 0.9

0.9 gives the three index classes one name for each concept
([#232](https://github.com/VectorDB-NTU/RaBitQ-Library/issues/232)). Since 0.8.5 the
0.8 form in the first column raises a `DeprecationWarning` at your call site; 0.9
removes it. A removed name or call form then raises `AttributeError` or `TypeError`,
and a zero breadth or an out-of-range seed raises `ValueError`.

| 0.8 | Use instead | Works since |
| --- | --- | --- |
| `IvfIndex.max_elements`, `SymqgIndex.max_elements` | `num_stored_points` | Every 0.8 release. The two are equal in 0.8, except on an `IvfIndex` created in the 0.7 form before `build`. |
| `HnswIndex.max_elements` | `HnswIndex.capacity` | 0.8.5 |
| `HnswIndex.resize(n)` | `HnswIndex.reserve(n)`, which only grows the capacity; `resize` could also shrink it, which `HnswIndex.shrink_to_fit()` does from 0.10 | 0.8.5 |
| `IvfIndex.reserve(cluster_id, num_points)` | `IvfIndex.reserve_cluster(cluster_id, num_points)` | 0.8.5 |
| `IvfIndex(initializer=...)`, `index.initializer` | `IvfIndex(routing=...)`, `index.routing`, with the same values | 0.8.5 |
| `search(queries, k, ef=...)` on `HnswIndex` and `SymqgIndex` | `search(queries, k, ef_search=...)` | 0.8.5; passing the breadth by position works in every release |
| `search(queries, k, nprobe, high_accuracy, num_threads)`, `search(queries, k, ef, num_threads)` | `high_accuracy=` and `num_threads=` by keyword; only `nprobe` or `ef_search` stays positional | Every 0.8 release |
| `nprobe=0`, `ef=0` for the default | `None`, or omit the argument; 0.9 raises `ValueError` for 0, while `num_threads=0` keeps meaning every available CPU | 0.8.2 |
| `HnswIndex(seed=s)` with `s` above `2**32 - 1` | A seed in `[0, 2**32 - 1]`, the range of the other two classes | Every 0.8 release |

The k-means classes take the names of the index parameters
([#233](https://github.com/VectorDB-NTU/RaBitQ-Library/issues/233)), as keywords and as
attributes of `cp`:

| 0.8 | Use instead | Works since |
| --- | --- | --- |
| `QGKMeans(quantization_bits=0 \| 4 \| 8)` | `nbits=32 \| 4 \| 8`: 32, not 0, keeps raw vectors | 0.8.5 |
| `QGKMeans(graph_degree=...)` | `max_degree=...` | 0.8.5 |
| `QGKMeans(ef_build=...)` | `ef_construction=...` | 0.8.5 |
| `final_assignment=FinalAssignmentMode.Approximate \| .Exact`, also as `index.cp.final_assignment` on `IvfIndex` and `HnswIndex` | `final_assignment='approximate' \| 'exact'`; `'approximate'` also replaces the alias `FinalAssignmentMode.SymphonyQG` | 0.8.5 |
| `QGKMeansIterationStats`, `RaBitQKMeansIterationStats` | `KMeansIterationStats`, the one class both always were; since 0.8.5 it also reports that name | 0.8.5 |

Passing a `FinalAssignmentMode` member does not warn by itself; the warning comes where
one of the three old names is imported or read from `rabitqlib`, including through
`from rabitqlib import *`.

Until 0.9, `cp.final_assignment` still reads back as a `FinalAssignmentMode` member,
whose `.name` is `'Approximate'` or `'Exact'`; 0.9 returns `'approximate'` or
`'exact'`. Reading it does not warn. Code that reads it on both releases can
normalize the value:

```python
mode = cp.final_assignment
mode = mode if isinstance(mode, str) else mode.name.lower()
```

Code that must also run on releases before 0.8.5 needs a version check for the rows
marked 0.8.5; the other replacements work on every release named.

In C++, `QGKMeansParameters` takes the same three field renames in 0.9, without a
transition release, and `FinalAssignmentMode::SymphonyQG` and the two statistics
aliases are removed; see the [full 0.9 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.9.0.md#c-changes).

Four changes come without a warning in 0.9. `HnswIndex()` without `seed=` draws a seed,
as `IvfIndex` and `SymqgIndex` already do, instead of using 100: pass `seed=` (and
`num_threads=1` to `add`) if you rely on a reproducible build. `repr(index)` prints
`capacity=` for `HnswIndex` and `routing=` for `IvfIndex` where it prints `max_elements=`
and `initializer=`, and no longer prints `max_elements=` for `IvfIndex`. The metric
spelling `"innerproduct"` raises `ValueError` on the index classes and in
`rabitqlib.quant`: use `"ip"`, which every release accepts and the `metric` properties
return. And `cp.final_assignment` reads back as a string, as described above.

0.9 also changes behavior that no warning can announce:

- `search` and `add` return `int64` IDs, with `-1` instead of `2**32 - 1` for a missing
  result.
- `save` writes index format 2, which releases up to 0.8 cannot read, and `load`
  restores the seed of such a file. Files from earlier releases still load, without a
  recorded seed.
- An `IvfIndex` with HNSW routing stores the routing graph in the index file, so `save`
  no longer writes a `<file>.hnsw` sidecar. A sidecar left by an earlier save is not
  removed; the new file does not use it.
- `load` raises the new `rabitqlib.FormatError` for a truncated, corrupt, mismatched or
  unsupported file. It subclasses `RuntimeError`, which these errors raised before, and
  `ValueError`; `rabitqlib.quant.FormatError` is now the same class. A file that cannot
  be opened, or the missing sidecar of an earlier file, still raises a plain
  `RuntimeError`. The messages for damaged files change, so match the exception class
  rather than its text.
- The index classes are the extension's own classes, without Python wrappers. A wrong
  argument raises pybind11's `TypeError`, which lists the supported signatures, instead
  of messages such as `IvfIndex() got an unexpected keyword argument 'x'`, and
  `inspect.signature()` no longer works on their constructors and methods; `help()` and
  the type stubs describe them.
- A call with both an invalid argument and the wrong state may report the argument
  first, for example `ValueError` instead of `RuntimeError` for `nprobe=0` on an
  untrained index.

See the [full 0.9 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.9.0.md) for every change.

## From 0.9 to 0.10

0.10 removes and renames nothing in Python, so code that runs on 0.9 runs on 0.10, with
one exception: a new `quant.Rotator` with `method="fht"` or `"fht_kac"` raises
`ValueError` for a `padded_dim` above twice the largest power of two not above `dim`, for
example `Rotator(100, method="fht", padded_dim=256)`. Beyond that limit some coordinates
were never transformed. Rotators of that shape saved with `to_bytes()` still load with
`from_bytes`.

These changes come without an error:

- New indexes, `quant.Rotator` objects and k-means models use the FHT/block rotation, so
  the same seed builds a different index than in 0.9. 0.9 cannot read any new index that
  0.10 creates, nor `quant.Rotator` blobs and pickles that use FHT/block; rotators created
  with `method="fht_kac"` or `"matrix"` stay readable by 0.9. Files from earlier releases
  still load, and saving them in 0.10 keeps their rotation, so 0.9 can read those. Keep a
  copy written by 0.9 if you may downgrade; see
  [index file compatibility](index/usage.md#index-file-compatibility).
- `quant.Rotator(dim)` defaults to `method="fht_block"`; `"fht"` still means `"fht_kac"`.
  To recreate a 0.9 rotator from its seed, pass `method="fht_kac"`, or keep its
  `to_bytes()` blob, which records the method. Rotators whose `padded_dim` exceeds the
  limit above can only be restored from their `to_bytes()` blob.
- On the Linux ARM64 and macOS wheels, a seeded `Rotator(method="matrix")` may differ from
  0.9 in the last bits: the library now computes the matrix with its own compiler flags.
- HNSW-RaBitQ chooses each point's level from the seed and the point ID, so the same seed
  builds a different graph than in 0.9; with `num_threads=1` the graph is now the same
  whether or not the index is saved and loaded between `add` calls.
- SymphonyQG indexes with `metric="cosine"` or `"ip"` and the default `init` build better
  graphs on some data, and spherical `QGKMeans` assigns better. A saved graph keeps its
  results; rebuild it from the original vectors for the better graph.
- An IVF-RaBitQ search with Flat routing may return different neighbors when centroids
  tie exactly at the `nprobe` boundary: 0.10 probes the clusters with the smallest IDs.
- Messages change where they name the rotator, for example
  `Unsupported dimension for FhtBlockRotator` instead of
  `Unsupported dimension for FhtKacRotator`, and where `HnswIndex.save` fails while
  writing, which now reports the standard library's message. `QGKMeans.train` may report
  an invalid graph setting before an invalid input. Match the exception class rather than
  its text.

0.10 also adds `QGEMeans` and `QGEMeansParameters`, `HnswIndex.cluster_id_of` and
`HnswIndex.shrink_to_fit`, and the `rabitqlib.VectorIndex` protocol for type annotations;
`from rabitqlib import *` also imports `QGEMeans`, `QGEMeansParameters` and `VectorIndex`. See the
[full 0.10 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.10.0.md) for every change.

## From 0.10 to 0.11

0.11 removes and renames nothing in Python. Two changes can affect existing code:

- Sequences of IDs or indices that mix booleans with integers now raise `ValueError`, for
  example `remove([3, True])`. 0.10 read `True` as ID 1, so this call also removed point 1.
  The check covers `remove`, `cluster_ids` in `add`, and `indices` in `rabitqlib.quant`.
- An `IvfIndex` with `routing="hnsw"` can return different neighbors and lose recall when
  `nprobe` is below 384, without an error. The default `nprobe` is below 384 for fewer than
  6,136 clusters. This includes indexes that `routing="auto"` resolved to HNSW, from 60,000
  clusters, and indexes saved by earlier releases; check `index.routing`. Raise
  `nprobe` to compensate; the [0.11 notes](releases/0.11.0.md#ivf-rabitq-with-hnsw-routing)
  give measured values.

Index files work in both directions between 0.10 and 0.11; see
[index file compatibility](index/usage.md#index-file-compatibility). `repr()` of
`RaBitQKMeans`, `QGKMeans` and `QGEMeans` now shows their main settings, and wheels support
CPython 3.15. The IVF-SSD index of 0.11 is available only in C++.
