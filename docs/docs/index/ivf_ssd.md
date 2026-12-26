# IVF-SSD

Use `IvfSsdIndex` when quantized codes or raw vectors exceed available RAM. It
implements [RaBitQ-SSD](https://arxiv.org/abs/2610.02652): a prefix of each one-bit
code stays in memory (by default, all of it) to estimate distances and prune
candidates. The remaining candidates are reranked with the rest of their multi-bit
codes or with their raw vectors, read from SSD.

## Installation

IVF-SSD is available in C++. It requires Linux, libaio and a file system that
supports `O_DIRECT`, such as ext4 or XFS.

Install `libaio-dev` (`libaio-devel` on Fedora and RHEL),
[get the source](../installation.md#get-the-source) and build the library with
`RABITQ_BUILD_IVF_SSD=ON`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRABITQ_BUILD_IVF_SSD=ON
cmake --build build --parallel
```

Then link [`rabitqlib::ivf_ssd`](../cpp_integration.md#choose-a-component). This
component links libaio, which is licensed under LGPL-2.1-or-later.

## Minimal workflow

Add your vectors, then call `save` before searching. The first `add` trains the
index unless you call `train` or `set_centroids` first. IDs start at 0 and
follow insertion order. A saved or loaded index is read-only.

Here `data` and `queries` are row-major `std::vector<float>` buffers of dimension
`dim`.

```cpp
#include <vector>
#include <rabitqlib/index/ivf_ssd_index.hpp>

rabitqlib::IvfSsdIndex index(dim, 1024);
index.add(data.data(), data.size() / dim);
index.save("ivf_ssd.index");

const size_t num_queries = queries.size() / dim;
std::vector<rabitqlib::Id> ids(num_queries * 10);
std::vector<float> distances(num_queries * 10);
rabitqlib::IvfSsdSearchOptions options;
options.nprobe = 64;
index.search(
    queries.data(), num_queries, 10, ids.data(), distances.data(), options
);
```

See the complete [indexing](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/sample/cpp/ivf_ssd_indexing.cpp)
and [querying](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/sample/cpp/ivf_ssd_querying.cpp)
examples.

## Choosing parameters

| Parameter | How to choose |
| --- | --- |
| `num_clusters` | Defaults to one cluster per 1,024 points in a single `add`. Set it explicitly to train separately or add points in batches. |
| `nbits` | Start with 9. Use 2–8 to save SSD space at a possible cost in recall, or 32 to rerank with the original vectors. |
| `mem_dim` | Number of rotated dimensions whose one-bit codes stay in memory. The default keeps them all. Each point uses about `mem_dim / 8 + 16` bytes of RAM. A smaller multiple of 64 saves RAM but can increase I/O and lower recall. |
| `routing` | How a query selects clusters. Start with the default `ivf_ssd::Routing::IRQ`, a two-level IVF-RaBitQ index over the centroids. Use `Routing::Flat` to scan all centroids or `Routing::HNSW` to [search their graph](ivf.md#centroid-routing). |
| `nprobe` | By default, a query scans about `num_clusters / 16` clusters. Increase `nprobe` for higher recall at the cost of longer queries. |
| `drain_alpha` | Lowering this value (0–1, default 0.4) can reduce both SSD reads and recall. |

Pass `num_clusters` to the constructor. Set `nbits`, `mem_dim` and `routing` in
`IvfSsdOptions`, and `nprobe` and `drain_alpha` in `IvfSsdSearchOptions`. For all
options, see `rabitqlib/index/ivf_ssd_index.hpp`.

## Memory budget

By default, `add` keeps points in RAM until `save`. To stage them on disk, set
`memory_budget_bytes` and point `scratch_dir` at an existing directory with room
for about one extra copy of the index. Train on a random sample, then add all
points in batches. Training samples at most `256 * num_clusters` rows by default.

```cpp
rabitqlib::IvfSsdOptions options;
options.memory_budget_bytes = size_t{32} << 30;
options.scratch_dir = "/data/scratch";
rabitqlib::IvfSsdIndex index(dim, 65536, options);
index.train(sample.data(), sample.size() / dim);
for (const std::vector<float>& batch : batches) {
    index.add(batch.data(), batch.size() / dim);
}
index.save("/data/ivf_ssd.index");
```

The budget covers the in-memory index and working buffers for `add` and `save`.
Allow extra memory for training and input batches.

`save` deletes the staged points as it writes the index. If it fails midway, the
index stays trained but loses all added points. Add them again before the next `save`.

## Querying

Search returns the smallest distances first. It uses squared L2 by default
or `1 - dot` when `IvfSsdOptions::metric` is `METRIC_IP`. For cosine similarity,
normalize data and queries and use `METRIC_IP`. Distances are estimates for 2–9
bits and exact for 32.

Each search thread reserves `queue_depth` (16 by default) events of the system-wide
limit `fs.aio-max-nr`. The index keeps the largest reservation of each thread for
later searches. If a search reports that the limit is reached, destroy indexes you no
longer need or raise the limit; lowering `queue_depth` does not release events.

Read completion order can affect results. Measure recall with the thread count
you plan to use (`num_threads` is 1 by default) and track SSD pages per query.

```cpp
std::vector<rabitqlib::IvfSsdSearchStats> stats(num_queries);
index.search(
    queries.data(), num_queries, 10, ids.data(), distances.data(), options, stats.data()
);
// stats[i].read_pages is the number of 4 KiB pages read for query i.
```

## Persistence

`save("ivf_ssd.index")` writes `ivf_ssd.index` and `ivf_ssd.index.ssd`. Keep
the files together.

Save to a new name instead of overwriting an index you still need. Existing files
are replaced one after the other, and a process killed in between leaves a pair that
no longer loads. If the `.ssd` path is a symbolic link, the file behind it is
rewritten in place, and an index that has it open returns wrong results without an
error.

Reopen the index with `IvfSsdIndex::load("ivf_ssd.index")`. Set
`IvfSsdLoadOptions::routing` to try another routing method without rebuilding the
index.

## Usage contracts

Use one data type per index, float32 or uint8. Queries, centroids and data
passed to `train` use float32. Before `save`, `num_stored_points` counts added
points while `num_points` is zero.

Searches can run concurrently. Building and saving require exclusive access. The
shared [input limits](usage.md#input-requirements),
[thread counts and errors](usage.md#shared-index-class-contract) and
[file path rules](usage.md#threading-and-file-paths) also apply.
