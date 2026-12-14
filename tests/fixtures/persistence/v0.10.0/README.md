# Index fixtures from v0.10.0

These files were written by release **v0.10.0** using [generate.cpp](generate.cpp), built
from commit `21d006d` on the release branch, whose sources the `v0.10.0` tag contains.
[manifest.json](manifest.json) records the producer and SHA-256 hashes.
Keep these files unchanged; tests never regenerate them with the current writer.

They freeze the FHT/block rotator, rotator method 3 of
[index format 2](../../../../docs/formats.md#index-files-format-2), as its first release
wrote it into new indexes. Each file records the seed (42) and the writer version, and
together they use each metric, including cosine, and every section kind 0.10 writes for
every index type. `generate.cpp` writes them through `IvfIndex`, `HnswIndex` and
`SymqgIndex` with their default rotator. The [v0.9.0](../v0.9.0/README.md) set already
covers the FHT/Kac and matrix rotators in the same format.

| File | Bits | Metric | Notes |
| --- | --- | --- | --- |
| `ivf4_flat_l2` | 4 | L2 | Flat routing |
| `ivf7_flatrabitq_cosine` | 7 | cosine | FlatRaBitQ routing |
| `ivf32_hnsw_ip` | raw (`nbits=32`) | inner product | HNSW routing graph stored in the file |
| `hnsw1_l2` | 1 | L2 | M = 8, `ef_construction` 64 |
| `hnsw5_cosine` | 5 | cosine | As above |
| `hnsw9_ip` | 9 | inner product | As above |
| `qg32_ip` | raw (`nbits=32`) | inner product | Degree 32, PiPNN, `ef_construction` 64 |
| `qg4_cosine` | 4 | cosine | As above |
| `qg8_l2` | 8 | L2 | As above |

Every file uses the FHT/block rotator. The data, clusters, removals and searches are those
of the v0.9.0 set: 130 points in 65 original dimensions (96 padded), four clusters of 0,
1, 32 and 97 points, and points 0 and 32 removed from the IVF-RaBitQ and HNSW-RaBitQ
files. The cosine indexes get the centroids scaled to unit length, as their data is. The
`.expected` files hold reference results: IVF-RaBitQ probes every cluster, and the graph
indexes search with `ef_search` 64.

## Deliberate regeneration

Build the generator only against an isolated copy of the release:

```bash
mkdir -p build/fixtures/v0.10.0
git archive v0.10.0 | tar -x -C build/fixtures/v0.10.0
cmake -S tests/fixtures/persistence/v0.10.0 -B build/fixtures/v0.10.0-generator \
  -DRABITQ_HISTORICAL_SOURCE="$PWD/build/fixtures/v0.10.0" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/fixtures/v0.10.0-generator --target generate_fixtures
```

Run it with a new output directory and `OMP_NUM_THREADS=1`. Every index is seeded and
built with one thread, so two runs on the producer in the manifest write identical
bytes; another compiler or ISA may change the results. Each index and its `.expected`
file form a fixed pair. Record new hashes in the manifest before adopting them.
