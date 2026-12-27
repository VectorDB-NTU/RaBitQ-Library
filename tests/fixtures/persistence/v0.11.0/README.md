# IVF-SSD fixtures from v0.11.0

These files were written by release **v0.11.0** using [generate.cpp](generate.cpp), built
from commit `56c551a` on the release branch, whose sources the `v0.11.0` tag contains.
[manifest.json](manifest.json) records the producer and SHA-256 hashes.
Keep these files unchanged; tests never regenerate them with the current writer.

They freeze the [IVF-SSD files](../../../../docs/formats.md#ivf-ssd-files) of index
format 2 as their first release wrote them: a main file `<name>.index` and its companion
`<name>.index.ssd`. The other index types did not change their files in 0.11; the
[v0.10.0](../v0.10.0/README.md) set covers them.

| File | Bits | Metric | Routing | In-memory dimensions |
| --- | --- | --- | --- | --- |
| `ssd2_flat_ip` | 2 | inner product | Flat | 128, all |
| `ssd5_hnsw_ip` | 5 | inner product | HNSW | 64 |
| `ssd9_irq_l2` | 9 | L2 | IRQ, 2 inner clusters | 64 |
| `ssd32_hnsw_l2` | raw float32 (`nbits=32`) | L2 | HNSW | 64 |
| `ssd32_uint8_irq_ip` | raw uint8 (`nbits=32`) | inner product | IRQ, 2 inner clusters | 64 |

Every index holds 130 points in 100 original dimensions (128 padded), in four clusters of
0, 1, 32 and 97 points, with the FHT/block rotator and seed 42. Three queries lie near the
centroids of the three clusters that hold points.

The order in which reads complete can change which points an ordinary search prunes. The
`.expected` files therefore record a search that probes every cluster and returns every
point, so that nothing is pruned. The test,
`tests/unit/rabitqlib/index/ivf_ssd/frozen_files_test.cpp`, compares the distance of each
point rather than the exact order, checks the routing by probing one cluster, and checks
the pruning bounds with a short result list. It reads copies in the test temporary
directory, because loading needs a file system that supports `O_DIRECT`.

## Deliberate regeneration

Build the generator on Linux, with libaio, only against an isolated copy of the release:

```bash
mkdir -p build/fixtures/v0.11.0
git archive v0.11.0 | tar -x -C build/fixtures/v0.11.0
cmake -S tests/fixtures/persistence/v0.11.0 -B build/fixtures/v0.11.0-generator \
  -DRABITQ_HISTORICAL_SOURCE="$PWD/build/fixtures/v0.11.0" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/fixtures/v0.11.0-generator --target generate_fixtures
```

Run it with a new output directory, on a file system that supports `O_DIRECT`, and
`OMP_NUM_THREADS=1`. Two runs on the producer in the manifest write identical bytes;
another compiler or SIMD level may change them: with AVX2 kernels the index files differ. Each index, its companion and its
`.expected` file belong together. Record new hashes in the manifest before adopting them.
