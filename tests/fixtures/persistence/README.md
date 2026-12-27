# Historical persistence fixtures

These files were written by release **v0.5.2**, commit
`d929e30dbb7ded52db1830736a2356fbc7dba99a`, using [generate.cpp](generate.cpp).
Tests load committed bytes; they do not generate indexes with the current writer.
[manifest.json](manifest.json) records the producer and SHA-256 hashes of every
index and its reference search results. Keep existing fixtures unchanged when
adding a new format or release.

The twelve cases cover L2 and inner product for:

- IVF-RaBitQ four-bit legacy files without a header, and raw-vector IVF-RaBitQ v1 files;
- HNSW-RaBitQ four-bit files, including persisted removal of point 0;
- SymphonyQG legacy raw files and versioned four/eight-bit files.

IVF-RaBitQ also persists removal of point 0. Each file contains 33 points in 65 original
dimensions and the historical **128-dimensional padded domain**. This differs
from current construction's 96 dimensions and detects accidental regeneration
of rotation or padding on load. The `.expected` files hold the point count,
dimension, query count, k, original queries, and ordered ID/distance pairs from
the historical implementation.

Tests require identical result IDs and allow distance error of
`2e-4 * max(1, abs(reference))` in C++, or `rtol=atol=2e-4` in Python, to account
for compiler and SIMD reductions. The native formats contain `size_t`: these
fixtures target the supported little-endian, 64-bit platforms, not a portable
interchange format for arbitrary architectures. Python also tests synthetic IVF-RaBitQ
v1 headers around the frozen historical payload, unknown versions, and invalid
padding. That header test is distinct from release-produced fixtures.

The small IVF-RaBitQ fixtures use Flat centroid routing. The [v0.8.3](v0.8.3/README.md)
set adds the last layouts before index format 2: IVF-RaBitQ with Flat RaBitQ and HNSW
routing (with its `.hnsw` sidecar), HNSW-RaBitQ at 1, 5 and 9 bits, and SymphonyQG raw,
4- and 8-bit with FHT/Kac and matrix rotation. Historical auto-selected HNSW routing at 20,000 clusters is
not represented by fixtures; Python tests cover it with headers built around the
v0.8.3 layout.
The [v0.9.0](v0.9.0/README.md) set freezes index format 2 as its first release wrote it,
for every index type and metric, including cosine, and every section kind 0.9 writes.
The [v0.10.0](v0.10.0/README.md) set freezes the FHT/block rotator, which 0.10 writes into
new indexes, in the same cases without the matrix rotator.
The [v0.11.0](v0.11.0/README.md) set freezes the IVF-SSD files, a main file and its `.ssd`
companion, as their first release wrote them.
The [v0.7.2](v0.7.2/README.md) file is an HNSW-RaBitQ index saved before training,
which the C++ API of releases before 0.8 could write and later releases refuse to.
The [pre-ivf-per-cluster-storage](pre-ivf-per-cluster-storage/README.md) set, written by a
`main` commit rather than a release, freezes the IVF-RaBitQ layout from before per-cluster
storage, with empty, single-point, full-batch and partial-batch clusters.

## Deliberate regeneration

Use an isolated copy of the pinned release. Do not point this build at the
current source tree. For example, from the repository root:

```bash
mkdir -p build/fixtures/v0.5.2
git archive v0.5.2 | tar -x -C build/fixtures/v0.5.2
cmake -S tests/fixtures/persistence -B build/fixtures/generator \
  -DRABITQ_HISTORICAL_SOURCE="$PWD/build/fixtures/v0.5.2" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/fixtures/generator --config Release --parallel 2
```

Run the resulting `generate_fixtures` executable with a **new output directory**.
On Windows it is under `build/fixtures/generator/Release/`. Review the new
artifacts and record their hashes and compiler/ISA in a separate manifest before
adopting them. Some historical constructors seed rotation from `random_device`,
so rebuilding does not promise byte-identical files; each committed index and its
reference results form a fixed pair. `.gitattributes` prevents newline conversion
from changing fixture hashes on Windows.

### Generators for 0.10 and later

From 0.10 the classes that write matrix-rotator files, `ivf::IVF` and
`symqg::QuantizedGraph` with `QGBuilder`, are private to the library: the pinned release
has no `include/rabitqlib/index/ivf/ivf.hpp` or `include/rabitqlib/index/symqg/qg.hpp`. A
generator for such a release adds the release's own private headers to its include path,
in its `CMakeLists.txt`:

```cmake
target_include_directories(generate_fixtures PRIVATE "${RABITQ_HISTORICAL_SOURCE}/src/index")
```

and includes `ivf.hpp`, `qg.hpp` and `qg_builder.hpp` by those names. `rabitqlib::index`
is a static library, so the generator links these classes like the supported ones.
From 0.11 these headers are grouped by index, as `src/index/ivf/ivf.hpp`,
`src/index/symqg/symqg.hpp` and `src/index/symqg/symqg_builder.hpp`.
Generators for earlier releases keep their installed include paths.
