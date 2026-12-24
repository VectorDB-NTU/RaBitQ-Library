# Quantization, packing and distances

Rules for codes, record layouts, padded dimensions and metrics.
Part of the [development reference](../development.md).

## Change quantization or packing

Preserve the [rotation/padding](#rotation-and-padded-dimensions) and
[distance conventions](#distance-conventions). For shared layout, packing, factor or
distance-semantic changes, audit every producer, backend and consumer sharing the
contract. For a local implementation fix, identify its affected paths from the map
below and check those paths; broaden the audit if the shared contract changes.

- `core/encoder.hpp` and `core/detail/rabitq_impl.hpp`, with their compiled parts in
  `src/core/encoder.cpp`, `src/core/rabitq_impl.cpp` and `src/core/rabitq_impl_codes.cpp`;
- the frozen `faster_config` scales in `src/core/fast_scale_table.{hpp,cpp}`; never regenerate
  them or change their values;
- `core/data_layout.hpp` and `core/pack_excode.hpp` (`src/core/pack_excode.cpp`);
- SIMD pack, inner-product, and FastScan kernels;
- query-side factors in `core/query.hpp` (`src/core/query.cpp`) and `fastscan/query.hpp`;
- estimators in `core/estimator.hpp` and `fastscan/estimator.hpp`;
- IVF-RaBitQ, HNSW-RaBitQ, SymphonyQG, and IVF-SSD consumers;
- C++ tests for factor finiteness, reconstruction, sign convention, pack/unpack, and estimates.

Estimator and scan changes must also preserve [removal semantics](indexes.md#removal-markers-and-search),
even when no file format changes.

### Layout invariants

- `BatchDataMap`, `ExDataMap`, `BinDataMap`, and their const variants define raw-buffer sizes and
  offsets. Do not duplicate those calculations. Audit all producers and consumers when changing
  offsets, alignment, factor order, or code packing.
- Index format 2 writes these in-memory record layouts to the file as they are
  ([record layouts](../formats.md#record-layouts)), so a change to a stored layout, offset, factor
  order or code packing is also a file-format change: follow [Change persistence](indexes.md#change-persistence),
  and keep the frozen fixtures in `tests/fixtures/persistence/` loading.
- Downstream engines store these records and read the packed codes and the standard lookup table
  with their own kernels. Describe a change to anything listed under
  [data layouts and numerical semantics](../docs/rabitq/advanced_api.md#data-layouts-and-numerical-semantics)
  in the release notes even when no signature changes, with migration steps where stored data
  or a caller's own kernels are affected.
- FastScan batches contain 32 vectors, including physical storage for tail batches. Distinguish
  logical point count from batch capacity.
- Retain explicit zero-residual sign-convention tests and factor-finiteness, reconstruction,
  pack/unpack, and estimation coverage. Test both `METRIC_L2` and `METRIC_IP` where supported.

### IVF and HNSW bit widths

IVF/HNSW quantized total bits are one sign bit plus `ex_bits`, with totals 1 through 9.
IVF also accepts `nbits == 32`: one-bit filtering plus owned original float32 vectors
in place of extra-bit codes.

### Search defaults

IVF search defaults to HACC for 4–9 bits and standard FastScan for 1–3 bits or raw storage.

### SymphonyQG storage

SymphonyQG supports raw storage (`quantization_bits == 0` in `QuantizedGraph`, `nbits == 32` in
`SymqgIndex` and Python) and quantized storage at 4 or 8 bits.

## Rotation and padded dimensions

Indexes quantize and search in the rotated, padded domain. FHT rotation, RaBitQKMeans, QGKMeans,
SymphonyQG, IVF (all bit widths), and HNSW pad to multiples of 32; IVF-SSD pads to multiples
of 64, which its in-memory dimensions (`mem_dim`) also are. Packed extra-bit
and sign codes retain the historical full 64-coordinate blocks and compact final
32-coordinate tails. Binary query planes round their scratch storage up to
whole uint64_t words; 32-coordinate padding keeps HNSW record strides PID-aligned. Callers
provide vectors in the original `dim`, while internal code and quantization buffers
generally use `padded_dim`. A buffer allocated for `dim` must never receive `padded_dim` values.
Centroids, data, and queries compared by the same estimator must be in the same domain.

What the library knows about each `RotatorType` (its blob method ID and name, the
dimensions it accepts, its padding, the size of its saved state and how to create it)
lives in one table, `kRotatorTraits` in the private `src/core/rotator_traits.hpp`, with
the rotator blob layout. The rotators, `choose_rotator`, `make_rotator_for_loading`,
`supported_dim`, both blob codecs (`src/core/blob.cpp` and, through a relative include,
`python_bindings/quant_bindings.cpp`) and the index readers look types up there. Which
types a format or index accepts (FHT only in HNSW; no FHT/block in the layouts before index
format 2) stays with that format. A new type gets a row and an ordinal at the end of
`RotatorType`, whose values are frozen. `Rotator` cannot be implemented outside the library:
its constructors are private, so a derived class cannot be constructed, and the rotators
are `final`. `RotatorTestAccess`, a friend of `Rotator`, is reserved for the tests.

Rotator state is part of persisted index state. Loading an index must restore the exact rotation
used at construction; generating a new random rotator produces silently incorrect distances.
Honor stored padded dimensions instead of recomputing them from current defaults. Index format 2
and IVF `RABQIDX1` v1 and v2 files explicitly store this field; preserve it. Only legacy unversioned
quantized IVF files and old raw v1 files omit it and infer historical 64-dimension padding.
Unreleased pad16 files whose stored dimension is not divisible by 32 are rejected.

## Distance conventions

The library supports `METRIC_L2` and `METRIC_IP`. Some internal helpers represent inner-product
distance as `1 - dot_product`, and estimator correction terms differ between metrics.
`METRIC_COSINE` exists only at the ANN index boundary: an index holds its metric as an
`index_detail::StoredMetric` (`src/index/common/stored_metric.hpp`), whose
`kernel()` is `METRIC_IP` for cosine and whose `metric()` is what callers see. It converts to
neither implicitly, so every use names `kernel()` or `metric()` where it picks one. The index normalizes
inputs where they enter (`src/index/common/cosine.hpp`) and records the metric in its file. Files before
format 2 store the kernel metric only; readers keep it with `StoredMetric::from_kernel`, which
leaves an invalid value for the existing checks to reject.
The normalization arithmetic and which centroids are normalized are part of the file format
([Metrics](../formats.md#metrics)); keep `cosine.hpp` and the `given` path of `set_centroids`
consistent with it.
Quantizers, FastScan, clustering, the IVF initializers and IVF-SSD reject it. Do not reuse
an L2 norm/correction formula for IP merely because both paths compile. Test ordering and returned
distance semantics separately.
