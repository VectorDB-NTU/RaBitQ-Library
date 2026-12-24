# How zvec integrates RaBitQ-Library

Zvec uses RaBitQ-Library for rotation, quantization, and distance estimation
inside its IVF-RaBitQ and HNSW-RaBitQ implementations. Zvec manages storage, search traversal,
filtering, and result collection. This is a component integration: zvec links
core/FastScan functionality while keeping its own index implementations.

Checked on December 21, 2026 against zvec main at commit
[`b74dea87b186`](https://github.com/alibaba/zvec/tree/b74dea87b18694a8c1a2037c444b99f9dedcac86),
which uses RaBitQ-Library 0.10.1. This identifies the inspected source, not a released
zvec package version: zvec 0.9.0 predates the upgrade.

## Where the components fit

| Index | How it uses RaBitQ-Library |
| --- | --- |
| **IVF-RaBitQ** | The [reformer][ivf-reformer] quantizes vectors in batches and prepares query lookup tables. The [search code][ivf-entity] uses FastScan estimates and extra-bit refinement for selected candidates. |
| **HNSW-RaBitQ** | The [reformer][hnsw-reformer] quantizes individual vectors. The [query algorithm][hnsw-query] uses core per-vector estimators during graph traversal; it does not use the IVF-RaBitQ FastScan batch-scoring path. |

The inspected reformers serialize centroids, padded dimensions, and rotator
state, then restore them when loading. Their query preprocessing uses the stored
padded dimension and rotation. Preserving this state is a key integration
contract; this source walkthrough is not a complete persistence audit.

## A maintained integration

Zvec follows upstream releases instead of keeping its own copy of the algorithms:

- [PR #814](https://github.com/alibaba/zvec/pull/814), merged on October 19, 2026, moved
  from 0.3.8 to 0.7.0. It replaced custom SIMD source lists and a local lookup-table reuse
  patch with upstream component targets and `SplitBatchQuery::reset`.
- [PR #1018](https://github.com/alibaba/zvec/pull/1018), merged on December 21, 2026, moved
  from 0.7.0 to 0.10.1. Outside the build files and tests it changed one source file, to
  return an error for non-finite IVF-RaBitQ queries, which the library rejects since 0.8.0.

When `RABITQ_SUPPORTED` is enabled, the [dependency configuration][dependency]
links `rabitqlib::fastscan`, which also links core,
and disables RaBitQ's standalone indexes, Python bindings, OpenMP, and native
tuning. The [IVF-RaBitQ query preparation][ivf-reformer] passes lookup-table buffers owned by
its query state to `SplitBatchQuery::reset`. This permits reuse when that state
is reused; it does not imply that every search is allocation-free.

These upgrades illustrate a practical benefit of the component split: zvec can consume
upstream quantization and scoring implementations while retaining control of its indexes
and threading. For the 0.10.1 upgrade, the PR description reports that rotators and encoded
records created by either version gave byte-identical results in the other, on one AVX-512
machine, and that zvec's RaBitQ tests passed. It did not compare complete zvec index files
or search speed. Those checks were not rerun for this walkthrough; it is not evidence of
production deployment scale or a measured speedup.

## Platform and API boundaries

At this snapshot, zvec's [build gate][platform] enables RaBitQ for these 64-bit targets:

| Architecture | Systems |
| --- | --- |
| x86-64 | Linux, macOS, and Windows with MSVC, if the compiler can build every AVX2 and AVX-512 variant |
| ARM64 | Linux, macOS, Android and iOS |

Other targets, such as Windows ARM64, use stub implementations. This is zvec's support; see
[Installation](../installation.md#requirements) for the platforms of the Python wheels.

The code uses the advanced encoder, query, estimator, and record-layout headers.
It does not use the stable `rabitqlib::quant::v1` API. The interfaces zvec uses now
are listed, with their compatibility terms, in the
[provisional advanced API](../rabitq/advanced_api.md). Zvec also [patches][dependency] a
build-tree copy of the private `rotator_avx512.cpp` to share its own AVX-512 rotation, so
that patch may need rebasing on each upgrade. The recommendation below is
an entry point for new integrations, not a description of zvec's API usage.

## Use this pattern in your own engine

For maintainer checks against future library versions, see the
[downstream compatibility procedure](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/development/performance.md#downstream-compatibility-validation).

For a new per-vector integration, start with the
[stable core API v1](../rabitq/core_api.md#minimal-example). For FastScan or existing
record layouts like those used here, consult the advanced
[quantizer](../rabitq/quantizer.md) and [estimator](../rabitq/estimator.md) references.
For a complete standalone index, see the [quick start](../quick_start.md) or
the [txtai integration](txtai.md).

[ivf-reformer]: https://github.com/alibaba/zvec/blob/b74dea87b18694a8c1a2037c444b99f9dedcac86/src/core/algorithm/ivf_rabitq/ivf_rabitq_reformer.cc
[ivf-entity]: https://github.com/alibaba/zvec/blob/b74dea87b18694a8c1a2037c444b99f9dedcac86/src/core/algorithm/ivf_rabitq/ivf_rabitq_entity.cc
[hnsw-reformer]: https://github.com/alibaba/zvec/blob/b74dea87b18694a8c1a2037c444b99f9dedcac86/src/core/algorithm/hnsw_rabitq/rabitq_reformer.cc
[hnsw-query]: https://github.com/alibaba/zvec/blob/b74dea87b18694a8c1a2037c444b99f9dedcac86/src/core/algorithm/hnsw_rabitq/hnsw_rabitq_query_algorithm.cc
[dependency]: https://github.com/alibaba/zvec/blob/b74dea87b18694a8c1a2037c444b99f9dedcac86/thirdparty/RaBitQ-Library/CMakeLists.txt

[platform]: https://github.com/alibaba/zvec/blob/b74dea87b18694a8c1a2037c444b99f9dedcac86/CMakeLists.txt
