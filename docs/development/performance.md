# Performance and release validation

Rules for performance changes, and the checks of downstream projects before a release.
Part of the [development reference](../development.md).

## Performance and compatibility

- Use fixed-width integer types for new serialized values and persisted index data;
  existing `size_t` fields change only with a format version bump.
- Preserve existing public headers, aliases, and index formats unless a change
  is explicitly documented as breaking.
- Add backend-independent tests when introducing or changing SIMD kernels.
- Keep scalar, NEON, AVX2, and AVX-512 implementations behaviorally equivalent.
- Benchmark allocations or algorithm changes in search and quantization hot
  paths, and substantiate performance claims with benchmarks. Run correctness
  tests first and include commands, dataset, CPU, compiler, ISA, thread count,
  latency/throughput, and quality results in the pull request. Correctness fixes
  may omit benchmarks with a documented justification; do not make unmeasured
  performance claims.
- Preserve estimated-distance semantics. Before comparing recall, state the
  metric, workload, and acceptable recall tolerance, using repeated baseline
  measurements where relevant. Keep inputs, seeds, and search parameters fixed.
  Evaluate distance-estimate numerical error separately with justified numerical
  tolerances; deterministic SIMD backends need not produce bitwise-identical
  floating-point results. Report observed differences. Agree on intentional
  speed–quality tradeoffs before implementation; measurement tolerance does not
  authorize a quality reduction.
- Avoid unrelated refactoring or formatting in performance-sensitive changes.

## Downstream compatibility validation

Before a release, check the real downstream integrations on Linux x86-64.
Pin each downstream to a tag or commit and verify it uses the candidate library.
These checks are currently manual and are not enforced by release CI.

| Downstream | Minimum checks |
| --- | --- |
| [txtai](../docs/integrations/txtai.md) | Through its `rabitq` adapter (0.9 needs txtai 9.15.0 or later): IVF/HNSW build, query and save/load; IVF append/delete. |
| [zvec](../docs/integrations/zvec.md) | Build its RaBitQ components with candidate core/FastScan; exercise IVF/HNSW build, query and save/load. Recheck the interfaces it uses against the [provisional advanced API](../docs/rabitq/advanced_api.md) and note changes in the release notes. |

Use small, fixed inputs to check IDs, score conventions, recall against exact
search, and save/load consistency. Set quality thresholds and numerical tolerances
before running, and compare with the previous supported library version.
For updates, check that added vectors are retrievable and deleted IDs stay absent
after save/load. Follow the operations supported by the pinned downstream adapter.

Record library/downstream revisions, platform, commands, results and untested scope
in the release PR or issue. Investigate failures and clearly identify skipped checks.
See [release preparation](../maintaining.md#publishing-a-release).
