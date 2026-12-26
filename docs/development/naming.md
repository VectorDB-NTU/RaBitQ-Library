# Naming conventions

Part of the [development reference](../development.md).

## Index variable names

Use the same name for the same role across IVF, HNSW and SymphonyQG. Choose the
role and unit first; similar-looking parameters can have different contracts.
These conventions apply to new internal variables and compatible renaming work.

| Concept | Preferred names |
| --- | --- |
| Dimensions and counts | `dim`, `padded_dim`, `num_points`, `num_queries`, `num_clusters` |
| Index state | `max_elements_`, `num_stored_points_`, `num_points()` |
| Identity and outputs | `internal_id`, `label`, `cluster_id`, `result_ids`, `distances` |
| Search | `candidate_set`, `search_pool`, `result_pool`, `ef_search`, `ef_construction`, `nprobe` |
| Storage | `*_offset_`; record/link byte sizes named after the stored object |
| Parallelism and encoding | `num_threads`, `num_workers`, `fast_quantization` |

### Names and units

**Dimensions**

`dim` is the original dimension at an index boundary; `padded_dim` is the rotated, padded
dimension. A lower-level helper's `dim` describes its own input shape.

**Counts**

`num_points` for an input batch or a builder's point set; `num_queries` and `num_clusters`
for those input counts. A partial encoding batch uses `batch_size`.

**Index state**

`max_elements_` for configured logical capacity; HNSW uses `num_stored_points_` for stored
records, including removals. IVF derives stored count from capacity once it is trained or
loaded. The public `num_points()` counts live records. QG has no removal and derives both
counts from capacity only after construction completes.

**Point identity**

`internal_id` for graph slots; `label` for a caller-visible HNSW label;
`cluster_id` for centroid routing. A point's HNSW label is its slot. Files from releases
up to 0.9 can store points in other slots, so `load` moves each point to the slot of its
label (`move_points_to_labels`) and rejects labels that are not a permutation of the slots.

**Search outputs**

`k` for requested result count, `result_ids` for ID-only output arrays, `distances` for
their scores. `results` may hold complete distance/ID records. The supported `*Index`
classes keep the Python name `ids` for search output and `remove` input.

**Search state**

`candidate_set` for indexing traversal candidates and `search_pool` for querying traversal
candidates, `result_pool` for retained results (HNSW retains `nearest_candidates` for query
results and `top_candidates` for construction/pruning candidates), `query_wrapper` for query
preprocessing objects, `visited` for visited state.

**Search windows**

`ef_search` for a per-call graph window, `kDefaultEfSearch` for HNSW's fixed fallback, and
`ef_construction` for graph-building search breadth. IVF's `nprobe` counts clusters and
remains distinct.

**Distances**

`query_centroid_ip` for a dot product, `residual_norm` for a residual norm,
`estimated_distances` for estimated score arrays, `lower_bounds` for pruning bounds, and
`dist_k` for the current result cutoff. Do not conflate squared L2 with L2 or an IP distance
with a dot product.

**Storage**

Name byte sizes after the stored object: HNSW's `level0_record_bytes_` is one complete
level-0 record; `upper_layer_links_bytes_` and `level0_links_bytes_` are one node's
adjacency-list sizes at the respective levels, including their headers. QG uses
`record_bytes_` for one complete record. Storage offsets use `*_offset_`: bytes are
implicit, so do not add a `_bytes` suffix. PiPNN scratch uses `points_buffer_size`,
`distances_buffer_size` and `worker_buffer_size`, with a declaration comment specifying
float-element counts.

**Threads and encoding**

`num_threads` for a requested limit, `num_workers` for the resolved worker count requested
from the runtime (OpenMP may use fewer threads), and `fast_quantization` for the fixed-scale
encoding option.

### Compatibility and algorithm-specific names

Keep short loop indices and conventional mathematical symbols where their role
is local and unambiguous. HNSW's `M` remains its algorithm-specific configuration;
its upper and base layers use `upper_layer_max_degree_` and
`base_layer_max_degree_`. QG's `max_degree_` is its fixed row degree, a multiple
of 32. These settings are not interchangeable.

Public names and Python keywords are compatibility contracts. For example, the Python
vocabulary `seed`, `train`, `obj`, `nsplit`, `final_obj` and `niter` retains its spelling. Since 0.9, Python
spells each concept one way on the index and k-means classes: `ef_search`,
`ef_construction`, `max_degree`, `nbits` (32 for raw storage), `routing` and `capacity`
(#232, #233). The C++ index classes and `QGKMeansParameters` use the same names; the index
classes also take `Id` (`int64_t`) IDs with `kNoId` for an empty result slot, and
`num_threads == 0` for every available CPU, capped by `OMP_NUM_THREADS`.
`QGKMeansParameters` and `SymqgIndex` convert `nbits == 32` to the 0 that `QGAssigner` and
QG take as `quantization_bits`. C++ parameter names may be clarified without changing types,
order or defaults. Keep declarations, definitions and comments in agreement; do not rename
methods or literals by textual substitution.

Storage-mode parameters also retain their contracts: IVF/HNSW use `nbits()`
with separate internal `ex_bits_`; IVF additionally accepts 32 for raw-vector
reranking. QG uses `quantization_bits()` with 0 for raw storage and 4/8 for packed
vectors; `SymqgIndex::nbits()` reports 32 for raw storage. Naming work does not change
these values, allocation sizes, numeric operations, serialized field order, or ownership.

## Numerical module variable names

Apply the same role-based naming to Core, FastScan, clustering and SIMD. Preserve
public and protected names, Python keywords, field order and numerical operations.

- Use `query_wrapper` for prepared query objects. Retain the existing `G_*`
  private correction-field names where they identify mathematical coefficients.
- Distinguish a scalar `estimated_distance` or `lower_bound` from batch outputs
  `estimated_distances` and `lower_bounds`. Keep `ip_x0_qr` where it identifies the
  mathematical intermediate used by refinement.
- Use `lookup_table` for FastScan table pointers and `accumulated_values` for
  integer accumulation outputs. Retain `lut` in compact local kernels where its
  role is clear.
- Clustering's private state uses `dim_`, `num_points_`, `num_clusters_`,
  `num_workers_` and `data_`. Keep public `d`, `k`, `num_threads` and the graph parameter
  names (`ef_search`, `graph_build_iterations` and, since 0.9, `max_degree`,
  `ef_construction` and `nbits`) compatible.
  Per-point centroid IDs are `assignments` (arrays) and `cluster_id` (scalars);
  `label` stays reserved for HNSW's caller-visible labels.
- FHT/Kac backend arguments use `rotated_data`, `padded_dim`, `trunc_dim` and
  `scale_factor` consistently across declarations, dispatch and implementations.
  FHT/block takes `stride` instead of `trunc_dim` and `scale_factor`.
  A lower-level kernel's `dim` still denotes that kernel's own input shape.

Keep short mathematical symbols, loop indices and SIMD register names when their
meaning is local and clear. Naming cleanup must not alter formulas, arithmetic
order, packed layouts, ISA selection or runtime behavior.

## Library-wide code conventions

These rules apply to new and changed code; the listed exceptions predate them.

- **Identifiers.** `.clang-tidy` checks the case of every identifier kind and lists
  the public spellings kept for compatibility; extend those lists only for retained
  public API. Naming findings fail the clang-tidy check like any other. Template
  parameters are PascalCase; `T` is the floating-point element type and `TP` the
  code or ID element type.
- **Linkage.** Follow [Implementation linkage](simd.md#implementation-linkage) for code
  compiled under several ISA flags, including public headers that ISA-flagged sources
  include. Other header functions are plain `inline`, and helpers used by one `.cpp`
  file go in an anonymous namespace.
- **Namespaces.** Internal code uses `<module>::detail` or an anonymous namespace.
  Existing public `*_impl` namespaces are compatibility names, not a pattern.
- **Errors.** New messages read `"<Component> <text>"` with the component `HNSW`,
  `IVF`, `IVF-SSD`, `QuantizedGraph`, `PiPNN`, `FastScan` or `FastScan high-accuracy`,
  no colon after it and no trailing period. Core keeps identifier-first messages. The
  supported `IvfIndex`, `HnswIndex` and `SymqgIndex` classes raise the messages Python
  shows, and `IvfSsdIndex` words its own the same way:
  most argument errors start with the lowercase parameter name and state errors with
  the class name. Some older index-file messages (for example `Invalid padded
  dimension in IVF index file`) are asserted by tests and keep their wording; changing
  a Python-visible message is a behavior change. Allocation failure throws
  `std::bad_alloc`.
- **Comments.** Use `//`; keep `/** */` for public API documentation blocks and state
  preconditions as sentences (`// Requires ...`).
- **Tests.** Name new suites `<Module><Area>Test` (`Hnsw`, `Ivf`, `Qg`, `FastScan`, ...)
  with PascalCase test names and no underscores. Older suites such as `ThreadCount`
  keep their names because CI filters select them. Test constants use `kDim`, `kCount`,
  `kNumQueries` and `kTopK`. Renaming a suite requires updating the GoogleTest filters
  in `.github/workflows/test.yaml` and `tests/CMakeLists.txt`.
