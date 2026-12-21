# Graph benchmark

Measured with **RaBitQ-Library 0.10.1 on 2026-12-21**; every baseline is the latest
PyPI release on that date, on the same machine. See the
[hardware and versions](bench.md#hardware-and-software) and
[limitations](bench.md#scope-and-limitations).

Settings and results for ten configurations. See the [overview](bench.md) for
hardware, datasets, and measurement definitions.

## Reading the results

Each figure groups methods with similar storage per dimension into panels;
method names are defined under [index configurations](#index-configurations).
Curves use one search thread and one query per call over all 1,000 queries.
Indexes are built with 48 threads and reused for the query sweeps.
See [figure definitions](bench.md#reading-the-figures) and
[indexing metrics](bench.md#reading-the-indexing-tables).

## GIST1M

![GIST1M graphs QPS–recall trade-off](figures/graphs-gist1m-qps-recall.svg){ .chart }

### Indexing time and size

<!-- indexing:gist1m:start -->
| Method | Train s | Construct s | Total s | Save s | Index GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| SymphonyQG raw | 0.00 | 23.01 | 23.01 | 2.39 | 7.51 |
| SymphonyQG 4-bit | 0.00 | 21.28 | 21.28 | 1.33 | 4.39 |
| SymphonyQG 8-bit | 0.00 | 22.27 | 22.27 | 1.47 | 4.84 |
| HNSW-RaBitQ 1+4 | 1.41 | 55.91 | 57.32 | 0.22 | 0.72 |
| HNSW-RaBitQ 1+8 | 1.43 | 57.29 | 58.72 | 0.35 | 1.16 |
| Faiss HNSW Flat | 0.00 | 58.96 | 58.97 | 1.11 | 3.71 |
| Faiss HNSW SQ4 | 1.01 | 30.59 | 31.60 | 0.17 | 0.58 |
| Faiss HNSW SQ8 | 1.00 | 30.55 | 31.55 | 0.31 | 1.03 |
| hnswlib | 0.00 | 57.70 | 57.72 | 1.11 | 3.71 |
| usearch | 0.00 | 72.29 | 72.31 | 1.87 | 3.71 |
<!-- indexing:gist1m:end -->

## DBpedia

![DBpedia graphs QPS–recall trade-off](figures/graphs-dbpedia-qps-recall.svg){ .chart }

### Indexing time and size

<!-- indexing:dbpedia:start -->
| Method | Train s | Construct s | Total s | Save s | Index GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| SymphonyQG raw | 0.00 | 32.63 | 32.63 | 3.76 | 11.79 |
| SymphonyQG 4-bit | 0.00 | 32.21 | 32.21 | 2.01 | 6.80 |
| SymphonyQG 8-bit | 0.00 | 32.67 | 32.67 | 5.07 | 7.51 |
| HNSW-RaBitQ 1+4 | 1.63 | 97.06 | 98.69 | 0.32 | 1.05 |
| HNSW-RaBitQ 1+8 | 1.61 | 98.64 | 100.26 | 0.53 | 1.76 |
| Faiss HNSW Flat | 0.00 | 117.16 | 117.16 | 1.74 | 5.85 |
| Faiss HNSW SQ4 | 1.45 | 57.36 | 58.82 | 0.25 | 0.85 |
| Faiss HNSW SQ8 | 1.37 | 51.30 | 52.67 | 0.47 | 1.56 |
| hnswlib | 0.00 | 99.04 | 99.06 | 1.74 | 5.85 |
| usearch | 0.00 | 107.81 | 107.82 | 2.92 | 5.85 |
<!-- indexing:dbpedia:end -->

## Index configurations

SymphonyQG uses maximum degree 32, `ef_construction=200`, `init="pipnn"`, and one
refinement iteration. All HNSW implementations use `M=16` and
`efConstruction=200`, giving a base-layer degree bound of 32.

| Method | Stored representation | Additional construction settings |
| --- | --- | --- |
| SymphonyQG raw | `nbits=32`, raw vectors | Degree 32, PIPNN initialization |
| SymphonyQG 4-bit | `nbits=4` | Degree 32, PIPNN initialization |
| SymphonyQG 8-bit | `nbits=8` | Degree 32, PIPNN initialization |
| HNSW-RaBitQ 1+4 | `nbits=5` | `M=16`, seed 42, 16 residual centroids |
| HNSW-RaBitQ 1+8 | `nbits=9` | `M=16`, seed 42, 16 residual centroids |
| Faiss HNSW Flat | `HNSW16` | Float32 vectors |
| Faiss HNSW SQ4 | `HNSW16_SQ4` | Four-bit scalar quantization |
| Faiss HNSW SQ8 | `HNSW16_SQ8` | Eight-bit scalar quantization |
| hnswlib | Float32 vectors | `M=16`, seed 42 |
| usearch | Float32 vectors (`dtype="f32"`) | `connectivity=16`, `expansion_add=200` |

HNSW-RaBitQ trains 16 centroids with RaBitQKMeans (up to 10 iterations, seed 42,
exact final assignment, spherical training for DBpedia's inner-product metric).
Training is reported separately and included in total construction time.
SymphonyQG 4/8-bit and HNSW-RaBitQ 1+4/1+8 use different encodings; serialized
sizes include their full storage costs.

All graph methods sweep `ef=16,32,64,128,256,512,1024` (Faiss calls this
`efSearch`, usearch `expansion_search`).

The curves call each library with one query at a time. In one single-threaded batch
of 1,000 queries, usearch is up to 10% faster at `ef=16` and less than 1% faster from
`ef=256`.

## Download measurements

[QPS–recall CSV](figures/qps-recall-points.csv) · [Indexing CSV](figures/indexing.csv)
