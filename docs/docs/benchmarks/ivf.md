# IVF-RaBitQ benchmark

Measured with **RaBitQ-Library 0.10.1 on 2026-12-21**; every baseline is the latest
PyPI release on that date, on the same machine. See the
[hardware and versions](bench.md#hardware-and-software) and
[limitations](bench.md#scope-and-limitations).

Settings and results for eight configurations. See the [overview](bench.md) for
hardware, datasets, and measurement definitions.

## Reading the results

Each figure groups methods with similar storage per dimension into panels;
method names are defined under [index configurations](#index-configurations).
Curves use one search thread and one query per call over all 1,000 queries.
Indexes are built with 48 threads and reused for the query sweeps.
See [figure definitions](bench.md#reading-the-figures) and
[indexing metrics](bench.md#reading-the-indexing-tables).

Faiss training and construction times use the PyPI wheel, whose OpenBLAS runs SSE
kernels on this CPU. Do not read them as the best Faiss can do; see the
[limitations](bench.md#scope-and-limitations).

## GIST1M

![GIST1M ivf QPS–recall trade-off](figures/ivf-gist1m-qps-recall.svg){ .chart }

### Indexing time and size

<!-- indexing:gist1m:start -->
| Method | Train s | Construct s | Total s | Save s | Index GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| IVF-RaBitQ raw | 2.87 | 4.35 | 7.22 | 1.05 | 3.73 |
| IVF-RaBitQ 1+4 | 2.85 | 3.78 | 6.63 | 0.20 | 0.60 |
| IVF-RaBitQ 1+8 | 2.80 | 6.48 | 9.28 | 0.35 | 1.05 |
| Faiss IVF RaBitQfs raw + RFlat | 97.46 | 11.55 | 109.01 | 1.15 | 3.73 |
| Faiss IVF RaBitQfs 1+4 | 97.80 | 16.17 | 113.97 | 0.20 | 0.68 |
| Faiss IVF RaBitQfs 1+8 | 98.19 | 34.60 | 132.79 | 0.35 | 1.19 |
| Faiss IVF PQfs + RFlat | 81.53 | 10.65 | 92.19 | 1.14 | 3.84 |
| Faiss OPQ-IVF PQfs + RFlat | 304.00 | 28.96 | 332.97 | 1.18 | 3.84 |
<!-- indexing:gist1m:end -->

## DBpedia

![DBpedia ivf QPS–recall trade-off](figures/ivf-dbpedia-qps-recall.svg){ .chart }

### Indexing time and size

<!-- indexing:dbpedia:start -->
| Method | Train s | Construct s | Total s | Save s | Index GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| IVF-RaBitQ raw | 3.93 | 6.20 | 10.13 | 1.66 | 5.95 |
| IVF-RaBitQ 1+4 | 3.95 | 6.11 | 10.06 | 0.30 | 0.95 |
| IVF-RaBitQ 1+8 | 3.94 | 11.48 | 15.42 | 0.49 | 1.67 |
| Faiss IVF RaBitQfs raw + RFlat | 189.70 | 22.42 | 212.12 | 1.81 | 6.02 |
| Faiss IVF RaBitQfs 1+4 | 191.44 | 30.91 | 222.35 | 0.38 | 1.33 |
| Faiss IVF RaBitQfs 1+8 | 188.55 | 68.28 | 256.83 | 0.66 | 2.34 |
| Faiss IVF PQfs + RFlat | 127.01 | 17.58 | 144.59 | 1.83 | 6.13 |
| Faiss OPQ-IVF PQfs + RFlat | 1161.52 | 36.61 | 1198.13 | 1.84 | 6.14 |
<!-- indexing:dbpedia:end -->

## Index configurations

Every IVF index uses **4,096 clusters**. `d` is the dataset dimension and
`m=d/2` for PQ: 480 on GIST1M and 768 on DBpedia. PQ subquantizers
use four bits. IVF-RaBitQ builds as the library does by default: `IvfIndex.train`
(QGKMeans above 2,000 clusters, up to 10 iterations on at most 256 sampled points
per centroid, seed 42, spherical training for DBpedia's inner-product metric), then
`add`, which assigns every vector to its nearest centroid, so assignment counts as
construction. Faiss uses its factory training defaults (10 iterations, at most 256
points per centroid). Training is reported separately and included in total
construction time.

| Method | Construction specification | Search parameters |
| --- | --- | --- |
| IVF-RaBitQ raw | `IvfIndex(nbits=32)`; one-bit filter with original float32 vectors | `nprobe` |
| IVF-RaBitQ 1+4 | `IvfIndex(nbits=5)` | `nprobe` |
| IVF-RaBitQ 1+8 | `IvfIndex(nbits=9)` | `nprobe` |
| Faiss IVF RaBitQfs raw + RFlat | `HRd,IVF4096,RaBitQfs1,RFlat` | `nprobe`, `k_factor` |
| Faiss IVF RaBitQfs 1+4 | `HRd,IVF4096,RaBitQfs5` | `nprobe` |
| Faiss IVF RaBitQfs 1+8 | `HRd,IVF4096,RaBitQfs9` | `nprobe` |
| Faiss IVF PQfs + RFlat | `IVF4096,PQ{m}x4fs,RFlat` | `nprobe`, `k_factor` |
| Faiss OPQ-IVF PQfs + RFlat | `OPQ{m},IVF4096,PQ{m}x4fs,RFlat` | `nprobe`, `k_factor` |

`1+4` and `1+8` denote one sign bit plus four or eight extra bits.
`nbits=32` retains raw float32 vectors in RaBitQ-Library; `RFlat` retains them
for Faiss reranking. Index size and QPS include retained vectors and reranking.

The search grid is `nprobe=1,2,4,8,16,32,64,128,256,512`, crossed with
`k_factor=1,2,5,10,20` for the `RFlat` methods. Quantized IVF-RaBitQ uses its
default HACC search mode for total bit widths 5 and 9.

## Flat-scan baseline: turbovec

[turbovec](https://github.com/RyanCodrai/turbovec) scans the codes of every vector,
without clusters or a graph. It supports inner product only, so it runs on DBpedia,
with its default settings and one search thread:

| Method | Recall@10 | QPS, one query per call | QPS, batch of 1,000 | Index GiB |
| --- | ---: | ---: | ---: | ---: |
| turbovec 2-bit | 90.27% | 68 | 268 | 0.36 |
| turbovec 4-bit | 97.08% | 68 | 266 | 0.72 |

For comparison, IVF-RaBitQ 1+4 (0.95 GiB) reaches 91.48% at 813 QPS (`nprobe=64`) and
IVF-RaBitQ 1+8 (1.67 GiB) reaches 97.57% at 399 QPS (`nprobe=256`), one query per call.

## Download measurements

[QPS–recall CSV](figures/qps-recall-points.csv) · [Indexing CSV](figures/indexing.csv)
