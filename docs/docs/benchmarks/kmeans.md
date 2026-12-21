# K-means benchmark

Measured with **RaBitQ-Library 0.10.1 on 2026-12-21**; every baseline is the latest
PyPI release on that date, on the same machine. See the
[hardware and versions](bench.md#hardware-and-software) and
[limitations](bench.md#scope-and-limitations).

Compare **QGKMeans** and **QGEMeans** with **Faiss K-means** using their Python APIs.
Metrics are total time, WCSS, and recall@10 with 1% of clusters probed. Times are
medians of three fits.

## Results

### GIST1M

<!-- kmeans:gist1m:start -->
| Method | Total time (s) | WCSS | Recall@10 (40 probes) | Iterations |
| --- | ---: | ---: | ---: | ---: |
| QGKMeans | 8.24 | 1034833.76 | 0.817300 | 25 |
| Faiss K-means | 210.10 | 1034631.03 | 0.814300 | 25 |
| QGEMeans | 7.01 | 1027956.98 | 0.826700 | 8 |
<!-- kmeans:gist1m:end -->

### DBpedia

<!-- kmeans:dbpedia:start -->
| Method | Total time (s) | WCSS | Recall@10 (40 probes) | Iterations |
| --- | ---: | ---: | ---: | ---: |
| QGKMeans | 12.17 | 620211.693 | 0.893500 | 25 |
| Faiss K-means | 333.59 | 620742.022 | 0.894900 | 25 |
| QGEMeans | 10.73 | 615884.072 | 0.906900 | 8 |
<!-- kmeans:dbpedia:end -->

[Download measurements (CSV)](figures/kmeans.csv)

### Faiss with Intel MKL

The Faiss rows above use the PyPI wheel. Its OpenBLAS 0.3.15 runs SSE kernels on this
CPU ([faiss#6136](https://github.com/facebookresearch/faiss/issues/6136)), which makes k-means
several times slower. Faiss 1.16.1 built from source with Intel MKL 2020.4 (GCC 14.2,
GNU OpenMP), with the same settings and threads:

| Dataset | Three fits (s) | WCSS | Recall@10 (40 probes) |
| --- | ---: | ---: | ---: |
| GIST1M | 42.8, 55.3, 60.2 | 1034624.88 | 0.815700 |
| DBpedia | 91.7, 66.8, 86.3 | 620737.534 | 0.894700 |

The cause of this spread is unknown; the three fits of every method in the tables
above differ by at most 2.1%. Against the fastest MKL fit, QGEMeans takes about one
sixth of the time and QGKMeans about one fifth.

## Settings

| Setting | Value |
| --- | --- |
| Threads | 48; methods run sequentially in separate processes |
| Clustering | Flat L2, 4,096 clusters |
| Training | All float32 base vectors; no input subsampling or prequantization; nonhierarchical training |
| Iterations | At most 25; 8 for QGEMeans, its default |
| Final assignment | Exact nearest centroid after the last update |
| Seed / fits | 42 / three fits per method and dataset |
| Queries | One fixed set of 1,000 per dataset; never used for training or stopping |

Both [datasets](bench.md#datasets-and-ground-truth) use the full base set and
1,000 queries. GIST uses supplied L2 ground truth; OpenAI uses exhaustive L2
search. Centroids are not normalized.

| Method | Additional settings |
| --- | --- |
| `rabitqlib.QGKMeans` | raw centroid storage (`nbits=32`), degree 32, `ef_construction=240`, `ef_search=16`, one graph refinement, `early_stop_threshold=0`, exact final assignment |
| `faiss.Kmeans` | CPU, `nredo=1`, `max_points_per_centroid=N`, `spherical=False`, `early_stop_threshold=0`; exact final `index.search(x, 1)` |
| `rabitqlib.QGEMeans` | library defaults, including the batch size, except exact final assignment |

`N` is the full base count. These input settings do not disable internal
quantization, such as QGKMeans' one-bit neighbor codes. Methods retain their own training assignment algorithms
and initializers; the same seed does not guarantee identical starting centroids.

## Metrics

- **Time:** training plus exact final assignment, including initialization and
  internal transformations. QGKMeans and QGEMeans include assignment inside `train()`;
  Faiss reports separate components in the CSV. Loading, evaluation, and saving are
  excluded.
- **WCSS:** sum of squared L2 distances to final assigned centroids, recomputed
  with float64 accumulation. Lower is better.
- **Recall@10:** fraction of exact top-10 neighbors in the nearest
  `floor(clusters × 1%)` clusters, averaged over queries: 40 probes for both
  datasets, following SuperKMeans.
  This is the recall available from exact scanning of those lists.

Exact assignments are checked on 128 base vectors using float64 distances,
outside timing.

## Reproduction

Follow the [installation instructions](bench.md#package-installation), then run:

```bash
python benchmarks/reproduce.py --benchmarks kmeans
```

Results, centroids, and assignments are saved in `results/benchmarks/kmeans/`.
Use `--datasets gist1m` or `--methods qgkmeans` for a subset, and a fresh
`--output-dir` to repeat measurements. See the [reproduction options](bench.md#data-and-reproduction).

Protocol references: SuperKMeans' [benchmark guide](https://github.com/cwida/SuperKMeans/blob/main/BENCHMARKING.md)
and [recall evaluator](https://github.com/cwida/SuperKMeans/blob/main/benchmarks/bench_utils.h).
