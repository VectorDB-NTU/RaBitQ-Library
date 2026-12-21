# Benchmark overview

Compare RaBitQ-Library 0.10.1 with Faiss, hnswlib, usearch and turbovec on one Intel
Xeon Platinum 8488C (AWS `c7i.metal-24xl`): [IVF indexes](ivf.md),
[graph indexes](graphs.md), and [k-means](kmeans.md). Every library is its latest
release on PyPI, measured on 2026-12-21.

## Key results

![GIST1M: queries per second and index size for IVF-RaBitQ, HNSW-RaBitQ, SymphonyQG and hnswlib](figures/homepage-gist1m.svg){ .chart }

On GIST1M, each bar is the fastest measured setting with Recall@10 >= 90%,
without interpolation. Bits are total bits per dimension, including the sign bit.
Actual recall and total storage differ; this is neither an exact-recall nor an
equal-memory comparison.

| Configuration | Measured Recall@10 | Queries / second | Index GiB | Selected search setting |
| --- | ---: | ---: | ---: | --- |
| IVF-RaBitQ · 5-bit | 93.47% | 984 | 0.60 | `nprobe=128` |
| HNSW-RaBitQ · 9-bit | 91.06% | 3,474 | 1.16 | `ef=256` |
| SymphonyQG · 8-bit | 94.86% | 5,115 | 4.84 | `ef=256` |
| hnswlib · float32 | 92.42% | 513 | 3.71 | `ef=256` |

QPS is the median of three timing passes with one search thread and one query per
call. It includes Python call overhead after warm-up and excludes loading. Index
size is serialized storage including sidecars, not resident or peak RAM. The figure
and this table are a static export: `reproduce.py` does not regenerate them, so
update both by hand after new runs.

Full curves, baselines, construction costs and other precisions:
[IVF indexes](ivf.md) · [graph indexes](graphs.md) · [k-means](kmeans.md).

## Reading the figures

Recall@10 is the mean fraction of exact top-10 neighbors returned. Each figure
groups methods with similar storage per dimension into panels that share the QPS
axis. Faint markers show all measured settings within the axis range; lines connect
each method's Pareto frontier. QPS uses a logarithmic axis. The recall axis starts
at 0.5, or lower so every method's best recall sits at least 0.1 inside the axis;
settings below the start are clipped, and the CSV contains every measured point.

## Reading the indexing tables

| Column | Meaning |
| --- | --- |
| Train | Training or centroid clustering time |
| Construct | Encoding and index construction after training |
| Total | Construction including setup and training, excluding saving |
| Save | Serialization time |
| Index GiB | Serialized files, including sidecars and retained raw vectors |

Times are seconds. Data preparation, ground-truth generation, and correctness
checks are outside construction timing.

## Datasets and ground truth

| Dataset | Base vectors | Dimensions | ANN metric | Queries |
| --- | ---: | ---: | --- | ---: |
| GIST1M | 1,000,000 | 960 | L2 | 1,000 |
| DBpedia / OpenAI-1536 | 999,000 | 1,536 | Inner product | 1,000 |

GIST1M uses the standard TexMex split and supplied L2 ground truth. OpenAI-1536
uses [SuperKMeans' dataset](https://github.com/cwida/SuperKMeans/blob/main/BENCHMARKING.md),
preserving its split, row order, and normalized float32 values. ANN ground truth
for OpenAI is computed by exhaustive inner-product search.

All methods share one fixed query set per dataset. Queries are used only for
evaluation. [K-means](kmeans.md) uses L2 for both datasets and computes separate
L2 ground truth for OpenAI.

## Hardware and software

| Setting | Value |
| --- | --- |
| Machine | AWS `c7i.metal-24xl` (bare metal), 188 GiB RAM, no other jobs |
| CPU | One Intel Xeon Platinum 8488C, 48 cores, 96 hardware threads, `performance` governor |
| Construction / clustering | 48 threads |
| Query throughput | 1 process, 1 search thread, 1 query per call |
| Platform | Ubuntu 24.04.5, x86-64, Linux 7.0.0-1021-aws |
| Python / NumPy | 3.13.18 / 2.5.2 |
| RaBitQ-Library | 0.10.1 |
| Baselines | Faiss 1.16.1 (`faiss-cpu`), hnswlib 0.8.0, usearch 2.26.6, turbovec 1.1.2 |

All libraries come from PyPI. hnswlib has no wheel, so pip compiles it, here with
GCC 14.2 and its default `-march=native`; the others are the published wheels.

## Construction and search settings

IVF uses 4,096 clusters. HNSW uses `M=16` and `efConstruction=200`;
SymphonyQG uses degree 32. Family pages list all method settings.

| Family | Search grid |
| --- | --- |
| IVF | `nprobe=1,2,4,8,16,32,64,128,256,512` |
| Faiss IVF with RFlat | Above × `k_factor=1,2,5,10,20` |
| Graph | `ef=16,32,64,128,256,512,1024` |
| turbovec | No search parameter |

Each setting searches all 1,000 queries at `k=10`, after warm-up. QPS is queries
divided by elapsed search time, including Python call overhead and excluding
index loading. Published QPS values are medians of three passes over the same saved
index.

One query per call is the protocol for every curve. usearch and turbovec run faster
per query in batches, so the family pages also give their single-threaded throughput
for one batch of 1,000 queries.

## Scope and limitations

- Each ANN method has one build per dataset, so construction times do not measure
  run-to-run variation. K-means times are medians of three fits.
- Over the 542 measured search settings, the three QPS passes differ by 2.8% in the
  median and by at most 7.2%. Recall is identical in all passes.
- The Faiss 1.16.1 wheel bundles OpenBLAS 0.3.15, which runs its SSE kernels on this
  CPU ([faiss#6136](https://github.com/facebookresearch/faiss/issues/6136)). This slows Faiss
  k-means and IVF training. With `OPENBLAS_CORETYPE=SkylakeX`, which selects the
  AVX-512 kernels, one more pass gave 4–24% higher QPS for Faiss OPQ-IVF PQfs and
  changed the other Faiss methods by at most 5%. The published values use the wheel
  as installed; the [k-means page](kmeans.md#faiss-with-intel-mkl) also gives Faiss
  times with Intel MKL.
- The committed CSVs support checking the displayed tables and plotted points. Raw
  records, logs and indexes are not published.
- Results on other CPUs, datasets and thread counts will differ. The experiments in
  the cited papers are separate measurements.

## Package installation

Use a Python 3.13 environment on Ubuntu x86-64, from a checkout of this repository:

```bash
sudo apt-get install build-essential numactl curl
python -m pip install -r benchmarks/requirements.txt -r docs/requirements.txt
```

`benchmarks/requirements.txt` pins the measured library versions. To measure another
RaBitQ-Library version, install it in the same environment afterwards and use a
separate output directory.

## Data and reproduction

Run from the repository root after installation. The runners target the recorded
hardware: the download, build and query stages run under
`numactl --cpunodebind=0 --membind=0`, ANN
construction uses 48 threads on socket 0, and the runners stop with an error when
the process spans more than one socket, the socket has fewer CPUs than threads,
or k-means does not see 48 physical cores and 96 logical CPUs. Other hosts
need script changes. Each run makes one timing pass; the published medians combine
three.

```bash
# Prepare data, run all benchmarks, and export results
python benchmarks/reproduce.py

# Prepare data only
python benchmarks/download_datasets.py

# Repeat only the library methods (leave baseline exports unchanged)
python benchmarks/reproduce.py --output-dir results/benchmarks-new-run \
  --methods rabitq-ivf-raw rabitq-ivf-1p4 rabitq-ivf-1p8 \
  rabitq-symqg-raw rabitq-symqg-4 rabitq-symqg-8 \
  rabitq-hnsw-1p4 rabitq-hnsw-1p8 qgkmeans qgemeans

# Selected results
python benchmarks/reproduce.py --benchmarks ivf --datasets gist1m
python benchmarks/reproduce.py --datasets dbpedia --methods qgkmeans
```

Downloads preserve the published splits and check file sizes and vector shapes. GIST and
OpenAI need about 26 GB for downloads and prepared data; indexes and temporary
workspace require additional space.

| Content | Default location |
| --- | --- |
| Download cache | `data/benchmark-downloads/` |
| GIST vectors and ground truth | `data/gist/` |
| OpenAI vectors and ANN ground truth | `data/dbpedia/` |
| ANN build records / query records | `results/benchmarks/ann/<dataset>/` / `results/benchmarks/ann/sweeps/<dataset>/` |
| Saved indexes | `results/benchmarks/ann/indexes/` |
| K-means records, centroids, assignments | `results/benchmarks/kmeans/<dataset>/` |
| Logs | `results/benchmarks/ann/logs/`, `results/benchmarks/kmeans/logs/` |
| Tables / CSVs and SVGs / website | `docs/docs/benchmarks/` / `docs/docs/benchmarks/figures/` / `docs/site/` |

Existing results are skipped. Use a fresh `--output-dir` to repeat measurements;
this changes raw result and log paths, while documentation exports retain the
paths above. Partial exports preserve unselected results; figure subtitles name
the CPU recorded by the selected records, and retained rows are not rechecked.

Use `--stage build`, `--stage query`, or `--stage export` for one stage. Querying
reuses saved indexes; export runs no experiments. `--dry-run` previews commands;
`--help` lists methods. Both datasets are selected by default.

`data/` and `results/` are ignored by Git. The downloader accepts `--datasets`,
`--data-dir`, and `--cache-dir`; runners expect the default data paths.

[Query CSV](figures/qps-recall-points.csv) · [Indexing CSV](figures/indexing.csv) ·
[K-means CSV](figures/kmeans.csv)
