---
title: RaBitQ Library
hide:
  - toc
---

<div class="hero" markdown>

![RaBitQ Library logo](assets/logo.svg){ .hero-logo }

<p class="eyebrow">Official library for C++ and Python</p>

# Vector search<br>with quantization. { #compact-vector-search-with-rabitq }

<p class="hero-description">Use IVF-RaBitQ, HNSW-RaBitQ and SymphonyQG directly from
Python or <span class="nowrap">C++</span>, or link the quantization components into
your own <span class="nowrap">C++</span> search engine.</p>

<div class="hero-actions" id="start-here" markdown>

[Python quick start](quick_start.md){ .md-button .md-button--primary }
[C++ integration](cpp_integration.md){ .md-button }

</div>

```bash
python -m pip install "rabitqlib>=0.10.1"
```

[Installation and supported platforms](installation.md) ·
[How RaBitQ works](rabitq/rabitq.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VectorDB-NTU/RaBitQ-Library/blob/main/sample/python/semantic_search.ipynb)
Search text embeddings in a notebook, from sentences to results, or read the
[text embeddings guide](text_embeddings.md).

</div>

## Choose your index

All four indexes support L2 and inner-product search, with save/load support.
IVF-RaBitQ, HNSW-RaBitQ and SymphonyQG also support cosine search. For data that does not
fit in memory, use IVF-SSD (C++ on Linux only).
Start with IVF-RaBitQ for the complete introductory example, then compare on your own data.

<div class="feature-grid" markdown>

<div class="feature-card" markdown>

### [IVF-RaBitQ](index/ivf.md)

Search selected clusters of compressed vectors. Tune the bit width and number
of clusters probed to balance storage, recall, and query time.

**Updates:** append and remove vectors.

**GIST1M, 5-bit:** 984 QPS at 93.5% Recall@10; 0.60 GiB index.

</div>

<div class="feature-card" markdown>

### [HNSW-RaBitQ](index/hnsw.md)

Traverse a graph over compressed vectors. Graph links add storage; tune the
search window and graph degree alongside the code precision.

**Updates:** append and remove vectors.

**GIST1M, 9-bit:** 3,474 QPS at 91.1% Recall@10; 1.16 GiB index.

</div>

<div class="feature-card" markdown>

### [SymphonyQG](index/qg.md)

Build a graph directly from vectors, without a separate clustering step.
Combine batched neighbor scoring with raw or 4/8-bit vector storage.

**Updates:** rebuild to change the dataset.

**GIST1M, 8-bit:** 5,115 QPS at 94.9% Recall@10; 4.84 GiB index.

</div>

<div class="feature-card" markdown>

### [IVF-SSD](index/ivf_ssd.md)

Scan a prefix of each one-bit code in memory to prune candidates. Rerank the
remaining ones with the rest of each multi-bit code or raw vectors from SSD.

**Updates:** rebuild to change the dataset.

</div>

</div>

For input shapes, distance conventions, memory estimates, and threading, see
[shared index contracts](index/usage.md). IVF-SSD has
[its own contracts](index/ivf_ssd.md#usage-contracts).

## Build on the library

- **Bring your own storage:** use the [stable C++ core API](rabitq/core_api.md)
  to encode vectors and estimate distances in caller-owned buffers. RaBitQ encodes
  vectors with 1–9 bits per dimension, and its distance estimates have a theoretical
  error bound. Add [FastScan](cpp_integration.md#fastscan-integration) for batch scoring.
- **Train clusters:** use [RaBitQKMeans, QGKMeans or QGEMeans](clustering.md) to prepare
  centroids and assignments for IVF-RaBitQ or HNSW-RaBitQ.

## Compare measured performance

The GIST1M numbers above are the fastest measured setting with Recall@10 ≥ 90%,
using one search thread and one query per call with RaBitQ-Library 0.10.1 on an Intel
Xeon Platinum 8488C; index size is serialized storage. On the same machine, hnswlib
reaches 513 QPS at 92.4% with a 3.71 GiB float32 index. See the
[benchmark results](benchmarks/bench.md#key-results) for datasets, baselines, settings,
and limitations. Evaluate recall and query time
on your own dataset when choosing an index.

## Built with RaBitQ-Library

- [txtai](integrations/txtai.md) uses the Python IVF-RaBitQ and HNSW-RaBitQ indexes as an
  embedding-search backend. See how to select the backend and its search settings.
- [zvec](integrations/zvec.md) uses core quantization in its IVF-RaBitQ and
  HNSW-RaBitQ implementations, with FastScan batch scoring in IVF-RaBitQ. See the
  integration walkthrough for storage, scoring, and platform boundaries.

## Explore further

- [Algorithm overview](rabitq/rabitq.md) for the rotation, encoding, and scoring workflow.
- [RaBitQ Library 0.10.1 release notes](releases/0.10.1.md) for the latest changes and upgrade guidance.
- [Papers and citations](papers.md) for the original RaBitQ method, its multi-bit extension, SymphonyQG, and RaBitQ-SSD.
