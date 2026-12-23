# Search text embeddings

Go from a list of texts to a saved index, then choose the index, `nbits` and search
settings by measuring recall on your own queries. This guide uses Python and
**0.10.1**.

To run the same workflow now on a public dataset, open the notebook, which needs no GPU:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VectorDB-NTU/RaBitQ-Library/blob/main/sample/python/semantic_search.ipynb)

## Embed the texts

```bash
python -m pip install "rabitqlib>=0.10.1" "sentence-transformers>=5"
```

Here `texts` is the list of strings to search, and `test_queries` is a list of
questions that represent your real searches. A few hundred are enough to compare settings.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dimensions
embeddings = model.encode_document(texts)
query_embeddings = model.encode_query(test_queries)
```

Some models expect a different prompt for queries than for documents.
`encode_query` and `encode_document` apply the prompts that the model defines, and
work with models that define none.

Embeddings from another library or an API work the same way: pass arrays of shape
`(count, dim)`, with one row per text and at least 64 dimensions.

## Build and save an index

```python
from rabitqlib import HnswIndex

index = HnswIndex(embeddings.shape[1], nbits=7, metric="cosine")
index.add(embeddings)
index.save("texts.index")
```

- **Metric.** `metric="cosine"` scales documents and queries to unit length for you, and
  the saved file remembers it. Use `metric="ip"` only if the model's documentation asks
  for the dot product of unnormalized embeddings. For embeddings that already have unit
  length, both give the same ranking.
- **IDs.** Vectors are numbered in the order you add them, so ID `i` is `texts[i]`. The
  file holds the index but not the texts: store them yourself, in the same order or
  keyed by ID.
- **Model.** Queries must come from the model that embedded the texts. Changing the
  model means embedding everything again and building a new index.

## Search

```python
index = HnswIndex.load("texts.index")
ids, distances = index.search(query_embeddings, k=5)

for text_id, distance in zip(ids[0], distances[0]):
    if text_id != -1:  # -1 marks a missing result
        print(f"{1 - distance:.3f}  {texts[text_id]}")
```

Results are ordered from best to worst. With `metric="cosine"`, `1 - distance` is the
cosine similarity, estimated from the quantized codes.

## Measure recall on your queries

Recall@10 is the share of the true 10 nearest texts that the index returns. Compute the
true neighbors once with an exact search over the original embeddings, then compare
search settings:

```python
from time import perf_counter

import numpy as np


def normalize(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


k = 10
similarities = normalize(query_embeddings) @ normalize(embeddings).T
exact_ids = np.argsort(-similarities, axis=1)[:, :k]


def evaluate(index, **settings):
    start = perf_counter()
    # One query per call, as when users search one at a time.
    found = [index.search(query[None], k, **settings)[0][0] for query in query_embeddings]
    milliseconds = 1000 * (perf_counter() - start) / len(query_embeddings)
    recall = np.mean([np.intersect1d(a, b).size / k for a, b in zip(found, exact_ids)])
    print(f"{settings}  Recall@{k} {recall:.3f}  {milliseconds:.3f} ms per query")


for ef_search in (32, 64, 128, 256, 512):
    evaluate(index, ef_search=ef_search)
```

Choose the smallest `ef_search` that reaches the recall you need. The default is
`max(k, 64)`. The exact search holds one similarity per query and text in memory; with
millions of texts, process the queries in smaller batches.

This recall compares the index with exact search over the same embeddings. It does not
tell you whether the model finds the right texts; that needs queries with known answers.

## Choose `nbits`

`nbits` is the number of bits stored per dimension. It sets the size of the index, and
an upper limit on recall that a wider search cannot raise. The table shows that limit:
Recall@10 when IVF-RaBitQ searches every cluster, so that almost all of the loss comes
from quantization.

| `nbits` | MiniLM, 384 dimensions | Nomic, 768 dimensions | OpenAI, 1,536 dimensions |
| ---: | ---: | ---: | ---: |
| 1 | 67.7% | 80.3% | 83.6% |
| 2 | 83.6% | 89.8% | 91.6% |
| 3 | 90.7% | 94.0% | 95.2% |
| 4 | 94.9% | 96.6% | 97.1% |
| 5 | 97.1% | 97.9% | 98.3% |
| 6 | 98.4% | 98.9% | 99.1% |
| 7 | 99.0% | 99.4% | 99.5% |
| 8 | 99.5% | 99.5% | 99.7% |
| 9 | 99.8% | 99.8% | 99.8% |

HNSW-RaBitQ encodes vectors relative to fewer centroids and came out slightly lower on the
OpenAI embeddings: 97.6% with 5 bits and 99.4% with 9 bits, at `ef_search=1024`.

The default of 7 bits is a good start. Use 5 bits when memory matters more, and 9 bits
when you need the last percent. Fewer bits cost more recall when the embeddings have
fewer dimensions, so be careful below 5 bits with a 384-dimensional model.

??? note "How this was measured"

    RaBitQ-Library 0.10.1, `IvfIndex` with 4,096 clusters, `metric="cosine"`, `seed=42`
    and `nprobe=4096`, on 1,000 queries per dataset with exact ground truth. The
    datasets are Yahoo Answers with all-MiniLM-L6-v2 (677,305 vectors) and arXiv with
    nomic-embed-text-v1.5 (1,344,643 vectors), both from
    [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe), and
    [DBpedia with OpenAI embeddings](benchmarks/bench.md#datasets-and-ground-truth)
    (999,000 vectors).

## Choose the index

All three indexes have the same `add`, `search`, `save` and `load` calls.

| Index | Choose it when | Adding and removing texts |
| --- | --- | --- |
| [HNSW-RaBitQ](index/hnsw.md) | You want fast searches from a small index. A good first choice. | Yes |
| [IVF-RaBitQ](index/ivf.md) | You need the smallest index or the shortest build, and slower searches are acceptable. | Yes |
| [SymphonyQG](index/qg.md) | Search speed matters most, you have the memory, and the texts rarely change. | No, rebuild the index |

These are the fastest measured settings with Recall@10 of at least 95% on 999,000 OpenAI
embeddings of DBpedia texts, with 1,536 dimensions:

| Index | `nbits` | Search setting | Recall@10 | Queries / second | Index GiB | Build seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| HNSW-RaBitQ | 5 | `ef_search=128` | 95.9% | 5,438 | 1.05 | 99 |
| IVF-RaBitQ | 9 | `nprobe=128` | 95.4% | 612 | 1.67 | 15 |
| IVF-RaBitQ | 5 | `nprobe=256` | 96.4% | 396 | 0.95 | 10 |
| SymphonyQG | 8 | `ef_search=64` | 95.4% | 12,615 | 7.51 | 33 |
| hnswlib, for reference | float32 | `ef=64` | 95.1% | 1,243 | 5.85 | 99 |

Searches use one thread and one query per call; builds use 48 threads. See the
[benchmarks](benchmarks/bench.md) for the hardware, other settings and limitations. Your
data and machine will give different numbers.

For a few thousand texts, the exact search above may already be fast enough, and you may
not need an index.

### Use IVF-RaBitQ instead

IVF-RaBitQ groups the vectors into clusters and searches the `nprobe` clusters nearest to
the query. About `4 * sqrt(n)` clusters is a reasonable start for `n` texts:

```python
from rabitqlib import IvfIndex

num_clusters = round(4 * len(texts) ** 0.5)
ivf = IvfIndex(embeddings.shape[1], num_clusters, nbits=7, metric="cosine")
ivf.add(embeddings)

for nprobe in (8, 16, 32, 64, 128):
    evaluate(ivf, nprobe=nprobe)
```

## Estimate the size

Approximate GiB per million vectors, with the default `M=16` for HNSW-RaBitQ:

| Dimensions | float32 vectors | IVF-RaBitQ<br>5 / 7 / 9 bits | HNSW-RaBitQ<br>5 / 7 / 9 bits |
| ---: | ---: | ---: | ---: |
| 384 | 1.43 | 0.25 / 0.34 / 0.42 | 0.37 / 0.46 / 0.55 |
| 768 | 2.86 | 0.47 / 0.65 / 0.83 | 0.60 / 0.77 / 0.95 |
| 1,024 | 3.81 | 0.62 / 0.86 / 1.10 | 0.75 / 0.98 / 1.22 |
| 1,536 | 5.72 | 0.92 / 1.27 / 1.63 | 1.04 / 1.40 / 1.76 |
| 3,072 | 11.44 | 1.81 / 2.53 / 3.24 | 1.94 / 2.65 / 3.37 |

They follow the [storage formulas](index/usage.md#estimate-storage). IVF-RaBitQ also stores
its centroids and some padding: the 5- to 9-bit indexes measured above were 2–6% larger
than this. Building needs the float32 vectors in memory as well.

## Improve recall

1. Raise `ef_search` or `nprobe` until recall stops improving.
2. If it stops too low, raise `nbits` and build the index again.
3. If you need still more, retrieve extra candidates, such as `k=50`, and rank them again
   with the original embeddings or a reranking model. `IvfIndex(..., nbits=32)` keeps the
   float32 vectors and does the first of these for you, at the cost of their storage.

## Next steps

- [HNSW-RaBitQ](index/hnsw.md#updating-an-index) and [IVF-RaBitQ](index/ivf.md#updating-an-index):
  add and remove texts later.
- [Shared contracts](index/usage.md): input limits, threads, and which releases can read a
  saved file.
- [txtai](integrations/txtai.md): use these indexes from an embeddings database instead of
  managing texts and IDs yourself.
