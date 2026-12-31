"""FHT-based indexes support large and padded dimensions across persistence."""

import numpy as np
import pytest
from rabitqlib import HnswIndex, IvfIndex, SymqgIndex


# Keep a padded dimension and the maximum across every index and metric.
@pytest.mark.parametrize("dim", [16385, 65536])
@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("kind", ["ivf", "hnsw", "qg"])
def test_large_dimension_round_trip(tmp_path, dim, metric, kind):
    count = 40
    data = np.random.default_rng(42).standard_normal((count, dim)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    if kind == "ivf":
        index = IvfIndex(dim, 1, nbits=4, metric=metric)
        search_args = {"nprobe": 1}
    elif kind == "hnsw":
        index = HnswIndex(
            dim,
            num_clusters=1,
            M=count,
            ef_construction=count,
            nbits=4,
            metric=metric,
            seed=42,
        )
        search_args = {"ef_search": count}
    else:
        index = SymqgIndex(
            dim, max_degree=32, ef_construction=count, nbits=4, metric=metric, seed=42
        )
        search_args = {"ef_search": count}

    # A seeded single-thread build is reproducible, so every self-query must succeed.
    if kind == "qg":
        index.add(data, num_threads=1)
    else:
        index.set_centroids(data.mean(axis=0, keepdims=True))
        index.add(data, cluster_ids=np.zeros(count, np.uint32), num_threads=1)
    queries = data[:3]
    ids, distances = index.search(queries, k=1, **search_args)
    np.testing.assert_array_equal(ids[:, 0], np.arange(3))
    assert np.isfinite(distances).all()

    path = tmp_path / "large.index"
    index.save(str(path))
    loaded = type(index).load(str(path))
    restored_ids, restored_distances = loaded.search(queries, k=1, **search_args)
    np.testing.assert_array_equal(restored_ids, ids)
    np.testing.assert_array_equal(restored_distances, distances)


@pytest.mark.parametrize("kind", ["ivf", "hnsw", "qg"])
def test_rejects_dimensions_above_fht_limit(kind):
    dim = 65537
    with pytest.raises(ValueError, match=r"^dim must be in \[64, 65536\], got 65537$"):
        if kind == "ivf":
            IvfIndex(dim, 1, nbits=4)
        elif kind == "hnsw":
            HnswIndex(dim, nbits=4)
        else:
            index = SymqgIndex(dim, max_degree=32, ef_construction=40, nbits=4)
            index.add(np.zeros((40, dim), dtype=np.float32), num_threads=1)
