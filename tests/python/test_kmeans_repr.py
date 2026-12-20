"""One-line summaries of the k-means classes, read from cp at call time."""

import numpy as np
import pytest
from conftest import DIM
from rabitqlib import QGEMeans, QGKMeans, RaBitQKMeans

K = 33

# (class, extra keyword arguments, expected summary). QGEMeans has no spherical option.
CASES = [
    pytest.param(
        RaBitQKMeans,
        {},
        "RaBitQKMeans(d={d}, k={k}, niter={niter}, spherical={spherical}, seed={seed})",
        id="rabitqkmeans",
    ),
    pytest.param(
        QGKMeans,
        {
            "min_points_per_centroid": 1,
            "ef_construction": K,
            "ef_search": K,
            "graph_build_iterations": 2,
        },
        "QGKMeans(d={d}, k={k}, niter={niter}, spherical={spherical}, seed={seed})",
        id="qgkmeans",
    ),
    pytest.param(
        QGEMeans,
        {"ef_construction": K, "ef_search": K},
        "QGEMeans(d={d}, k={k}, niter={niter}, seed={seed})",
        id="qgemeans",
    ),
]


def expected(template, **values):
    return template.format(d=DIM, k=K, **values)


@pytest.mark.parametrize("model_type,extra,template", CASES)
def test_repr_before_and_after_train(model_type, extra, template, base_data):
    model = model_type(DIM, K, niter=2, seed=7, num_threads=1, **extra)
    summary = expected(template, niter=2, seed=7, spherical=False)
    assert repr(model) == str(model) == summary

    model.train(base_data)
    centroids = model.centroids.copy()
    assert repr(model) == str(model) == summary
    np.testing.assert_array_equal(model.centroids, centroids)


@pytest.mark.parametrize("model_type,extra,template", CASES)
def test_repr_follows_cp_changes(model_type, extra, template, base_data):
    model = model_type(DIM, K, niter=2, seed=7, num_threads=1, **extra)
    model.cp.niter = 5
    model.cp.seed = 11
    if hasattr(model.cp, "spherical"):
        model.cp.spherical = True
    summary = expected(template, niter=5, seed=11, spherical=True)
    assert repr(model) == summary

    model.train(base_data)
    assert repr(model) == summary
    model.cp.niter = 3
    assert repr(model) == expected(template, niter=3, seed=11, spherical=True)


@pytest.mark.parametrize(
    "model_type,niter",
    [(RaBitQKMeans, 25), (QGKMeans, 25), (QGEMeans, 8)],
)
def test_repr_shows_documented_defaults(model_type, niter):
    summary = repr(model_type(DIM, K))
    assert f"niter={niter}" in summary
    assert "seed=42" in summary
    assert summary.startswith(f"{model_type.__name__}(d={DIM}, k={K}, ")
