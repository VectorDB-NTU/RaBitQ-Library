"""Run Python examples in the index and clustering guides in document order."""

import re
from pathlib import Path

import numpy as np
import pytest
from rabitqlib import IvfIndex

DOCS_ROOT = Path(__file__).resolve().parents[2] / "docs" / "docs"
GUIDE_PAGES = (
    "index/hnsw.md",
    "index/ivf.md",
    "index/qg.md",
    "clustering.md",
)
_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _extract_blocks(path: Path) -> list[str]:
    return _BLOCK_RE.findall(path.read_text(encoding="utf-8"))


def _unit_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / norms).astype(np.float32)


def _guide_namespace(page: str) -> dict[str, object]:
    """Supply the arrays that the prose before each guide's snippets defines."""
    rng = np.random.default_rng(7)
    dim = 64
    queries = rng.normal(size=(8, dim)).astype(np.float32)
    vectors = _unit_rows(rng.normal(size=(32, dim)).astype(np.float32))
    namespace: dict[str, object] = {"dim": dim, "queries": queries}

    if page == "index/hnsw.md":
        namespace.update(
            data=rng.normal(size=(64, dim)).astype(np.float32),
            vectors=vectors,
        )
    elif page == "index/ivf.md":
        sample = _unit_rows(rng.normal(size=(1024, dim)).astype(np.float32))
        index = IvfIndex(dim, 16, nbits=4, seed=7)
        index.train(sample)
        index.add(vectors)
        namespace.update(
            cluster_id=0,
            index=index,
            num_clusters=16,
            num_points=len(vectors),
            sample=sample,
            vectors=vectors,
        )
    elif page == "index/qg.md":
        namespace["data"] = rng.normal(size=(64, dim)).astype(np.float32)
    elif page == "clustering.md":
        namespace.update(
            d=dim,
            x=rng.normal(size=(128, dim)).astype(np.float32),
        )
    else:  # pragma: no cover - a new parameter must also define its inputs
        raise ValueError(f"no inputs defined for guide page: {page}")
    return namespace


@pytest.mark.parametrize("page", GUIDE_PAGES)
def test_guide_python_blocks_run_in_order(page, monkeypatch, tmp_path):
    blocks = _extract_blocks(DOCS_ROOT / page)
    assert blocks, f"Expected Python code blocks in {page}, found none"

    # Saved indexes use relative paths; keep them out of the checkout.
    monkeypatch.chdir(tmp_path)
    namespace = _guide_namespace(page)
    for number, code in enumerate(blocks, start=1):
        exec(compile(code, f"{page} block {number}", "exec"), namespace)
