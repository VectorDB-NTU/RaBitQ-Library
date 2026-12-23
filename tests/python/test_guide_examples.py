"""Run Python examples in the guides in document order."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rabitqlib import IvfIndex

DOCS_ROOT = Path(__file__).resolve().parents[2] / "docs" / "docs"
# Expected Python block counts: a block whose fence stops matching fails the count.
GUIDE_PAGES = {
    "index/hnsw.md": 4,
    "index/ivf.md": 3,
    "index/qg.md": 1,
    "clustering.md": 2,
    "text_embeddings.md": 5,
}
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
        num_clusters = 16
        index = IvfIndex(dim, num_clusters, nbits=4, seed=7)
        index.train(sample)
        index.add(vectors)
        namespace.update(
            cluster_id=0,
            index=index,
            num_clusters=num_clusters,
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
    elif page == "text_embeddings.md":
        namespace.update(
            texts=[f"text {i}" for i in range(256)],
            test_queries=[f"query {i}" for i in range(4)],
        )
    return namespace


class _FakeSentenceTransformer:
    """Stand in for the embedding model, which CI neither installs nor downloads."""

    def __init__(self, name: str):
        self._rng = np.random.default_rng(7)

    def encode_document(self, texts: list[str]) -> np.ndarray:
        return self._rng.normal(size=(len(texts), 64)).astype(np.float32)

    encode_query = encode_document


@pytest.mark.parametrize("page", GUIDE_PAGES)
def test_guide_python_blocks_run_in_order(page, monkeypatch, tmp_path):
    blocks = _extract_blocks(DOCS_ROOT / page)
    assert len(blocks) == GUIDE_PAGES[page], (
        f"Expected {GUIDE_PAGES[page]} Python blocks in {page}, found {len(blocks)}. "
        "Update GUIDE_PAGES if the page gains or loses blocks."
    )

    # Saved indexes use relative paths; keep them out of the checkout.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer),
    )
    namespace = _guide_namespace(page)
    for number, code in enumerate(blocks, start=1):
        exec(compile(code, f"{page} block {number}", "exec"), namespace)
