"""Run the code cells of the semantic search notebook without network access.

Stub modules replace the dataset download and the model, whose embeddings come from a
small random .npy file. Every cell except the %pip one runs unchanged.
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from conftest import recall_at_k

NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "sample" / "python" / "semantic_search.ipynb"
)
NUM_TEXTS = 200
NUM_QUERIES = 20


def _code_cells() -> list[dict]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _write_questions(path: Path, questions: list[str]) -> None:
    lines = [json.dumps({"text": question}) + "\n" for question in questions]
    path.write_text("".join(lines), encoding="utf-8")


def test_notebook_is_committed_without_outputs():
    for cell in _code_cells():
        assert cell["outputs"] == []
        assert cell["execution_count"] is None


def test_notebook_cells_run_in_order(monkeypatch, tmp_path, capsys):
    texts = [f"text {i}" for i in range(NUM_TEXTS)]
    # The notebook drops the repeated question.
    _write_questions(tmp_path / "train.jsonl", [*texts, texts[0]])
    _write_questions(
        tmp_path / "test.jsonl", [f"query {i}" for i in range(NUM_QUERIES)]
    )
    rng = np.random.default_rng(42)
    np.save(
        tmp_path / "embeddings.npy",
        rng.standard_normal((NUM_TEXTS + NUM_QUERIES + 10, 64)).astype(np.float32),
    )
    embeddings = np.load(tmp_path / "embeddings.npy")
    rows: dict[str, int] = {}

    def encode(sentences, **kwargs):
        return embeddings[[rows.setdefault(text, len(rows)) for text in sentences]]

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            hf_hub_download=lambda repo_id, filename, **kwargs: str(tmp_path / filename)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(
            SentenceTransformer=lambda name: SimpleNamespace(encode=encode)
        ),
    )
    # The notebook saves its index to a relative path; keep it out of the checkout.
    monkeypatch.chdir(tmp_path)

    sources = ["".join(cell["source"]) for cell in _code_cells()]
    assert sources[0].startswith("%pip install")
    namespace: dict = {}
    for number, code in enumerate(sources[1:], start=2):
        exec(compile(code, f"{NOTEBOOK.name} code cell {number}", "exec"), namespace)
    output = capsys.readouterr().out

    assert namespace["texts"] == texts
    index = namespace["index"]
    assert (index.metric, len(index)) == ("cosine", NUM_TEXTS)

    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    data = unit[:NUM_TEXTS]
    matches = re.findall(r"^  (-?\d\.\d{3})  text (\d+)$", output, re.MULTILINE)
    my_queries = namespace["my_queries"]
    assert len(matches) == 5 * len(my_queries)
    for i, (similarity, text_id) in enumerate(matches):
        exact = unit[rows[my_queries[i // 5]]] @ data[int(text_id)]
        np.testing.assert_allclose(float(similarity), exact, atol=0.02)

    queries = embeddings[NUM_TEXTS : NUM_TEXTS + NUM_QUERIES]
    exact_ids = np.argsort(-(unit[NUM_TEXTS : NUM_TEXTS + NUM_QUERIES] @ data.T))
    found_ids, _ = index.search(queries, k=10)
    expected = recall_at_k(found_ids, exact_ids, 10)
    assert f"Recall@10: {expected:.4f}\n" in output
