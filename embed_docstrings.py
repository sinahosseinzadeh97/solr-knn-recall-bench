# /// script
# requires-python = ">=3.11"
# dependencies = ["sentence-transformers", "numpy"]
# ///
"""Embed the docstrings of Python's standard library and save them as vectors for bench.py."""

import ast
import sys
import sysconfig
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
QUERIES, MIN_LENGTH = 200, 40
SKIP = {"site-packages", "test", "tests", "idlelib", "lib2to3"}


def stdlib_docstrings() -> list[str]:
    root = Path(sysconfig.get_paths()["stdlib"])
    texts = set()
    for path in root.rglob("*.py"):
        if SKIP & set(path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                text = ast.get_docstring(node) or ""
                if len(text) >= MIN_LENGTH:
                    texts.add(text)
    return sorted(texts)


def main() -> None:
    texts = stdlib_docstrings()
    order = np.random.default_rng(0).permutation(len(texts))
    # The queries are held out, so no query has an identical document in the index.
    queries, docs = order[:QUERIES], order[QUERIES:]
    model = SentenceTransformer(MODEL)
    vectors = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    np.savez("vectors.npz", docs=vectors[docs], queries=vectors[queries])
    print(f"Python {sys.version.split()[0]}: {len(docs)} documents, {QUERIES} queries, {vectors.shape[1]} dimensions")


if __name__ == "__main__":
    main()
