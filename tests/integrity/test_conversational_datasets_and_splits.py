"""Data integrity tests verifying zero duplicate-vector and duplicate-text leakage."""

import numpy as np

from advay.ml.symptom_classifier import _vector_hashes, split_by_vector_hash
from advay.ml.text_classifier import split_by_normalized_text


def test_vector_hash_split_prevents_identical_vector_leakage() -> None:
    rng = np.random.default_rng(42)
    unique_vecs = rng.integers(0, 2, size=(30, 8), dtype=np.uint8)
    # Duplicate every vector twice with conflicting labels
    x_mat = np.vstack([unique_vecs, unique_vecs])
    y = np.array([f"d{i % 3}" for i in range(60)])

    tr, va, te = split_by_vector_hash(x_mat, y, seed=42)
    hashes = _vector_hashes(x_mat)
    assert set(hashes[tr]).isdisjoint(set(hashes[va]))
    assert set(hashes[tr]).isdisjoint(set(hashes[te]))
    assert set(hashes[va]).isdisjoint(set(hashes[te]))
    assert len(tr) + len(va) + len(te) == len(y)


def test_normalized_text_split_prevents_duplicate_leakage() -> None:
    texts = [f"Symptom description example number {i % 20}" for i in range(40)]
    labels = np.array([f"cls_{i % 4}" for i in range(40)])

    tr, va, te = split_by_normalized_text(texts, labels, seed=42)
    s_tr = {texts[int(i)].lower().strip() for i in tr}
    s_va = {texts[int(i)].lower().strip() for i in va}
    s_te = {texts[int(i)].lower().strip() for i in te}
    assert s_tr.isdisjoint(s_va)
    assert s_tr.isdisjoint(s_te)
    assert s_va.isdisjoint(s_te)
