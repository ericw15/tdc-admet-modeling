"""Canonicalization and resumable feature caching."""
import json

import numpy as np
import pandas as pd
import pytest

import data_prep as D


def test_canonical():
    assert D.canonical("N[C@@H](C)C(=O)O") == D.canonical("C[C@H](N)C(=O)O")
    assert D.canonical("C1CC(") is None and D.canonical(float("nan")) is None


def test_rdkit_blocks_have_declared_shapes():
    for name in ("ecfp", "avalon", "erg", "rdkit_desc"):
        fn, dim = D.BLOCKS[name]
        assert fn(["CCO", "c1ccccc1"]).shape == (2, dim)


@pytest.fixture
def fake_block(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "OUT", tmp_path)
    calls = []

    def fn(smiles):
        calls.append(list(smiles))
        return np.array([[len(s), 1.0] for s in smiles], np.float32)
    monkeypatch.setitem(D.BLOCKS, "fake", (fn, 2))
    return calls


def test_block_resumes_after_interrupt(fake_block):
    smiles = ["C" * k for k in range(1, 8)]          # 3 chunks of 3
    real = D.BLOCKS["fake"][0]

    def dies_on_second_chunk(s):
        if fake_block:
            raise KeyboardInterrupt
        return real(s)
    D.BLOCKS["fake"] = (dies_on_second_chunk, 2)
    with pytest.raises(KeyboardInterrupt):
        D.step_block("fake", smiles, chunk=3)
    D.BLOCKS["fake"] = (real, 2)
    fake_block.clear()
    path = D.step_block("fake", smiles, chunk=3)
    assert [len(c) for c in fake_block] == [3, 1]      # only the missing chunks
    assert np.load(path)[:, 0].tolist() == list(range(1, 8))


def test_changed_molecule_list_never_reuses_old_chunks(fake_block):
    D.step_block("fake", ["C", "CC", "CCC"], chunk=2)
    path = D.step_block("fake", ["N", "CC", "CCC"], chunk=2)
    assert np.load(path)[:, 0].tolist() == [1, 2, 3] and len(fake_block) == 4


def test_load_features_keeps_row_order(fake_block, tmp_path):
    smiles = ["C", "CC", "CCC"]
    D.step_block("fake", smiles)
    (tmp_path / "prepare.json").write_text(json.dumps({"features_key": D.features_key(smiles)}))
    X = D.load_features(pd.DataFrame({"mol_id": [2, -1, 0]}), ["fake"])
    assert X[0, 0] == 3 and np.isnan(X[1]).all() and X[2, 0] == 1
