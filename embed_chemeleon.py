"""Frozen CheMeleon (Chemprop v2 foundation model) molecule embeddings.

embed(smiles_list) -> np.ndarray of shape (n, 2048), float32.

Embedding = mean-aggregated output of the CheMeleon BondMessagePassing block
(depth 6, d_h 2048), i.e. exactly what chemprop's `--from-foundation CheMeleon`
feeds into the FFN head. No BatchNorm, no FFN. Featurizer:
SimpleMoleculeMolGraphFeaturizer with MultiHotAtomFeaturizer.v2() (d_v=72) and
the default MultiHotBondFeaturizer (d_e=14), as required by chemprop's CLI.

Weights: https://zenodo.org/records/15460715/files/chemeleon_mp.pt
(md5 6a80b54fdb7de37ef0374d302f01e8ce), cached in ./models/.
Cite DOI: 10.48550/arXiv.2506.15792.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from chemprop.data import BatchMolGraph
from chemprop.featurizers import MultiHotAtomFeaturizer, SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem

MODEL_DIR = Path(__file__).resolve().parent / "models"
WEIGHTS = MODEL_DIR / "chemeleon_mp.pt"
URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
MD5 = "6a80b54fdb7de37ef0374d302f01e8ce"
DIM = 2048

_cache: dict = {}


def _ensure_weights() -> Path:
    if not WEIGHTS.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if "SSL_CERT_FILE" not in os.environ:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        tmp = WEIGHTS.with_suffix(".part")
        urlretrieve(URL, tmp)
        tmp.replace(WEIGHTS)
    md5 = hashlib.md5(WEIGHTS.read_bytes()).hexdigest()
    if md5 != MD5:
        raise RuntimeError(f"CheMeleon checksum mismatch: {md5} != {MD5} ({WEIGHTS})")
    return WEIGHTS


def _default_device() -> str:
    # CPU is the default: deterministic and, per our benchmark, competitive.
    return "cpu"


def _load(device: str):
    key = ("model", device)
    if key not in _cache:
        ckpt = torch.load(_ensure_weights(), weights_only=True, map_location="cpu")
        mp = BondMessagePassing(**ckpt["hyper_parameters"])
        mp.load_state_dict(ckpt["state_dict"])
        mp.eval().to(device)
        for p in mp.parameters():
            p.requires_grad_(False)
        _cache[key] = (mp, MeanAggregation())
    return _cache[key]


_featurizer = SimpleMoleculeMolGraphFeaturizer(atom_featurizer=MultiHotAtomFeaturizer.v2())


def embed(
    smiles_list, batch_size: int = 256, device: str | None = None, strict: bool = True
) -> np.ndarray:
    """Return (n, 2048) float32 frozen CheMeleon embeddings.

    Unparseable SMILES raise ValueError if strict, else produce a NaN row.
    """
    device = device or _default_device()
    mp, agg = _load(device)
    smiles_list = list(smiles_list)
    out = np.full((len(smiles_list), DIM), np.nan, dtype=np.float32)
    mols = []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None or m.GetNumAtoms() == 0:
            if strict:
                raise ValueError(f"Invalid SMILES at index {i}: {s!r}")
            continue
        # Canonical atom order: chiral tags are order-dependent, so the same molecule must always be written the same way
        mols.append((i, Chem.MolFromSmiles(Chem.MolToSmiles(m))))
    with torch.inference_mode():
        for start in range(0, len(mols), batch_size):
            chunk = mols[start : start + batch_size]
            bmg = BatchMolGraph([_featurizer(m) for _, m in chunk])
            bmg.to(device)
            H = agg(mp(bmg), bmg.batch)
            out[[i for i, _ in chunk]] = H.float().cpu().numpy()
    return out


if __name__ == "__main__":
    X = embed(["CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O"])
    print(X.shape, X.dtype)
