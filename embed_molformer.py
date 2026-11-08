"""Second frozen molecular encoder: MoLFormer-XL-both-10pct (IBM).

Linear-attention SMILES transformer (12 layers, hidden 768), pretrained by masked-language
modelling on 10% of ZINC + 10% of PubChem. Its model code comes from the Hub
(trust_remote_code); the revision is pinned to the snapshot whose code was read and approved,
and loading is local-only, so no other code can be fetched or run.

embed(smiles_list) -> np.ndarray (n, 768), float32: attention-masked mean of the last hidden
layer. SMILES are RDKit-canonicalised first. deterministic_eval=True fixes the random features
of the linear attention, which otherwise change on every forward pass.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(_HERE / "models" / "hf"))

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO = "ibm/MoLFormer-XL-both-10pct"
REVISION = "361063d0ad524ef77cf39b08469f6be770dc550f"  # code reviewed 2026-11-02
DIM = 768
MAX_LEN = 202  # max_position_embeddings

_model = None
_tok = None
_device = None


def _load(device: str):
    global _model, _tok, _device
    if _model is None or _device != device:
        from transformers import AutoModel, AutoTokenizer, logging

        logging.set_verbosity_error()  # the dropped MLM-head keys are expected; skip the load report
        # cache_dir explicitly: HF_HOME is read once, when huggingface_hub is first imported (e.g. by chemprop)
        kw = dict(revision=REVISION, trust_remote_code=True, local_files_only=True,
                  cache_dir=str(_HERE / "models" / "hf" / "hub"))
        _tok = AutoTokenizer.from_pretrained(REPO, **kw)
        _model = AutoModel.from_pretrained(REPO, deterministic_eval=True, **kw).eval().to(device)
        _model.requires_grad_(False)
        _device = device
    return _model, _tok


def embed(smiles_list, batch_size: int = 64, device: str = "cpu", strict: bool = True) -> np.ndarray:
    """Unparseable SMILES raise ValueError if strict, else produce a NaN row."""
    smiles_list = list(smiles_list)
    out = np.full((len(smiles_list), DIM), np.nan, dtype=np.float32)
    canon = []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None or m.GetNumAtoms() == 0:
            if strict:
                raise ValueError(f"Invalid SMILES at index {i}: {s!r}")
            continue
        canon.append((i, Chem.MolToSmiles(m)))
    if not canon:
        return out
    model, tok = _load(device)
    canon.sort(key=lambda x: len(x[1]))  # similar lengths per batch -> less padding
    long = sum(len(tok(s)["input_ids"]) > MAX_LEN for _, s in canon)
    if long:
        print(f"  molformer: {long} SMILES longer than {MAX_LEN} tokens were truncated", flush=True)
    with torch.inference_mode():
        for start in range(0, len(canon), batch_size):
            idx, smi = zip(*canon[start:start + batch_size])
            enc = tok(list(smi), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out[list(idx)] = ((h * mask).sum(1) / mask.sum(1)).float().cpu().numpy()
    return out
