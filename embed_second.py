"""Second frozen molecular encoder: ChemBERTa-100M-MLM (DeepChem).

RoBERTa (12 layers, hidden 768) pretrained by masked-language modelling on
100M ZINC20 SMILES -- a SMILES-transformer pretrained on token reconstruction,
unlike CheMeleon (Chemprop D-MPNN pretrained on Mordred descriptors).

Uses transformers' built-in RobertaModel (no trust_remote_code), weights in
safetensors, pinned to a fixed Hub revision and cached under ./models/hf.

embed(smiles_list) -> np.ndarray (n, 768), float32: attention-masked mean of
the last hidden layer over all non-pad tokens (incl. <s> and </s>).
SMILES are RDKit-canonicalised first (falls back to the raw string if RDKit
cannot parse it); sequences longer than MAX_LEN tokens are truncated.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(_HERE / "models" / "hf"))

import numpy as np
import torch

REPO = "DeepChem/ChemBERTa-100M-MLM"
REVISION = "f5c45f44d3061f0346888f5c09db17ec1146d29d"
DIM = 768
MAX_LEN = 512  # max_position_embeddings=512 (RoBERTa uses 2 offsets -> 510 usable + specials)

_model = None
_tok = None
_device = None


def _canon(smi: str) -> str:
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m) if m is not None else smi
    except Exception:
        return smi


def _load(device: str | None = None):
    global _model, _tok, _device
    if _model is not None and (device is None or device == _device):
        return
    from transformers import AutoTokenizer, RobertaModel

    if device is None:
        device = "cpu"  # CPU default: bitwise deterministic; pass device="mps" for speed
    kw = dict(revision=REVISION, cache_dir=str(_HERE / "models" / "hf" / "hub"))  # HF_HOME alone is too late if hub is already imported
    try:  # use the local cache without touching the network if already downloaded
        _tok = AutoTokenizer.from_pretrained(REPO, local_files_only=True, **kw)
        _model = RobertaModel.from_pretrained(REPO, add_pooling_layer=False, local_files_only=True, **kw)
    except Exception:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        _tok = AutoTokenizer.from_pretrained(REPO, **kw)
        _model = RobertaModel.from_pretrained(REPO, add_pooling_layer=False, **kw)
    _model.eval().to(device)
    for p in _model.parameters():
        p.requires_grad_(False)
    _device = device


@torch.inference_mode()
def embed(smiles_list, batch_size: int = 64, device: str | None = None, canonicalize: bool = True) -> np.ndarray:
    _load(device)
    smiles = [_canon(s) if canonicalize else s for s in smiles_list]
    if not smiles:
        return np.zeros((0, DIM), dtype=np.float32)
    # sort by length to reduce padding, restore order afterwards
    order = np.argsort([len(s) for s in smiles], kind="stable")
    out = np.empty((len(smiles), DIM), dtype=np.float32)
    for i in range(0, len(smiles), batch_size):
        idx = order[i : i + batch_size]
        b = _tok([smiles[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        b = {k: v.to(_device) for k, v in b.items()}
        h = _model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        out[idx] = pooled.float().cpu().numpy()
    return out


if __name__ == "__main__":
    e = embed(["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O"])
    print(e.shape, e.dtype)
