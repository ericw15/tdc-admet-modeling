"""How similar is each test molecule to the training set it must be predicted from?

Max Tanimoto is the ceiling on what any similarity-based model can borrow for that row;
top-5 mean is closer to what a GP actually averages over.
"""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROWS = Path(str(_ROOT / "data/processed/rows"))
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)   # same as our ecfp block


def fps(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(None if m is None else GEN.GetFingerprint(m))
    return [f for f in out if f is not None]


def neighbour_stats(query, pool, drop_self):
    """Per-query max and top-5 mean Tanimoto against pool."""
    mx, t5 = [], []
    for f in query:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(f, pool))
        if drop_self:                       # leave-one-out: the exact self-match is at 1.0
            sims[np.argmax(sims)] = -1.0
        order = np.sort(sims)[::-1]
        mx.append(order[0])
        t5.append(order[:5].mean())
    return np.array(mx), np.array(t5)


def report(label, mx, t5):
    q = [np.percentile(mx, p) for p in (10, 25, 50, 75, 90)]
    print(f"  {label:<22} n={len(mx):5d}  max-T deciles "
          f"p10={q[0]:.3f} p25={q[1]:.3f} med={q[2]:.3f} p75={q[3]:.3f} p90={q[4]:.3f}")
    print(f"  {'':<22}          top5-mean med={np.median(t5):.3f}   "
          f"frac max-T>=0.4 {np.mean(mx >= 0.4):.2f}  >=0.6 {np.mean(mx >= 0.6):.2f}  "
          f">=0.85 {np.mean(mx >= 0.85):.2f}")


for name in sys.argv[1:]:
    df = pd.read_csv(ROWS / f"{name}.csv")
    tr = fps(df.loc[df.split == "train_val", "smiles"])
    te = fps(df.loc[df.split == "test", "smiles"])
    print(f"\n{name}  ({len(tr)} train_val, {len(te)} test)")
    report("test -> train_val", *neighbour_stats(te, tr, drop_self=False))
    report("train_val -> itself", *neighbour_stats(tr, tr, drop_self=True))
