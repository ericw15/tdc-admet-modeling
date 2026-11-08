"""Where do the persistent outliers sit, and does our cache already hold their neighbours?

Only test SMILES are used to measure coverage -- never test labels. The outlier split is a
diagnostic, printed to understand the tail, not a selector for training data.
"""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
sys.path.insert(0, str(_ROOT))
import data_prep as D

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
NAME = "lipophilicity_astrazeneca"
PRED = Path("results/predictions")

mols = pd.read_csv(D.OUT / "molecules.csv")
print(f"{len(mols)} unique molecules cached")
fps = [None] * len(mols)
for i, s in enumerate(mols["smiles"]):
    m = Chem.MolFromSmiles(s)
    if m is not None:
        fps[i] = GEN.GetFingerprint(m)

rows = pd.read_csv(D.OUT / f"rows/{NAME}.csv")
tr_id = rows.loc[rows.split == "train_val", "mol_id"].to_numpy()
te = rows[rows.split == "test"].reset_index(drop=True)
te_id = te["mol_id"].to_numpy()

others = sorted(p.stem for p in (D.OUT / "rows").glob("*.csv") if p.stem != NAME)
oth_id = np.setdiff1d(D.dataset_mol_ids(others), np.concatenate([tr_id, te_id]))
print(f"lipo train_val {len(tr_id)}, test {len(te)}; "
      f"other 21 datasets contribute {len(oth_id)} molecules not in lipo at all")

pool = lambda ids: [fps[i] for i in ids if i >= 0 and fps[i] is not None]
P_tr, P_oth = pool(tr_id), pool(oth_id)

def maxes(P):
    out = np.full(len(te), np.nan)
    for i, mid in enumerate(te_id):
        if mid >= 0 and fps[mid] is not None:
            out[i] = max(DataStructs.BulkTanimotoSimilarity(fps[mid], P))
    return out

m_tr, m_oth = maxes(P_tr), maxes(P_oth)
y = te["Y"].to_numpy(float)
r = np.stack([np.load(PRED / "A" / f"{NAME}_seed{s}.npy") - y for s in range(1, 6)])
persistent = (np.abs(r) > 2 * r.std()).sum(0) == 5

q = np.nanpercentile(m_tr, [20, 40, 60, 80])
b = np.digitize(m_tr, q)
print("\nby max-T-to-lipo-train quintile:")
print("  quintile   n   max-T(lipo)  max-T(others)  gain   frac with a >=0.6 neighbour")
print("                               ")
for k in range(5):
    s = b == k
    better = np.maximum(m_oth[s], m_tr[s])
    print(f"  {k}        {s.sum():4d}     {m_tr[s].mean():.3f}        {m_oth[s].mean():.3f}     "
          f"{(better - m_tr[s]).mean():+.3f}   "
          f"lipo {np.mean(m_tr[s] >= 0.6):.2f} -> union {np.mean(better >= 0.6):.2f}")

print(f"\n{persistent.sum()} rows beyond 2 sd in all 5 seeds:")
print(f"  their max-T to lipo train : mean {m_tr[persistent].mean():.3f}  "
      f"median {np.median(m_tr[persistent]):.3f}")
print(f"  everyone else             : mean {m_tr[~persistent].mean():.3f}  "
      f"median {np.median(m_tr[~persistent]):.3f}")
print("  quintile membership of the outliers: "
      + "  ".join(f"q{k}: {int((b[persistent] == k).sum())}" for k in range(5)))
print(f"  their |y - train mean| : {np.abs(y[persistent] - rows.loc[rows.split=='train_val','Y'].mean()).mean():.2f}"
      f"   vs others {np.abs(y[~persistent] - rows.loc[rows.split=='train_val','Y'].mean()).mean():.2f}")
print(f"  their y range: {y[persistent].min():.2f} to {y[persistent].max():.2f}; "
      f"full test range {y.min():.2f} to {y.max():.2f}")
