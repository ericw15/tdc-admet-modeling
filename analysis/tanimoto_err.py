"""Does nearest-neighbour Tanimoto predict where our models already fail?

If error does not rise as max-T falls, Tanimoto similarity carries no usable signal on this
dataset and a Tanimoto kernel has nothing to work with.
"""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(str(_ROOT))
ROWS, PRED = ROOT / "data/processed/rows", ROOT / "results/predictions"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
SEEDS, ARMS = range(1, 6), ["A", "H", "Hs"]


def fp(s):
    m = Chem.MolFromSmiles(s)
    return None if m is None else GEN.GetFingerprint(m)


for name in sys.argv[1:]:
    df = pd.read_csv(ROWS / f"{name}.csv")
    tr = [f for f in map(fp, df.loc[df.split == "train_val", "smiles"]) if f is not None]
    te_df = df[df.split == "test"].reset_index(drop=True)
    mx = np.full(len(te_df), np.nan)
    for i, s in enumerate(te_df["smiles"]):
        f = fp(s)
        if f is not None:
            mx[i] = max(DataStructs.BulkTanimotoSimilarity(f, tr))
    y = te_df["Y"].to_numpy(float)

    print(f"\n{name}  ({len(te_df)} test rows)")
    qs = np.nanpercentile(mx, [20, 40, 60, 80])
    bins = np.digitize(mx, qs)
    for arm in ARMS:
        err = np.mean([np.abs(np.load(PRED / arm / f"{name}_seed{s}.npy") - y) for s in SEEDS],
                      axis=0)
        ok = ~np.isnan(mx)
        rho, p = spearmanr(mx[ok], err[ok])
        per = [err[ok & (bins == b)].mean() for b in range(5)]
        print(f"  {arm:<4} MAE by max-T quintile (low->high): "
              + "  ".join(f"{v:.3f}" for v in per)
              + f"   spearman(max-T, |err|) = {rho:+.3f}  p={p:.1e}")
    lo, hi = mx[ok] <= qs[0], mx[ok] >= qs[-1]
    print(f"  quintile edges: {np.round(qs, 3)}   "
          f"bottom quintile max-T<={qs[0]:.3f} (n={lo.sum()}), top max-T>={qs[-1]:.3f} (n={hi.sum()})")
