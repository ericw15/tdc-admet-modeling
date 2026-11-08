"""Score arm I against the tree arms: accuracy, error independence, and calibration."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, ttest_rel
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(str(_ROOT))
ROWS, PRED = ROOT / "data/processed/rows", ROOT / "results/predictions"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
SEEDS = range(1, 6)


def load(arm, name, s, sd=False):
    return np.load(PRED / arm / f"{name}_seed{s}{'.sd' if sd else ''}.npy")


for name in sys.argv[1:]:
    df = pd.read_csv(ROWS / f"{name}.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    y = te["Y"].to_numpy(float)
    print(f"\n=== {name} ({len(y)} test rows) ===")

    mae = {a: np.array([np.abs(load(a, name, s) - y).mean() for s in SEEDS])
           for a in ("A", "Zs", "Hs", "I0", "I", "J", "Js", "K")}
    for a, v in mae.items():
        print(f"  {a:<4} MAE {v.mean():.4f} +/- {v.std(ddof=1):.4f}")

    for ref in ("A", "Zs"):
        print(f"\n  -- paired vs {ref} (5 seeds, 4 df) --")
        for a in ("Zs", "Hs", "I", "Js", "K"):
            if a == ref:
                continue
            d = mae[a] - mae[ref]
            t, p = ttest_rel(mae[a], mae[ref])
            print(f"  {a:<4} {d.mean():+.4f}  wins {int((d < 0).sum())}/5  t={t:+.2f}  p={p:.3f}")

    print("\n  -- 50/50 blend with the GP (no weight fitting) --")
    for a in ("A", "Hs"):
        bl = np.array([np.abs((load(a, name, s) + load("I", name, s)) / 2 - y).mean()
                       for s in SEEDS])
        rho = np.mean([np.corrcoef(load(a, name, s) - y, load("I", name, s) - y)[0, 1]
                       for s in SEEDS])
        t, p = ttest_rel(bl, mae[a])
        print(f"  ({a}+I)/2 MAE {bl.mean():.4f} +/- {bl.std(ddof=1):.4f}   "
              f"vs {a} {bl.mean() - mae[a].mean():+.4f} t={t:+.2f} p={p:.3f}   "
              f"corr(residuals) = {rho:+.3f}")

    # Nearest-neighbour similarity, for the calibration comparison.
    tr = [f for f in (GEN.GetFingerprint(m) if m else None
                      for m in map(Chem.MolFromSmiles, df.loc[df.split == "train_val", "smiles"]))
          if f is not None]
    mx = np.full(len(te), np.nan)
    for i, s in enumerate(te["smiles"]):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mx[i] = max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(m), tr))

    print("\n  -- GP calibration (predictive sd vs what actually happened) --")
    for arm in ("I", "K"):
        err = np.mean([np.abs(load(arm, name, s) - y) for s in SEEDS], axis=0)
        sd = np.mean([load(arm, name, s, sd=True) for s in SEEDS], axis=0)
        cov = np.mean([np.abs(load(arm, name, s) - y) <= 1.96 * load(arm, name, s, sd=True)
                       for s in SEEDS])
        print(f"  {arm:<4} sd {sd.min():.3f}-{sd.max():.3f} (median {np.median(sd):.3f})  "
              f"95% coverage {cov:.3f}  spearman(sd,|err|) {spearmanr(sd, err).statistic:+.3f}  "
              f"spearman(sd,max-T) "
              f"{spearmanr(sd[~np.isnan(mx)], mx[~np.isnan(mx)]).statistic:+.3f}")
    q = np.nanpercentile(mx, [20, 40, 60, 80])
    b = np.digitize(mx, q)
    ok = ~np.isnan(mx)
    for a in ("A", "I", "Js", "K"):
        e = np.mean([np.abs(load(a, name, s) - y) for s in SEEDS], axis=0)
        print(f"  {a:<4} MAE by max-T quintile: "
              + "  ".join(f"{e[ok & (b == k)].mean():.3f}" for k in range(5)))
    for arm in ("I", "K"):
        sdq = np.mean([load(arm, name, s, sd=True) for s in SEEDS], axis=0)
        print(f"  {arm:<4} mean sd by max-T quintile: "
              + "  ".join(f"{sdq[ok & (b == k)].mean():.3f}" for k in range(5)))
