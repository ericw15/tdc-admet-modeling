"""RMSE objective vs MAE objective, paired over the five TDC re-splits."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from tdc.benchmark_group import admet_group

ROOT = Path(str(_ROOT))
SEEDS = [1, 2, 3, 4, 5]
group = admet_group(path=str(ROOT / "data" / "tdc"))


def load(res, arm, name):
    ps = [ROOT / res / "predictions" / arm / f"{name}_seed{s}.npy" for s in SEEDS]
    return np.array([np.load(p) for p in ps]) if all(p.exists() for p in ps) else None


def report(label, P, y, ref=None):
    mae = np.abs(P - y).mean(1)
    line = f"  {label:28s} {mae.mean():.4f} +/- {mae.std(ddof=1):.4f}"
    if ref is not None:
        d = mae - np.abs(ref - y).mean(1)
        t, p = stats.ttest_rel(mae, np.abs(ref - y).mean(1))
        line += f"   delta {d.mean():+.4f}  {(d < 0).sum()}/5  t {t:+6.2f}  p {p:.3f}"
    print(line)
    return mae


for name in ("lipophilicity_astrazeneca", "caco2_wang"):
    y = group.get(name)["test"]["Y"].to_numpy()
    print(f"\n{name}   (delta < 0 favours the MAE objective)")
    for arm in ("A", "Zs", "Hs", "Ks"):
        a, b = load("results", arm, name), load("results-mae", arm, name)
        if a is None or b is None:
            print(f"  {arm:4s} missing")
            continue
        report(f"{arm} rmse-objective", a, y)
        report(f"{arm} mae-objective", b, y, ref=a)
    K = load("results", "K", name)                 # the GP is unchanged: no CatBoost in it
    if K is not None:
        print("  blends with the composite-kernel GP (arm K, unchanged)")
        for arm in ("Hs", "Ks"):
            for res in ("results", "results-mae"):
                P = load(res, arm, name)
                if P is not None:
                    report(f"({arm} {res.split('-')[-1]} + K)/2", (P + K) / 2, y)
