"""RQ3, unconfounded half: equal-weight blends of single-model arms only.

Weights are fixed at 1/k in advance, so no test label is ever used to choose them.
Staged arms are excluded -- their tree-count confound would ride into the blend.
"""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
from itertools import combinations
import numpy as np
from scipy import stats
sys.path.insert(0, str(_ROOT))
import train as T
from tdc.benchmark_group import admet_group

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
SEEDS = [1, 2, 3, 4, 5]
R = T.ROOT / "results" / "predictions"
MEMBERS = ["A", "B", "Cprime", "F", "G", "H", "I", "K", "U0"]   # single-model arms only
L = lambda a, n: np.array([np.load(R / a / f"{n}_seed{s}.npy") for s in SEEDS])

for name in ("lipophilicity_astrazeneca", "caco2_wang"):
    y = g.get(name)["test"]["Y"].to_numpy()
    P = {a: L(a, name) for a in MEMBERS}
    mae = {a: np.abs(P[a] - y).mean(1) for a in MEMBERS}
    best = min(MEMBERS, key=lambda a: mae[a].mean())
    print(f"\n{'='*74}\n{name}   best single arm: {best} {mae[best].mean():.4f}\n{'='*74}")
    print("  singles: " + "  ".join(f"{a} {mae[a].mean():.4f}" for a in MEMBERS))

    rows = []
    for k in (2, 3):
        for combo in combinations(MEMBERS, k):
            b = np.abs(sum(P[a] for a in combo) / k - y).mean(1)
            # compare against the best member OF THIS BLEND, the honest bar
            inner = min(combo, key=lambda a: mae[a].mean())
            d = b - mae[inner]
            rows.append((b.mean(), "+".join(combo), inner, d.mean(),
                         int((d < 0).sum()), stats.ttest_rel(b, mae[inner]).pvalue))
    rows.sort()
    print(f"\n  {'blend':26s} {'MAE':>7s}  {'best member':>11s} {'delta':>8s} {'seeds':>6s} {'p':>7s}")
    for m, lab, inner, d, w, pv in rows[:8]:
        print(f"  {lab:26s} {m:7.4f}  {inner:>11s} {d:+8.4f} {w:4d}/5 {pv:7.3f}")

    # does a blend beat the best single arm overall?
    top = rows[0]
    d = np.abs(sum(P[a] for a in top[1].split("+")) / len(top[1].split("+")) - y).mean(1) - mae[best]
    print(f"\n  best blend vs best single arm ({best}): {d.mean():+.4f}  "
          f"{(d < 0).sum()}/5  p {stats.ttest_rel(d + mae[best], mae[best]).pvalue:.3f}")
    # residual decorrelation, the mechanism
    print("  residual correlation among the top blend's members:")
    mem = top[1].split("+")
    for a, b2 in combinations(mem, 2):
        r = np.mean([np.corrcoef(P[a][i] - y, P[b2][i] - y)[0, 1] for i in range(5)])
        print(f"    {a:7s} {b2:7s} {r:+.3f}")
