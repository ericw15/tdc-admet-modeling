"""RQ3 with the blend fixed by a rule stated in advance, not chosen on the test set.

Rule: average the best tree-based arm with the best GP arm, 'best' taken from the
single-arm table. No search over combinations, so the paired test is valid.
"""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
from scipy import stats
sys.path.insert(0, str(_ROOT))
import train as T
from tdc.benchmark_group import admet_group

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
SEEDS = [1, 2, 3, 4, 5]
R = T.ROOT / "results" / "predictions"
TREES = ["A", "B", "Cprime", "F", "G", "H", "U0"]
GPS = ["I", "K"]
L = lambda a, n: np.array([np.load(R / a / f"{n}_seed{s}.npy") for s in SEEDS])

for name in ("lipophilicity_astrazeneca", "caco2_wang"):
    y = g.get(name)["test"]["Y"].to_numpy()
    m = lambda a: np.abs(L(a, name) - y).mean(1)
    tree = min(TREES, key=lambda a: m(a).mean())
    gp = min(GPS, key=lambda a: m(a).mean())
    blend = np.abs((L(tree, name) + L(gp, name)) / 2 - y).mean(1)
    mt, mg = m(tree), m(gp)
    d = blend - mt
    print(f"\n{name}")
    print(f"  best tree   {tree:7s} {mt.mean():.4f} +/- {mt.std(ddof=1):.4f}")
    print(f"  best GP     {gp:7s} {mg.mean():.4f} +/- {mg.std(ddof=1):.4f}")
    print(f"  ({tree}+{gp})/2        {blend.mean():.4f} +/- {blend.std(ddof=1):.4f}"
          f"   vs {tree}: {d.mean():+.4f}  {(d < 0).sum()}/5  p {stats.ttest_rel(blend, mt).pvalue:.4f}")
    r = np.mean([np.corrcoef(L(tree, name)[i] - y, L(gp, name)[i] - y)[0, 1] for i in range(5)])
    print(f"  residual correlation {r:+.3f};  GP is {mg.mean()-mt.mean():+.4f} worse alone")
