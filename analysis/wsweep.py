"""Oracle weight sweep. Chooses w ON THE TEST SET, so this is a ceiling, not a result."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
sys.path.insert(0, str(_ROOT / "writeup")); sys.path.insert(0, str(_ROOT))
import data as Dt

W = np.linspace(0, 1, 201)
for name in Dt.DATASETS:
    y = Dt.labels(name)
    trees = [a for a in ("A", "B", "Cprime", "F", "G", "H", "U0") if Dt.have(a, name)]
    tree = min(trees, key=lambda a: Dt.mae(a, name).mean())
    print(f"\n{name}")
    for gp in ("K", "I"):
        T, G = Dt.preds(tree, name), Dt.preds(gp, name)
        curve = np.array([np.abs(w * T + (1 - w) * G - y).mean() for w in W])
        i = curve.argmin()
        half = curve[np.abs(W - 0.5).argmin()]
        solo = curve[-1]
        # how flat is the optimum? width of the region within 0.001 of the best
        flat = W[curve <= curve[i] + 0.001]
        print(f"  {tree}+{gp}:  best w {W[i]:.3f} -> {curve[i]:.4f}   "
              f"w=0.5 -> {half:.4f} ({curve[i]-half:+.4f})   "
              f"{tree} alone -> {solo:.4f}")
        print(f"            within 0.001 of best for w in [{flat.min():.2f}, {flat.max():.2f}]"
              f"   gain over equal weight: {half-curve[i]:.4f}")
