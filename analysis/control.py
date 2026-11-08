from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys; sys.path.insert(0, str(_ROOT))
import numpy as np
from tdc.benchmark_group import admet_group
import train as T

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
def mae(arm, d, y):
    ps = [T.RES / "predictions" / arm / f"{d}_seed{s}.npy" for s in T.SEEDS]
    return np.array([np.abs(np.load(p) - y).mean() for p in ps]) if all(p.exists() for p in ps) else None

for d in ["caco2_wang", "lipophilicity_astrazeneca"]:
    y = g.get(d)["test"]["Y"].to_numpy()
    A, Z = mae("A", d, y), mae("Zs", d, y)
    if Z is None:
        print(f"{d}: Zs incomplete"); continue
    dz = Z - A
    tz = dz.mean() / (dz.std(ddof=1) / np.sqrt(len(dz)))
    print(f"\n{d}")
    print(f"  A  per-seed: " + " ".join(f"{v:.4f}" for v in A) + f"   mean {A.mean():.4f}")
    print(f"  Zs per-seed: " + " ".join(f"{v:.4f}" for v in Z) + f"   mean {Z.mean():.4f}")
    print(f"  Zs - A = {dz.mean():+.4f}   wins {int((dz<0).sum())}/5   t={tz:+.2f}   <- pure capacity")
    print(f"  {'arm':4s} {'mean':>7s} {'vs A':>8s} {'minus Zs effect':>16s}")
    for arm in ["Es", "Fs", "Ds", "Bs", "Hs"]:
        m = mae(arm, d, y)
        if m is None: continue
        print(f"  {arm:4s} {m.mean():7.4f} {m.mean()-A.mean():+8.4f} {m.mean()-Z.mean():+16.4f}")
