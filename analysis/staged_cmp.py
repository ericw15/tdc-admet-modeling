from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys; sys.path.insert(0, str(_ROOT))
import numpy as np
from tdc.benchmark_group import admet_group
import train as T

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
def mae(arm, d, y):
    ps = [T.RES / "predictions" / arm / f"{d}_seed{s}.npy" for s in T.SEEDS]
    if not all(p.exists() for p in ps): return None
    return np.array([np.abs(np.load(p) - y).mean() for p in ps])

for d in ["caco2_wang", "lipophilicity_astrazeneca"]:
    y = g.get(d)["test"]["Y"].to_numpy()
    A = mae("A", d, y)
    print(f"\n{d}    arm A = {A.mean():.4f}")
    print(f"  {'pair':14s} {'concat':>8s} {'staged':>8s} {'delta':>8s}  {'vs A (staged)':>14s}  wins/5  t")
    for conc, st in [("B", "Bs"), ("D", "Ds"), ("E", "Es"), ("F", "Fs"), ("H", "Hs")]:
        c, s = mae(conc, d, y), mae(st, d, y)
        if c is None or s is None:
            print(f"  {conc+' -> '+st:14s} {'':>8s} {'(running)':>8s}")
            continue
        dif = s - A
        t = dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif)))
        print(f"  {conc+' -> '+st:14s} {c.mean():8.4f} {s.mean():8.4f} {s.mean()-c.mean():+8.4f}  "
              f"{dif.mean():+14.4f}  {int((dif<0).sum())}/5   t={t:+.2f}")
