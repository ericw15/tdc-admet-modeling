from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys; sys.path.insert(0, str(_ROOT))
import numpy as np
from tdc.benchmark_group import admet_group
import train as T
g = admet_group(path=str(T.ROOT / "data" / "tdc"))
d = "lipophilicity_astrazeneca"
y = g.get(d)["test"]["Y"].to_numpy()
def mae(a): return np.array([np.abs(np.load(T.RES/"predictions"/a/f"{d}_seed{s}.npy") - y).mean() for s in T.SEEDS])
Z = mae("Zs")
print(f"paired against Zs (the capacity-matched control, mean {Z.mean():.4f}):")
for arm in ["Hs", "Bs", "Ds", "Fs", "Es"]:
    dif = mae(arm) - Z
    t = dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif)))
    print(f"  {arm:3s} {mae(arm).mean():.4f}  delta {dif.mean():+.4f}  wins {int((dif<0).sum())}/5  t={t:+.2f}")
