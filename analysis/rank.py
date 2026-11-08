from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys; sys.path.insert(0, str(_ROOT))
import numpy as np
from tdc.benchmark_group import admet_group
import train as T
g = admet_group(path=str(T.ROOT / "data" / "tdc"))
board = [("MiniMol",0.456),("Chemprop-RDKit",0.467),("Chemprop",0.470),("BaseBoosting",0.479),
         ("ADMETrix",0.512),("CMPNN",0.515),("MapLight + GNN",0.525),("ContextPred",0.535),
         ("StackingRegressor",0.538),("MapLight",0.539)]
d = "lipophilicity_astrazeneca"
ours = {}
for arm in ["A", "H", "Hs", "Bs", "Zs"]:
    ps = [T.RES/"predictions"/arm/f"{d}_seed{s}.npy" for s in T.SEEDS]
    if all(p.exists() for p in ps):
        (m, sd), = g.evaluate_many([{d: np.load(p)} for p in ps]).values()
        ours[arm] = (m, sd)
for a,(m,sd) in ours.items():
    rank = sum(1 for _,v in board if v < m) + 1
    print(f"  arm {a:3s} {m:.4f} +- {sd:.4f}   would rank {rank} of 22")
