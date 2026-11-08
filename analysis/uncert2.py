"""Every uncertainty signal we have, on one set of axes."""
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
have = lambda a, n, x="": all((R / a / f"{n}_seed{s}{x}.npy").exists() for s in SEEDS)
L = lambda a, n, x="": np.array([np.load(R / a / f"{n}_seed{s}{x}.npy") for s in SEEDS])

LAB = {"I": "GP Tanimoto", "K": "GP composite", "U": "CatBoost RMSEWithUnc",
       "U0": "CatBoost virt-ensemble"}

for name in ("lipophilicity_astrazeneca", "caco2_wang"):
    y = g.get(name)["test"]["Y"].to_numpy()
    print(f"\n{'='*86}\n{name}\n{'='*86}")
    print(f"  {'model':26s} {'MAE':>7s} {'rho':>6s} {'cov50':>6s} {'cov80':>6s} "
          f"{'cov95':>6s} {'sharp':>6s} {'hi/lo':>6s}")
    rows = [(a, LAB[a], L(a, name), L(a, name, ".sd")) for a in ("I", "K", "U", "U0")
            if have(a, name) and have(a, name, ".sd")]
    for a in ("A", "Hs", "Ks"):                      # free alternative, no .sd needed
        if have(a, name):
            p = L(a, name)
            rows.append((a, f"{a} seed spread (free)", p,
                         np.repeat(p.std(0, ddof=1)[None], 5, axis=0)))
    for arm, lab, p, sd in rows:
        e = np.abs(p - y)
        mae = e.mean()
        rho = np.mean([stats.spearmanr(sd[i], e[i]).statistic for i in range(5)])
        cov = [np.mean(e <= z * sd) for z in (0.674, 1.282, 1.960)]
        u, em = sd.mean(0), np.abs(p.mean(0) - y)
        q = np.quantile(u, [0.2, 0.8])
        lo, hi = em[u < q[0]].mean(), em[u >= q[1]].mean()
        print(f"  {lab:26s} {mae:7.4f} {rho:6.3f} {cov[0]:6.1%} {cov[1]:6.1%} "
              f"{cov[2]:6.1%} {u.mean():6.3f} {hi/lo:6.2f}")
    print(f"  nominal coverage                   50.0%  80.0%  95.0%")
