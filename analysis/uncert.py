"""What the GP's posterior sd is worth, against the free alternative (seed spread)."""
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
L = lambda arm, n, sfx="": np.array([np.load(T.ROOT / "results" / "predictions" / arm /
                                     f"{n}_seed{s}{sfx}.npy") for s in SEEDS])

for name in ("lipophilicity_astrazeneca", "caco2_wang"):
    y = g.get(name)["test"]["Y"].to_numpy()
    print(f"\n{'='*76}\n{name}\n{'='*76}")
    print(f"  {'signal':34s} {'rho(u,|err|)':>12s} {'cov50':>6s} {'cov80':>6s} {'cov95':>6s} {'sharp':>7s}")
    for arm in ("I", "K"):
        p, sd = L(arm, name), L(arm, name, ".sd")
        e = np.abs(p - y)
        rho = np.mean([stats.spearmanr(sd[i], e[i]).statistic for i in range(5)])
        cov = [np.mean(e <= z * sd) for z in (0.674, 1.282, 1.960)]
        print(f"  {arm + ' GP posterior sd':34s} {rho:12.3f} "
              f"{cov[0]:6.1%} {cov[1]:6.1%} {cov[2]:6.1%} {sd.mean():7.3f}")
    # the free alternative: disagreement across the five re-split models
    for arm in ("A", "Hs", "Ks", "K"):
        p = L(arm, name)
        u = p.std(0, ddof=1)                       # one number per test row
        e = np.abs(p.mean(0) - y)
        rho = stats.spearmanr(u, e).statistic
        print(f"  {arm + ' seed spread (free)':34s} {rho:12.3f} "
              f"{'':6s} {'':6s} {'':6s} {u.mean():7.3f}")
    print(f"\n  MAE by uncertainty quintile (low -> high uncertainty)")
    for arm, sig in (("I", "sd"), ("K", "sd"), ("A", "spread"), ("Ks", "spread")):
        p = L(arm, name)
        u = L(arm, name, ".sd").mean(0) if sig == "sd" else p.std(0, ddof=1)
        e = np.abs(p.mean(0) - y)
        q = np.quantile(u, [0.2, 0.4, 0.6, 0.8])
        bins = [e[(u >= lo) & (u < hi)].mean() for lo, hi in
                zip([-np.inf, *q], [*q, np.inf])]
        print(f"    {arm + ' ' + sig:12s} " + "  ".join(f"{b:.3f}" for b in bins) +
              f"    ratio hi/lo {bins[-1]/bins[0]:.2f}")
    # how much of the GP sd actually varies, vs the flat noise floor it sits on
    for arm in ("I", "K"):
        sd = L(arm, name, ".sd").mean(0)
        print(f"\n  {arm} posterior sd  min {sd.min():.3f}  median {np.median(sd):.3f}  "
              f"max {sd.max():.3f}  spread/median {(sd.max()-sd.min())/np.median(sd):.2f}")
