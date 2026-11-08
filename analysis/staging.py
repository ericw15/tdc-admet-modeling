"""Staged against its own concatenated twin -- the same features, both ways."""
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
L = lambda a, n: np.array([np.load(T.ROOT / "results" / "predictions" / a /
                                  f"{n}_seed{s}.npy") for s in SEEDS])
PAIRS = [("A", "Zs", "no extra block at all"), ("E", "Es", "638 one-conformer 3D"),
         ("F", "Fs", "36 Boltzmann xTB"), ("H", "Hs", "26 sigma + logP"),
         ("B", "Bs", "CheMeleon + MoLFormer"), ("D", "Ds", "32-d bottleneck"),
         ("J", "Js", "Tanimoto GP columns"), ("K", "Ks", "composite GP columns")]

for name in ("lipophilicity_astrazeneca", "caco2_wang"):
    y = g.get(name)["test"]["Y"].to_numpy()
    print(f"\n{name}   (negative = staging wins)")
    print(f"  {'extra block':24s} {'concat':>8s} {'staged':>8s} {'delta':>8s} {'seeds':>6s} {'p':>7s}")
    wins = []
    for c, s_, lab in PAIRS:
        a, b = L(c, name), L(s_, name)
        mc, ms = np.abs(a - y).mean(1), np.abs(b - y).mean(1)
        d = ms - mc
        t, pv = stats.ttest_rel(ms, mc)
        wins.append(d.mean() < 0)
        print(f"  {lab:24s} {mc.mean():8.4f} {ms.mean():8.4f} {d.mean():+8.4f} "
              f"{(d < 0).sum():4d}/5 {pv:7.3f}   ({c}->{s_})")
    print(f"  staging wins {sum(wins)}/{len(wins)} pairs")
