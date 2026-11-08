"""Consolidated evidence for Q1 (statistical vs ML, uncertainty) and Q2 (simulation features)."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
from pathlib import Path
from scipy import stats
sys.path.insert(0, str(_ROOT))
import train as T
from tdc.benchmark_group import admet_group

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
SEEDS = [1, 2, 3, 4, 5]
DS = ["lipophilicity_astrazeneca", "caco2_wang"]


def P(arm, name):
    ps = [T.ROOT / "results" / "predictions" / arm / f"{name}_seed{s}.npy" for s in SEEDS]
    return np.array([np.load(p) for p in ps]) if all(p.exists() for p in ps) else None


def SD(arm, name):
    ps = [T.ROOT / "results" / "predictions" / arm / f"{name}_seed{s}.sd.npy" for s in SEEDS]
    return np.array([np.load(p) for p in ps]) if all(p.exists() for p in ps) else None


Y = {n: g.get(n)["test"]["Y"].to_numpy() for n in DS}
mae = lambda p, y: np.abs(p - y).mean(1)


def row(label, arm, name, ref=None):
    p = P(arm, name)
    if p is None:
        return print(f"  {label:34s} missing")
    m = mae(p, Y[name])
    s = f"  {label:34s} {m.mean():.4f} +/- {m.std(ddof=1):.4f}"
    if ref:
        r = mae(P(ref, name), Y[name])
        d = m - r
        t, pv = stats.ttest_rel(m, r)
        s += f"   vs {ref:3s} {d.mean():+.4f}  {(d < 0).sum()}/5  p {pv:.3f}"
    print(s)


LADDER = [
    ("Q2  what each block buys  (vs the stated control; negative = helps)", None, None),
    ("A   fp + 217 descriptors (baseline)", "A", None),
    ("Zs  A staged on itself (capacity null)", "Zs", "A"),
    ("G   = A, stereo bits on", "G", "A"),
    ("--- simulation-derived blocks ---", None, None),
    ("E   + 638 one-conformer 3D desc", "E", "A"),
    ("Es  same, staged", "Es", "Zs"),
    ("F   + 36 Boltzmann xTB ensemble", "F", "A"),
    ("Fs  same, staged", "Fs", "Zs"),
    ("H   = G + 26 sigma profile + logP", "H", "G"),
    ("Hs  same, staged", "Hs", "Zs"),
    ("--- learned (non-simulation) blocks, for contrast ---", None, None),
    ("B   + CheMeleon + MoLFormer", "B", "A"),
    ("Bs  same, staged", "Bs", "Zs"),
    ("D   + 32-d supervised bottleneck", "D", "A"),
    ("Ds  same, staged", "Ds", "Zs"),
    ("--- Q1  statistical vs tree ---", None, None),
    ("I0  CatBoost, ECFP only", "I0", None),
    ("I   GP Tanimoto, ECFP only  [matched]", "I", "I0"),
    ("K   GP composite, ECFP+desc", "K", "A"),
    ("Ks  A staged on GP columns", "Ks", "Zs"),
    ("Js  A staged on Tanimoto-GP cols", "Js", "Zs"),
    ("C   ridge on embeddings only", "C", None),
    ("Cprime CatBoost on embeddings only", "Cprime", "C"),
]

for name in DS:
    print(f"\n{'='*78}\n{name}   (test MAE over 5 seeds)\n{'='*78}")
    for label, arm, ref in LADDER:
        if arm is None:
            print(f"\n{label}")
        else:
            row(label, arm, name, ref)
