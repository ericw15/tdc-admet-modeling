"""Main-text figures. Every number comes from results/ via data.py."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
import data as Dt
from style import OKABE_ITO, WIDTH, MUTED, INK, finish

# Fixed slot per signal, assigned once and never recycled across figures, so a colour
# means the same model wherever it appears.
SIGNALS = [("I", "GP, Tanimoto", OKABE_ITO[0]),
           ("K", "GP, composite", OKABE_ITO[1]),
           ("U", "CatBoost, Gaussian head", OKABE_ITO[2]),
           ("U0", "CatBoost, virtual ensembles", OKABE_ITO[3]),
           ("A_spread", "Seed spread (free baseline)", OKABE_ITO[4])]


def uncertainty(name):
    """(label, colour, predictions, sd) for every uncertainty signal we have."""
    out = []
    for arm, lab, c in SIGNALS:
        if arm == "A_spread":
            p = Dt.preds("A", name)
            out.append((lab, c, p, np.repeat(p.std(0, ddof=1)[None], len(Dt.SEEDS), 0)))
        elif Dt.have(arm, name, ".sd"):
            out.append((lab, c, Dt.preds(arm, name), Dt.preds(arm, name, ".sd")))
    return out


def f1_calibration():
    """Observed coverage against nominal. The diagonal is perfect calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
    nominal = np.linspace(0.02, 0.98, 49)
    z = norm.ppf(0.5 + nominal / 2)
    for ax, name in zip(axes, Dt.DATASETS):
        y = Dt.labels(name)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1,
                label="Perfect calibration" if name == Dt.DATASETS[0] else None)
        for lab, c, p, sd in uncertainty(name):
            err = np.abs(p - y)
            obs = [np.mean(err <= zi * sd) for zi in z]
            ax.plot(nominal, obs, color=c,
                    label=lab if name == Dt.DATASETS[0] else None, zorder=2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Nominal coverage", title=Dt.NICE[name])
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed coverage")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=3)
    finish(fig, Dt.FIGS / "f1_calibration.pdf")


def f2_discrimination():
    """Does a bigger predicted sd actually mean a bigger error?"""
    # Plotted relative to each signal's own lowest-uncertainty quintile: the question is
    # whether a larger predicted sd means a larger error, which is the slope, not the level.
    # Absolute MAE differs several-fold between these models and would bury it.
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    for ax, name in zip(axes, Dt.DATASETS):
        y = Dt.labels(name)
        ax.axhline(1.0, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1,
                   label="No discrimination" if name == Dt.DATASETS[0] else None)
        for lab, c, p, sd in uncertainty(name):
            u, e = sd.mean(0), np.abs(p.mean(0) - y)
            q = np.quantile(u, [0.2, 0.4, 0.6, 0.8])
            bins = np.array([e[(u >= lo) & (u < hi)].mean()
                             for lo, hi in zip([-np.inf, *q], [*q, np.inf])])
            ax.plot(range(1, 6), bins / bins[0], color=c, marker="o", zorder=2,
                    label=lab if name == Dt.DATASETS[0] else None)
        ax.set(xlabel="Predicted-uncertainty quintile", xticks=range(1, 6),
               title=Dt.NICE[name])
    axes[0].set_ylabel("Test MAE, relative to\nlowest-uncertainty quintile")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    finish(fig, Dt.FIGS / "f2_discrimination.pdf")


CONTRASTS = [
    ("GP vs tree, identical features", "I", "I0", "rq1"),
    ("3D descriptors added", "E", "A", "rq2"),
    ("xTB ensemble added", "F", "A", "rq2"),
    ("$\\sigma$-profile added", "H", "G", "rq2"),
    ("$\\sigma$-profile, ensemble-weighted", "Hbw", "H", "rq2"),
]


def f3_effects():
    """Paired differences with 95% intervals, against the stated control."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    tcrit = stats.t.ppf(0.975, len(Dt.SEEDS) - 1)
    for ax, name in zip(axes, Dt.DATASETS):
        rows = []
        for lab, arm, ref, grp in CONTRASTS:
            if Dt.have(arm, name) and Dt.have(ref, name):
                rows.append((lab, Dt.mae(arm, name) - Dt.mae(ref, name), grp))
        # RQ3: the pre-specified blend, best tree arm with best GP arm
        trees = [a for a in ("A", "B", "Cprime", "F", "G", "H", "Hbw", "U0") if Dt.have(a, name)]
        best = min(trees, key=lambda a: Dt.mae(a, name).mean())
        gp = min([a for a in ("I", "K") if Dt.have(a, name)],
                 key=lambda a: Dt.mae(a, name).mean())
        blend = np.abs((Dt.preds(best, name) + Dt.preds(gp, name)) / 2
                       - Dt.labels(name)).mean(1)
        # Both panels share one set of y labels, so this row's label must not name arms:
        # the best tree differs by dataset (Hbw on lipophilicity, A on Caco-2).
        rows.append(("Blend of best tree + best GP", blend - Dt.mae(best, name), "rq3"))

        # One ink colour throughout: the row label already says which contrast this is,
        # and a second colour encoding here would clash with the per-model slots elsewhere.
        ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
        for i, (lab, d, grp) in enumerate(rows):
            ci = tcrit * d.std(ddof=1) / np.sqrt(len(d))
            ax.errorbar(d.mean(), i, xerr=ci, fmt="o", color=OKABE_ITO[0],
                        capsize=2.5, lw=1.4, zorder=3)
        ax.set(yticks=range(len(rows)), ylim=(-0.6, len(rows) - 0.4),
               title=Dt.NICE[name],
               xlabel="Change in test MAE\n(negative favours the addition)")
        ax.set_yticklabels([r[0] for r in rows])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        if ax is axes[1]:
            ax.tick_params(labelleft=False)
    finish(fig, Dt.FIGS / "f3_effects.pdf")


if __name__ == "__main__":
    Dt.FIGS.mkdir(parents=True, exist_ok=True)
    f1_calibration(); f2_discrimination(); f3_effects()
