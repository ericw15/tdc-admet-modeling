"""Appendix EDA figures: what the two endpoints look like before any model touches them."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
import data as Dt
from style import OKABE_ITO, WIDTH, MUTED, finish

PAIR = [OKABE_ITO[0], OKABE_ITO[1]]       # one slot per endpoint, fixed across the appendix
UNITS = {"lipophilicity_astrazeneca": "logD$_{7.4}$",
         "caco2_wang": "log $P_\\mathrm{app}$ (cm/s)"}


def a1_labels():
    """Label distributions, with the shake-flask working range marked on lipophilicity."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for ax, name, c in zip(axes, Dt.DATASETS, PAIR):
        y = Dt.labels(name)
        ax.hist(y, bins=40, color=c, edgecolor="white", linewidth=0.4)
        if name == "lipophilicity_astrazeneca":
            for v in (-1, 5):                       # shake-flask saturates outside this
                ax.axvline(v, color=MUTED, lw=1.0, ls=(0, (4, 3)))
            ax.text(5.05, ax.get_ylim()[1] * 0.92, "assay range", color=MUTED,
                    fontsize=7.5, ha="left", va="top")
        ax.set(xlabel=UNITS[name], title=f"{Dt.NICE[name]}  ($n={len(y)}$ test)")
    axes[0].set_ylabel("Test molecules")
    finish(fig, Dt.FIGS / "a1_labels.pdf")


def a2_similarity():
    """How close the test molecules sit to anything the model was trained on."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharex=True)
    for ax, name, c in zip(axes, Dt.DATASETS, PAIR):
        t = Dt.tanimoto_max(name)
        ax.hist(t, bins=np.linspace(0, 1, 41), color=c, edgecolor="white", linewidth=0.4)
        ax.axvline(np.median(t), color=MUTED, lw=1.2)
        ax.text(np.median(t) + 0.02, ax.get_ylim()[1] * 0.9,
                f"median {np.median(t):.3f}", color=MUTED, fontsize=7.5, va="top")
        ax.set(xlabel="Max Tanimoto to any training molecule", title=Dt.NICE[name])
    axes[0].set_ylabel("Test molecules")
    finish(fig, Dt.FIGS / "a2_similarity.pdf")


def a3_error_vs_similarity():
    """Does being far from the training set predict a larger error?"""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for ax, name, c in zip(axes, Dt.DATASETS, PAIR):
        t = Dt.tanimoto_max(name)
        e = np.abs(Dt.preds("A", name).mean(0) - Dt.labels(name))
        q = np.quantile(t, [0.2, 0.4, 0.6, 0.8])
        bins = [e[(t >= lo) & (t < hi)].mean() for lo, hi in zip([-np.inf, *q], [*q, np.inf])]
        ax.plot(range(1, 6), bins, color=c, marker="o")
        rho = stats.spearmanr(t, e)
        ax.set(xlabel="Max-Tanimoto quintile (low $\\to$ high similarity)",
               xticks=range(1, 6),
               title=f"{Dt.NICE[name]}\n$\\rho={rho.statistic:+.3f}$, $p={rho.pvalue:.1e}$")
    axes[0].set_ylabel("Test MAE, arm A")
    finish(fig, Dt.FIGS / "a3_error_vs_similarity.pdf")


def a4_residuals():
    """Residual tails: one endpoint is heavy, the other is not."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ax, name, c in zip(axes, Dt.DATASETS, PAIR):
        r = Dt.preds("A", name).mean(0) - Dt.labels(name)
        z = (r - r.mean()) / r.std()
        stats.probplot(z, dist="norm", plot=None)
        osm, osr = stats.probplot(z, dist="norm", fit=False)
        lim = max(abs(osm).max(), abs(osr).max()) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.plot(osm, osr, ls="none", marker="o", ms=2.2, color=c, alpha=0.75)
        ax.set(xlabel="Normal quantile", xlim=(-lim, lim), ylim=(-lim, lim),
               title=f"{Dt.NICE[name]}\nexcess kurtosis {stats.kurtosis(r):+.2f}")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Standardised residual")
    finish(fig, Dt.FIGS / "a4_residuals.pdf")


def a5_descriptor_spectrum():
    """Effective dimensionality of the descriptor block, well below its nominal 217."""
    import data_prep as D
    import train as T
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for name, c in zip(Dt.DATASETS, PAIR):
        tr = Dt.group().get(name)["train_val"]
        X = D.load_features(T.mol_ids(tr), ["rdkit_desc"]).astype(np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
        X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
        lam = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1]
        lam = np.clip(lam, 0, None)
        pr = lam.sum() ** 2 / (lam ** 2).sum()        # participation ratio
        ax.plot(np.arange(1, len(lam) + 1), np.cumsum(lam) / lam.sum(), color=c,
                label=f"{Dt.NICE[name].split(' (')[0]} (PR {pr:.1f})")
    ax.set(xlabel="Principal component", ylabel="Cumulative variance",
           xlim=(1, 217), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    finish(fig, Dt.FIGS / "a5_descriptor_spectrum.pdf")




# Two molecules chosen from the lipophilicity training set: one with no rotatable bonds,
# where the ensemble has a single member and the two blocks must agree exactly, and one
# flexible enough that reweighting moves real surface area between bins.
SIGMA_RIGID = "c1cnc2cccnc2c1"
SIGMA_FLEX = "CN(C)CC(O)COc1ccc(Nc2cc(N(CCC#N)c3cc(Cl)ccc3Cl)ncn2)cc1"


def a6_sigma_profile():
    """What ensemble weighting does to a sigma-profile, on a rigid and a flexible molecule."""
    import data_prep as D
    import train as T
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    df = Dt.group().get("lipophilicity_astrazeneca")["train_val"]
    smiles = df["Drug"].tolist()
    S = D.load_features(T.mol_ids(df), ["sigma"])
    B = D.load_features(T.mol_ids(df), ["sigma_bw"])

    edges = D.SIGMA_EDGES
    centres = (edges[:-1] + edges[1:]) / 2
    w = (edges[1] - edges[0]) * 0.9

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharex=True)
    for ax, smi, title in ((axes[0], SIGMA_RIGID, "Rigid"),
                           (axes[1], SIGMA_FLEX, "Flexible")):
        i = smiles.index(smi)
        rot = Descriptors.NumRotatableBonds(Chem.MolFromSmiles(smi))
        ax.bar(centres, S[i, :24], width=w, color=OKABE_ITO[0], alpha=0.55,
               edgecolor="none", label="single conformer")
        ax.step(centres, B[i, :24], where="mid", color=OKABE_ITO[1], lw=1.6,
                label="ensemble-weighted")
        ax.set(xlabel="Screening charge $\\sigma$ (e)",
               title=f"{title}: {rot} rotatable bond{'' if rot == 1 else 's'}")
    axes[0].set_ylabel("Surface area (\u00c5$^2$)")
    axes[1].legend(loc="upper right")
    finish(fig, Dt.FIGS / "a6_sigma_profile.pdf")


if __name__ == "__main__":
    Dt.FIGS.mkdir(parents=True, exist_ok=True)
    a1_labels()
    a2_similarity()
    a4_residuals()
    a5_descriptor_spectrum()
    a6_sigma_profile()
