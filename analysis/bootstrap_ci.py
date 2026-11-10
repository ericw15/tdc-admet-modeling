"""Molecule-level bootstrap confidence intervals for the headline contrasts.

The five-seed paired t-test asks whether an effect survives changing the training split. It
cannot ask whether the effect would survive a different set of test molecules, because all
five runs score the same fixed test set. This resamples test molecules instead, holding the
seeds fixed, and reports a 95% interval next to the seed-level p-value. The two answer
different questions and are meant to be read together.
"""
import sys
from pathlib import Path

import numpy as np

ADMET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADMET))

import train as T  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import nnls  # noqa: E402
from tdc.benchmark_group import admet_group  # noqa: E402

CACHE = Path(__file__).parent / "oof_cache"
POOL = ["A", "G", "H", "Hbw", "I", "K"]
B = 10000
RNG = np.random.default_rng(0)

# best tree / best GP as the report selects them (on test MAE)
BEST = {"lipophilicity_astrazeneca": ("Hbw", "K"), "caco2_wang": ("A", "K")}


def nnls_test(name, group, Dt):
    """(n_seeds, n_test) NNLS-blended test predictions, weights fitted per seed on OOF."""
    te = {a: Dt.preds(a, name) for a in POOL}
    out = []
    for i, seed in enumerate(T.SEEDS):
        train, _ = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
        ytr = train["Y"].to_numpy()
        A = np.column_stack([np.load(CACHE / f"{a}_{name}_seed{seed}.npy") for a in POOL])
        w, _ = nnls(A, ytr)
        out.append(np.column_stack([te[a][i] for a in POOL]) @ w)
    return np.array(out)


def boot(err_a, err_b):
    """Bootstrap over test molecules of mean|err_a| - mean|err_b|, seeds held fixed."""
    d = err_a.mean(0) - err_b.mean(0)          # per-molecule, averaged over seeds
    n = len(d)
    idx = RNG.integers(0, n, size=(B, n))
    draws = d[idx].mean(1)
    return d.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5), draws


def contrast_rows(name, Dt, group):
    """[(rq, label, diff, lo, hi, seed_p, wins)] for the headline contrasts on one dataset.

    writeup/tables.py imports this so the report and this script cannot disagree.
    """
    yte = Dt.labels(name)
    bt, bg = BEST[name]
    P = {a: Dt.preds(a, name) for a in set(POOL + ["I0"])}
    P["blend"] = (P[bt] + P[bg]) / 2
    P["nnls"] = nnls_test(name, group, Dt)

    contrasts = [
        ("RQ1a", f"GP vs tree, matched features (I vs I0)", "I", "I0"),
        ("RQ2", r"$\sigma$-profile ensemble-weighted (Hbw vs H)", "Hbw", "H"),
        ("RQ3", f"Blend of best tree and best GP vs {bt}", "blend", bt),
        ("RQ3", "NNLS weights vs equal weights", "nnls", "blend"),
        ("RQ3", f"NNLS weights vs best single arm ({bt})", "nnls", bt),
    ]
    out = []
    for rq, lab, a, b in contrasts:
        ea, eb = np.abs(P[a] - yte), np.abs(P[b] - yte)
        m, lo, hi, _ = boot(ea, eb)
        pm, pb = ea.mean(1), eb.mean(1)                    # per-seed MAE
        out.append((rq, lab, m, lo, hi, float(stats.ttest_rel(pm, pb).pvalue),
                    int((pm - pb < 0).sum())))
    return out


def main():
    import os

    os.chdir(ADMET)
    sys.path.insert(0, str(ADMET / "writeup"))
    import data as Dt

    group = admet_group(path=str(ADMET / "data" / "tdc"))

    for name in ("lipophilicity_astrazeneca", "caco2_wang"):
        print("=" * 92)
        print(f"{name}   n_test = {len(Dt.labels(name))}   bootstrap B = {B}")
        print("=" * 92)
        print(f"  {'':5s} {'contrast':44s} {'diff':>8s} {'95% CI':>19s} {'seed p':>8s} {'wins':>6s}")
        for rq, lab, m, lo, hi, p, wins in contrast_rows(name, Dt, group):
            flag = "" if lo < 0 < hi else "  *"
            print(f"  {rq:5s} {lab:44s} {m:+8.4f} [{lo:+7.4f},{hi:+7.4f}] {p:8.3f} "
                  f"{wins:4d}/5{flag}")
        print()
        print("  * = bootstrap interval excludes zero.  Negative diff favours the first arm.")
        print()


if __name__ == "__main__":
    main()
