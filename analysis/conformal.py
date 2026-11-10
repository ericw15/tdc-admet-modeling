"""Can a tree have calibrated intervals without giving up accuracy?

RQ1b compares the Gaussian process's native posterior against CatBoost's two uncertainty
mechanisms, and concludes the tree pays for usable error bars in accuracy. That compares the
specific mechanisms CatBoost ships, not the best a tree can do. A conformal wrapper is the
obvious missing baseline: it leaves the point predictions untouched and derives an interval
from held-out residuals, so by construction it costs nothing in MAE.

Calibration residuals come from the out-of-fold predictions on the training rows, which makes
this cross-conformal (the CV+ family) rather than split conformal -- the coverage guarantee is
correspondingly weaker, 1-2*alpha in the worst case.

One caveat matters more than that. Conformal coverage requires calibration and test data to be
exchangeable. The TDC test set is a scaffold split, deliberately chosen to be chemically
separated from train_val, so exchangeability does not hold here. Whether coverage survives
that shift is the actual question this script answers.
"""
import sys
from pathlib import Path

import numpy as np

ADMET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADMET))

import train as T  # noqa: E402
from scipy import stats  # noqa: E402
from tdc.benchmark_group import admet_group  # noqa: E402

CACHE = Path(__file__).parent / "oof_cache"
LEVELS = [0.50, 0.80, 0.90, 0.95]
CONF_ARMS = ["A", "G", "H", "Hbw", "I", "K"]          # arms with an OOF cache
NATIVE = ["I", "K", "U", "U0"]                        # arms with a posterior sd


def conformal_q(resid, level):
    """Finite-sample conformal quantile of |residual| at the given coverage level."""
    n = len(resid)
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return np.inf                                  # cannot certify this level with n points
    return np.sort(resid)[k - 1]


def conformal_rows(name, Dt, group):
    """{arm: (mae, {level: coverage}, mean width at 95%)} for every arm with an OOF cache.

    writeup/tables.py imports this so the report and this script cannot disagree.
    """
    yte = Dt.labels(name)
    out = {}
    for a in CONF_ARMS:
        if not all((CACHE / f"{a}_{name}_seed{s}.npy").exists() for s in T.SEEDS):
            continue
        te = Dt.preds(a, name)
        cov = {L: [] for L in LEVELS}
        w95 = []
        for i, seed in enumerate(T.SEEDS):
            train, _ = group.get_train_valid_split(benchmark=name, split_type="default",
                                                   seed=seed)
            resid = np.abs(np.load(CACHE / f"{a}_{name}_seed{seed}.npy")
                           - train["Y"].to_numpy())
            err = np.abs(te[i] - yte)
            for L in LEVELS:
                q = conformal_q(resid, L)
                cov[L].append(float((err <= q).mean()))
                if L == 0.95:
                    w95.append(2 * q)
        out[a] = (float(np.abs(te - yte).mean()),
                  {L: float(np.mean(v)) for L, v in cov.items()},
                  float(np.mean(w95)))
    return out


def main():
    import os

    os.chdir(ADMET)
    sys.path.insert(0, str(ADMET / "writeup"))
    import data as Dt

    group = admet_group(path=str(ADMET / "data" / "tdc"))

    for name in ("lipophilicity_astrazeneca", "caco2_wang"):
        yte = Dt.labels(name)
        print("=" * 90)
        print(f"{name}   n_test = {len(yte)}")
        print("=" * 90)

        # ---------- native intervals, where the arm supplies a posterior sd ----------
        print("  native intervals (mean +/- z*sd)")
        print(f"    {'arm':5s} {'MAE':>7s} {'cover50':>8s} {'cover80':>8s} {'cover90':>8s}"
              f" {'cover95':>8s} {'width95':>8s}")
        native_rows = {}
        for a in NATIVE:
            if not Dt.have(a, name) or not Dt.have(a, name, ".sd"):
                continue
            mu, sd = Dt.preds(a, name), Dt.preds(a, name, ".sd")
            mae = np.abs(mu - yte).mean()
            cov = {L: float((np.abs(mu - yte) <= stats.norm.ppf(0.5 + L / 2) * sd).mean())
                   for L in LEVELS}
            w95 = float((2 * stats.norm.ppf(0.975) * sd).mean())
            native_rows[a] = (mae, cov, w95)
            print(f"    {a:5s} {mae:7.4f} {cov[0.50]:8.3f} {cov[0.80]:8.3f} {cov[0.90]:8.3f}"
                  f" {cov[0.95]:8.3f} {w95:8.3f}")

        # ---------- conformal intervals from out-of-fold residuals ----------
        print()
        print("  cross-conformal intervals from OOF training residuals (point predictions "
              "unchanged)")
        print(f"    {'arm':5s} {'MAE':>7s} {'cover50':>8s} {'cover80':>8s} {'cover90':>8s}"
              f" {'cover95':>8s} {'width95':>8s}")
        conf_rows = conformal_rows(name, Dt, group)
        for a, (mae, c, w95) in conf_rows.items():
            print(f"    {a:5s} {mae:7.4f} {c[0.50]:8.3f} {c[0.80]:8.3f} {c[0.90]:8.3f}"
                  f" {c[0.95]:8.3f} {w95:8.3f}")

        # ---------- the claim under test ----------
        print()
        best_tree = min([a for a in ("A", "G", "H", "Hbw") if a in conf_rows],
                        key=lambda a: conf_rows[a][0])
        if "U" in native_rows:
            u_mae = native_rows["U"][0]
            t_mae = conf_rows[best_tree][0]
            print(f"  accuracy cost of CatBoost's own uncertainty head:")
            print(f"    best tree {best_tree} MAE {t_mae:.4f} -> U MAE {u_mae:.4f}"
                  f"   ({(u_mae - t_mae) / t_mae:+.1%})")
            print(f"    conformal {best_tree}: MAE {t_mae:.4f} unchanged, "
                  f"95% coverage {conf_rows[best_tree][1][0.95]:.3f}, "
                  f"width {conf_rows[best_tree][2]:.3f}")
        if "I" in native_rows:
            print(f"    GP I native:  MAE {native_rows['I'][0]:.4f}, "
                  f"95% coverage {native_rows['I'][1][0.95]:.3f}, "
                  f"width {native_rows['I'][2]:.3f}")
        print()


if __name__ == "__main__":
    main()
