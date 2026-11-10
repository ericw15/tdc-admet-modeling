"""Proper scoring rules, interval widths, and what drives the Caco-2 calibration failure.

Two additions to RQ1b. First, coverage alone cannot rank uncertainty estimates: a model can
hit nominal coverage with needlessly wide intervals. CRPS and the negative log predictive
density score the whole predictive distribution, and mean width says what the coverage cost.

Second, RQ1b attributes the Caco-2 failure to low train/test similarity. Figure 5 shows that
similarity barely predicts absolute error on Caco-2, so the proposed chain is not established
by that figure alone. The right quantity is whether similarity drives the model's *stated*
uncertainty, and whether that stated uncertainty tracks the error it is supposed to track.
This reports all three pairwise relationships together.
"""
import sys
from pathlib import Path

import numpy as np

ADMET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADMET))
import os

os.chdir(ADMET)

from scipy import stats  # noqa: E402

UNC = ["I", "K", "U", "U0"]


def crps_gaussian(y, mu, sd):
    """Closed-form CRPS for a Gaussian predictive distribution (lower is better)."""
    sd = np.maximum(sd, 1e-12)
    z = (y - mu) / sd
    return float(np.mean(sd * (z * (2 * stats.norm.cdf(z) - 1)
                               + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))))


def nlpd_gaussian(y, mu, sd):
    """Mean negative log predictive density (lower is better)."""
    sd = np.maximum(sd, 1e-12)
    return float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + (y - mu) ** 2 / (2 * sd ** 2)))


def main():
    sys.path.insert(0, str(ADMET / "writeup"))
    import data as Dt

    for name in ("lipophilicity_astrazeneca", "caco2_wang"):
        yte = Dt.labels(name)
        print("=" * 82)
        print(f"{name}   n_test = {len(yte)}")
        print("=" * 82)

        print("  proper scoring rules on the native predictive distribution")
        print(f"    {'arm':5s} {'MAE':>7s} {'CRPS':>8s} {'NLPD':>9s} {'width95':>8s}"
              f" {'cover95':>8s} {'rho(sd,|e|)':>12s}")
        for a in UNC:
            if not (Dt.have(a, name) and Dt.have(a, name, ".sd")):
                continue
            mu, sd = Dt.preds(a, name), Dt.preds(a, name, ".sd")
            crps = float(np.mean([crps_gaussian(yte, mu[i], sd[i]) for i in range(len(mu))]))
            nlpd = float(np.mean([nlpd_gaussian(yte, mu[i], sd[i]) for i in range(len(mu))]))
            w95 = float((2 * 1.959964 * sd).mean())
            cov = float((np.abs(mu - yte) <= 1.959964 * sd).mean())
            rho = float(np.mean([stats.spearmanr(sd[i], np.abs(mu[i] - yte)).statistic
                                 for i in range(len(mu))]))
            print(f"    {a:5s} {np.abs(mu - yte).mean():7.4f} {crps:8.4f} {nlpd:9.4f}"
                  f" {w95:8.3f} {cov:8.3f} {rho:12.3f}")

        # ---- does similarity drive stated uncertainty, and does that track error? ----
        print()
        print("  similarity / stated uncertainty / error, all three pairs (Spearman, "
              "mean over seeds)")
        sim = Dt.tanimoto_max(name)
        print(f"    {'arm':5s} {'rho(sim,|e|)':>13s} {'p':>7s} {'rho(sim,sd)':>13s} {'p':>7s}"
              f" {'rho(sd,|e|)':>13s} {'p':>7s}")
        for a in ("I", "K"):
            if not (Dt.have(a, name) and Dt.have(a, name, ".sd")):
                continue
            mu, sd = Dt.preds(a, name), Dt.preds(a, name, ".sd")
            r1 = [stats.spearmanr(sim, np.abs(mu[i] - yte)) for i in range(len(mu))]
            r2 = [stats.spearmanr(sim, sd[i]) for i in range(len(mu))]
            r3 = [stats.spearmanr(sd[i], np.abs(mu[i] - yte)) for i in range(len(mu))]
            f = lambda rs: (np.mean([r.statistic for r in rs]), np.mean([r.pvalue for r in rs]))
            (a1, p1), (a2, p2), (a3, p3) = f(r1), f(r2), f(r3)
            print(f"    {a:5s} {a1:13.3f} {p1:7.3f} {a2:13.3f} {p2:7.3f} {a3:13.3f} {p3:7.3f}")
        print()
        print(f"    median max-similarity to training: {np.median(sim):.3f}")
        print()


if __name__ == "__main__":
    main()
