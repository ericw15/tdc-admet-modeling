"""Would out-of-fold selection have chosen the same ensemble members as test MAE?

The RQ3 blend picks the best tree arm and the best Gaussian-process arm, and those two were
identified from single-arm test MAEs. That is selection on the test set, even though no
combination was scored before the pair was fixed. This repeats the choice using only
out-of-fold predictions on the training rows -- the cache analysis/nnls.py already built --
and reports whether the same arms come out.
"""
import sys
from pathlib import Path

import numpy as np

ADMET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADMET))
import os

os.chdir(ADMET)

import train as T  # noqa: E402
from tdc.benchmark_group import admet_group  # noqa: E402

CACHE = Path(__file__).parent / "oof_cache"
ARMS = ["A", "G", "H", "Hbw", "I", "K"]
TREES = ["A", "G", "H", "Hbw"]
GPS = ["I", "K"]
DATASETS = ["lipophilicity_astrazeneca", "caco2_wang"]


def oof(arm, name, seed):
    return np.load(CACHE / f"{arm}_{name}_seed{seed}.npy")


def y_train(name, seed, group):
    train, _ = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
    return train["Y"].to_numpy()


def main():
    sys.path.insert(0, str(ADMET / "writeup"))
    import data as Dt

    group = admet_group(path=str(ADMET / "data" / "tdc"))

    for name in DATASETS:
        yte = Dt.labels(name)
        te = {a: Dt.preds(a, name) for a in ARMS}
        test_mae = {a: np.abs(te[a] - yte).mean() for a in ARMS}

        # out-of-fold MAE, averaged over the five seeds
        oof_mae = {}
        for a in ARMS:
            v = []
            for s in T.SEEDS:
                ytr = y_train(name, s, group)
                v.append(np.abs(oof(a, name, s) - ytr).mean())
            oof_mae[a] = float(np.mean(v))

        best_tree_te = min(TREES, key=lambda a: test_mae[a])
        best_gp_te = min(GPS, key=lambda a: test_mae[a])
        best_tree_oof = min(TREES, key=lambda a: oof_mae[a])
        best_gp_oof = min(GPS, key=lambda a: oof_mae[a])

        print("=" * 78)
        print(name)
        print("=" * 78)
        print(f"  {'arm':5s} {'OOF MAE':>10s} {'test MAE':>10s}   {'OOF rank':>8s} {'test rank':>9s}")
        o_rank = {a: i + 1 for i, a in enumerate(sorted(ARMS, key=lambda a: oof_mae[a]))}
        t_rank = {a: i + 1 for i, a in enumerate(sorted(ARMS, key=lambda a: test_mae[a]))}
        for a in ARMS:
            print(f"  {a:5s} {oof_mae[a]:10.4f} {test_mae[a]:10.4f}   "
                  f"{o_rank[a]:8d} {t_rank[a]:9d}")

        agree_t = "SAME" if best_tree_oof == best_tree_te else "DIFFERS"
        agree_g = "SAME" if best_gp_oof == best_gp_te else "DIFFERS"
        print()
        print(f"  best tree  -- by OOF: {best_tree_oof:4s}  by test: {best_tree_te:4s}   {agree_t}")
        print(f"  best GP    -- by OOF: {best_gp_oof:4s}  by test: {best_gp_te:4s}   {agree_g}")

        # what each choice costs on the test set
        def blend_mae(t, g):
            return float(np.abs((te[t] + te[g]) / 2 - yte).mean())

        m_te = blend_mae(best_tree_te, best_gp_te)
        m_oof = blend_mae(best_tree_oof, best_gp_oof)
        print(f"  blend chosen on test ({best_tree_te}+{best_gp_te}): {m_te:.4f}")
        print(f"  blend chosen on OOF  ({best_tree_oof}+{best_gp_oof}): {m_oof:.4f}"
              f"   penalty {m_oof - m_te:+.4f}")

        # rank correlation between the two orderings
        from scipy import stats
        rho = stats.spearmanr([oof_mae[a] for a in ARMS], [test_mae[a] for a in ARMS]).statistic
        print(f"  Spearman rank correlation, OOF vs test ordering: {rho:+.3f}")
        print()


if __name__ == "__main__":
    main()
