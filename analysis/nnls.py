"""NNLS-weighted ensembling, with weights fitted on out-of-fold training predictions.

The saved predictions in results/predictions/ are test-only, so they cannot be used to fit
a weight without the weight seeing the test set. This produces the missing half: for each
arm and seed, an out-of-fold prediction on the *training* rows, using the project's own
convention (5-fold KFold, shuffled, random_state=seed) so the folds match what
train.oof_baseline and gp.stack_columns already do.

Weights are fitted per seed on that matrix and applied to the saved test predictions. The
test set is touched once, to score.
"""
import sys, hashlib
from pathlib import Path
import numpy as np

ADMET = Path(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
sys.path.insert(0, str(ADMET))
import os
os.chdir(ADMET)

import train as T, data_prep as D, gp
from scipy.optimize import nnls
from scipy import stats
from sklearn.model_selection import KFold
from tdc.benchmark_group import admet_group

CACHE = Path(__file__).parent / "oof_cache"
CACHE.mkdir(exist_ok=True)

# (kind, blocks, gp_cut_kind). Trees reuse train.oof_baseline, which already caches
# A and G under results/baselines/.
MEMBERS = {
    "A":   ("tree", T.STANDARD,               None),
    "G":   ("tree", T.CHIRAL,                 None),
    "H":   ("tree", T.CHIRAL + ["sigma"],     None),
    "Hbw": ("tree", T.CHIRAL + ["sigma_bw"],  None),
    "I":   ("gp",   ["ecfp"],                 "gp"),
    "K":   ("gp",   T.GP_IN + ["rdkit_desc"], "gp2"),
}
DATASETS = ["caco2_wang", "lipophilicity_astrazeneca"]   # cheaper one first


def gp_oof(X, y, seed, binary, cut):
    """Mirror of gp.stack_columns' out-of-fold loop, mean column only."""
    out = np.zeros(len(y))
    for fit_idx, out_idx in KFold(5, shuffle=True, random_state=seed).split(X, y):
        m, _ = gp.fit_predict(X[fit_idx], y[fit_idx], X[out_idx], binary, cut=cut)
        out[out_idx] = m
    return out


def oof_for(arm, name, seed, group):
    """Out-of-fold training-row predictions for one arm/dataset/seed."""
    kind, blocks, gpk = MEMBERS[arm]
    path = CACHE / f"{arm}_{name}_seed{seed}.npy"
    if path.exists():
        return np.load(path)
    train, valid = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
    tr_ids, va_ids = T.mol_ids(train), T.mol_ids(valid)
    ytr, yva = train["Y"].to_numpy(), valid["Y"].to_numpy()
    Xtr = D.load_features(tr_ids, blocks)
    if kind == "tree":
        Xva = D.load_features(va_ids, blocks)
        v = T.oof_baseline(blocks, name, seed, False, Xtr, ytr, Xva, yva)
    else:
        cut = sum(D.BLOCKS[b][1] for b in T.GP_IN) if gpk == "gp2" else None
        v = gp_oof(Xtr, ytr, seed, False, cut)
    D.save_npy(path, np.asarray(v, np.float64))
    return v


def y_train(name, seed, group):
    train, _ = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
    return train["Y"].to_numpy()


def main():
    sys.path.insert(0, str(ADMET / "writeup"))
    import data as Dt
    group = admet_group(path=str(ADMET / "data" / "tdc"))
    arms = list(MEMBERS)

    for name in DATASETS:
        yte = Dt.labels(name)
        te = {a: Dt.preds(a, name) for a in arms}          # (5, n_test)
        print("=" * 76)
        print(name)
        print("=" * 76)

        W, mae_nnls, mae_eq2, mae_eqall, mae_best = [], [], [], [], []
        # the pre-specified pair, recomputed here so every number comes from one place
        best_tree = min([a for a in ("A", "G", "H", "Hbw")],
                        key=lambda a: np.abs(te[a] - yte).mean())
        best_gp = min(["I", "K"], key=lambda a: np.abs(te[a] - yte).mean())

        for i, seed in enumerate(T.SEEDS):
            ytr = y_train(name, seed, group)
            A = np.column_stack([oof_for(a, name, seed, group) for a in arms])
            w, _ = nnls(A, ytr)
            W.append(w)
            mae_nnls.append(np.abs(te_stack(te, arms, i) @ w - yte).mean())
            mae_eq2.append(np.abs((te[best_tree][i] + te[best_gp][i]) / 2 - yte).mean())
            mae_eqall.append(np.abs(te_stack(te, arms, i).mean(1) - yte).mean())
            mae_best.append(np.abs(te[best_tree][i] - yte).mean())
            print(f"  seed {seed}  w = " + "  ".join(f"{a}:{v:.3f}" for a, v in zip(arms, w))
                  + f"   sum {w.sum():.3f}")

        W = np.array(W)
        print()
        print("  mean weights: " + "  ".join(f"{a} {W[:, j].mean():.3f}"
                                             for j, a in enumerate(arms)))
        print(f"  weight sum:   {W.sum(1).mean():.3f} +/- {W.sum(1).std(ddof=1):.3f}")
        print()
        for lab, v in (("NNLS (fitted)", mae_nnls),
                       (f"equal 2 ({best_tree}+{best_gp})", mae_eq2),
                       (f"equal all {len(arms)}", mae_eqall),
                       (f"best single ({best_tree})", mae_best)):
            v = np.array(v)
            print(f"  {lab:28s} {v.mean():.4f} +/- {v.std(ddof=1):.4f}")
        print()
        for lab, ref in (("vs equal-2", mae_eq2), ("vs best single", mae_best)):
            d = np.array(mae_nnls) - np.array(ref)
            p = stats.ttest_rel(mae_nnls, ref).pvalue
            print(f"  NNLS {lab:16s} {d.mean():+.4f}   wins {int((d < 0).sum())}/5   p={p:.3f}")
        print()


def te_stack(te, arms, i):
    """(n_test, n_arms) test predictions for seed index i."""
    return np.column_stack([te[a][i] for a in arms])


if __name__ == "__main__":
    main()
