"""Train the ablation arms on the TDC ADMET benchmarks (5 seeds each) and score them.

    A   CatBoost on fingerprints + descriptors
    B   CatBoost on fingerprints + descriptors + CheMeleon + MoLFormer embeddings
    C   ridge / logistic regression on the embeddings only
    C'  CatBoost on the embeddings only
    D   CatBoost on fingerprints + descriptors + a 32-d supervised bottleneck
        trained on the embeddings (see head.py)
    E   CatBoost on fingerprints + descriptors + 638 single-conformer 3D descriptors
    F   CatBoost on fingerprints + descriptors + 36 columns of Boltzmann-weighted
        conformer-ensemble shape and GFN2-xTB electronic structure
    G   arm A with stereochemistry switched on in the ECFP block (the only
        difference from A; Avalon and ErG are stereo-blind regardless)
    H   arm G + a 26-column crude COSMO-RS sigma-profile (surface area
        histogrammed by GFN2-xTB partial charge) and an ALPB transfer logP
    Hbw arm H with the same 26 columns computed over the MMFF conformer ensemble
        instead of one ETKDG conformer, the transfer term being a per-phase
        ensemble free energy. H vs Hbw is the cost of the single-conformer
        shortcut, with nothing else changed.
    I   exact Gaussian process with the Tanimoto kernel on the ECFP block alone
        (see gp.py): the only arm that is not tree-based, and the only one that
        reports a predictive standard deviation
    I0  feature-matched control for I: CatBoost on the same ECFP block alone
    J   arm A plus two out-of-fold stacking columns from the GP -- its posterior
        mean and its posterior sd -- so the trees can weigh the GP per molecule
    K   arm I with a composite kernel: Tanimoto on the ECFP bits plus an RBF on
        the 217 RDKit descriptors, which the Tanimoto kernel alone cannot accept
    U   arm A's features with CatBoost's own uncertainty: an RMSEWithUncertainty
        Gaussian head (a mean and a log variance per row) read out through virtual
        ensembles, so the predictive sd carries both data and knowledge uncertainty
    U0  control for U: arm A's RMSE objective untouched, virtual ensembles only, so
        the sd is knowledge uncertainty alone. U vs U0 separates what the Gaussian
        head buys from what the ensemble spread buys, and prices any accuracy cost.

    Bs Ds Es Fs Hs
        the same features as B/D/E/F/H, fitted in two stages instead of concatenated:
        the standard block first, then its out-of-fold residual boosted on the extra
        block alone, so the extra block never competes for splits.

    uv run python train.py                       # all arms, all datasets, seeds 1-5
    uv run python train.py --arms A B --datasets caco2_wang herg
    uv run python train.py summary               # results/summary.csv
    uv run python train.py --arms A --results results-alt    # write elsewhere, compare later

Interruptible: each (arm, dataset, seed) saves its test predictions and is skipped on rerun.

Two measured facts about the training objective, recorded so neither is "fixed" again.

1.  TDC scores caco2, lipophilicity, solubility, ppbr and ld50 on MAE, and CatBoost is
    left on its default RMSE anyway, because training on MAE scores worse on MAE.

    Full pipeline, 5 seeds, lipophilicity: arm A 0.5025 -> 0.5486 (+0.046), Zs 0.4942 ->
    0.5090 (+0.015), Ks 0.4816 -> 0.4973 (+0.016), with 0 of 5 seeds favouring the MAE
    objective in any arm. Caco-2 is neutral (Ks +0.0025, p 0.56), which fits its
    near-Gaussian residuals -- excess kurtosis -0.33, so there is no tail to protect.

    It is not a tuning artefact. At matched budget on arm A -- 6000 iterations, early
    stopping 200, every fit selected on validation MAE, learning rate set explicitly --
    best-against-best over lr 0.03/0.06/0.12 gives RMSE 0.4896 / 0.4962 against MAE
    0.5258 / 0.5360 on seeds 1 and 2. Nor is MAE starved: it converges at 1000-2900 trees
    of 6000 while RMSE runs to the cap. Huber:delta=1 lands between the two and was within
    noise of RMSE on these two seeds (0.4995 / 0.4917).

    The gradient of |r| is sign(r), so a row missed by 0.1 and a row missed by 3 push split
    selection equally hard. The fits settle on a more compressed predictor: prediction sd
    0.80-0.85 against RMSE's 0.88-0.90, with y at 1.187.

2.  The default 1000-iteration cap binds, and costs more than most of the arm-to-arm
    differences measured here. Arm A's best_iteration_ is 996 of 1000 -- it stops because
    it runs out of trees, not because validation says to. At lr 0.03 with 6000 iterations
    the same arm scores 0.4896 on seed 1 against 0.5032 at the default: -0.013 from the cap
    alone, against -0.0126 for the Ks-vs-Zs gap the composite-kernel result rests on.
    Every arm on record was trained against this cap. Measured on two seeds only.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tdc.benchmark_group import admet_group

import data_prep as D
import gp
import head

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SEEDS = [1, 2, 3, 4, 5]
STANDARD = ["ecfp", "avalon", "erg", "rdkit_desc"]
EMBEDDINGS = ["chemeleon", "molformer"]
CHIRAL = ["ecfp_chiral", "avalon", "erg", "rdkit_desc"]
GP_IN = ["ecfp"]   # the Tanimoto kernel needs binary features
# What each GP-backed stacking arm feeds the kernel. "gp2" adds the descriptors the plain
# Tanimoto kernel cannot accept, which the composite kernel handles with an added RBF.
GP_STACK = {"gp": GP_IN, "gp2": GP_IN + ["rdkit_desc"]}
ARMS = {
    "A": (STANDARD, "catboost"),
    "B": (STANDARD + EMBEDDINGS, "catboost"),
    "C": (EMBEDDINGS, "linear"),
    "Cprime": (EMBEDDINGS, "catboost"),
    "D": (STANDARD, "head"),
    "E": (STANDARD + ["desc3d"], "catboost"),
    "F": (STANDARD + ["geom"], "catboost"),
    "G": (CHIRAL, "catboost"),
    "H": (CHIRAL + ["sigma"], "catboost"),
    "Hbw": (CHIRAL + ["sigma_bw"], "catboost"),
    "I": (["ecfp"], "gp"),          # Tanimoto needs binary features: fingerprint blocks only
    # Feature-matched control for I: the same 1024 bits, the usual tree model. Arm A also
    # carries 217 descriptors and two more fingerprint blocks, so I vs A alone cannot say
    # whether the GP loses on inductive bias or just on columns. I vs I0 can.
    "I0": (["ecfp"], "catboost"),
    "J": (STANDARD, "gpstack"),
    "K": (GP_IN + ["rdkit_desc"], "gp2"),
    "U": (STANDARD, "catboostu"),
    "U0": (STANDARD, "catboostv"),
}

# Staged arms: fit the base block, then boost its out-of-fold residual on the extra block
# alone. Same features as the concatenated arm they mirror; only the fitting order differs.
# Parked, not deleted: these arms stay defined and their predictions stay in results/, they
# are just out of the default run while the project narrows to three questions -- whether a
# statistical model matches the tree and what it says about uncertainty (A I I0 K U U0),
# what simulation buys as features (A F G H), and the original embeddings ablation
# (A B C Cprime). The staged family is parked because staged-vs-plain is confounded with
# tree count; D/Ds and E/Es because neither ever helped. Name one explicitly to run it.
PARKED = {"D", "Ds", "E", "Es", "J", "Js", "Bs", "Fs", "Hs", "Ks", "Zs", "Ns"}
OOF_FOLDS = 5
# CatBoost's stopping, made explicit rather than left to defaults. These are the values
# that produced everything in results/, so new arms stay comparable with the table.
# Two things to know before changing them:
#   * ITERATIONS binds. Arm A stops at ~996 of 1000 -- it runs out of trees rather than
#     being stopped by validation -- and a staged arm fits two models, so it gets up to
#     2000 where a plain arm gets 1000. That makes staged-vs-plain partly a compute
#     comparison. _check_stopped prints a warning whenever a fit ends this way.
#   * ITERATIONS is not an inert ceiling: CatBoost picks learning_rate from it. On
#     lipophilicity, 1000 -> lr 0.060, 6000 -> 0.020, 20000 -> 0.0097. So raising it
#     changes the step size too, and any before/after comparison confounds the two.
ITERATIONS = 1000
EARLY_STOP = 100
STAGED = {
    "Bs": (STANDARD, EMBEDDINGS),
    "Ds": (STANDARD, "head"),
    "Es": (STANDARD, ["desc3d"]),
    "Fs": (STANDARD, ["geom"]),
    "Hs": (CHIRAL, ["sigma"]),
    # Controls for the staged arms. Zs gives stage 2 the SAME features as the base, so it
    # adds trees and the train/test baseline mismatch but no new information at all. Ns
    # gives stage 2 a block of Bs's exact shape and density with the rows permuted, so the
    # signal is gone. If either beats A, the staged gains are an artifact of the structure.
    "Js": (STANDARD, "gp"),
    "Ks": (STANDARD, "gp2"),
    "Zs": (STANDARD, STANDARD),
    "Ns": (STANDARD, ("shuffle", EMBEDDINGS)),
}


def mol_ids(df):
    ids = dict(zip(pd.read_csv(D.OUT / "molecules.csv")["smiles"], range(10**9)))
    return pd.DataFrame({"mol_id": [ids.get(D.canonical(s), -1) for s in df["Drug"]]})


def fit_predict(kind, binary, seed, Xtr, ytr, Xva, yva, Xte):
    """Test predictions, and a predictive standard deviation for the models that have one."""
    if kind in ("gp", "gp2"):
        # The marginal likelihood fixes the hyperparameters, so the validation fold is unused.
        cut = sum(D.BLOCKS[b][1] for b in GP_IN) if kind == "gp2" else None
        return gp.fit_predict(Xtr, ytr, Xte, binary, cut=cut)
    if kind in ("catboostu", "catboostv"):
        if binary:
            raise ValueError(f"{kind} is regression-only; CatBoost has no uncertainty "
                             f"head for a classifier")
        # RMSEWithUncertainty fits a Gaussian head -- a mean and a log variance per row.
        # virtual_ensembles_predict returns [mean, knowledge var, data var] for that loss
        # and [mean, knowledge var] for an ordinary one, so the predictive sd is the root
        # of whichever variances are present. Columns verified against synthetic noise.
        full = kind == "catboostu"
        model = CatBoostRegressor(random_seed=seed, verbose=0, iterations=ITERATIONS,
                                  early_stopping_rounds=EARLY_STOP, use_best_model=True,
                                  posterior_sampling=True,
                                  loss_function="RMSEWithUncertainty" if full else "RMSE")
        model.fit(Xtr, ytr, eval_set=(Xva, yva))
        _check_stopped(model, kind)
        u = model.virtual_ensembles_predict(Xte, prediction_type="TotalUncertainty",
                                            virtual_ensembles_count=10)
        return u[:, 0], np.sqrt(u[:, 1:].sum(1))
    if kind == "catboost":
        model = _new(binary, seed)
        model.fit(Xtr, ytr, eval_set=(Xva, yva))
        _check_stopped(model, "plain fit")
    else:
        head = LogisticRegressionCV(Cs=10, max_iter=5000) if binary else RidgeCV(alphas=np.logspace(-2, 5, 15))
        model = make_pipeline(SimpleImputer(), StandardScaler(), head)
        model.fit(Xtr, ytr)
    return (model.predict_proba(Xte)[:, 1] if binary else model.predict(Xte)), None



def _new(binary, seed):
    # The objective stays on CatBoost's default -- RMSE for regression -- even on the five
    # endpoints TDC scores with MAE. Training on MAE is measurably worse on MAE; the module
    # docstring has the numbers. Read it before "fixing" this.
    cls = CatBoostClassifier if binary else CatBoostRegressor
    return cls(random_seed=seed, verbose=0, iterations=ITERATIONS,
               early_stopping_rounds=EARLY_STOP, use_best_model=True)


def _check_stopped(model, where):
    """Warn when the ceiling, not validation, ended a fit -- see the note on ITERATIONS."""
    if model.tree_count_ >= ITERATIONS:
        print(f"       WARNING {where}: reached the {ITERATIONS}-iteration ceiling, so early "
              f"stopping never fired and this fit is capacity-limited", flush=True)


def _raw(model, X):
    return model.predict(X, prediction_type="RawFormulaVal")


def oof_baseline(blocks, name, seed, binary, Xtr, ytr, Xva, yva):
    """Out-of-fold base-model predictions for the training rows.

    Stage 2 must never see a residual the base model already fit on that row, or it learns
    the base model's training noise instead of what the base model genuinely missed.
    """
    tag = hashlib.sha256("|".join(blocks).encode()).hexdigest()[:8]
    path = RES / "baselines" / f"{name}_seed{seed}_{tag}.npy"
    if path.exists():
        return np.load(path)
    btr = np.zeros(len(ytr), dtype=np.float64)
    splitter = StratifiedKFold if binary else KFold
    for fit_idx, out_idx in splitter(OOF_FOLDS, shuffle=True, random_state=seed).split(Xtr, ytr):
        m = _new(binary, seed)
        m.fit(Xtr[fit_idx], ytr[fit_idx], eval_set=(Xva, yva))
        _check_stopped(m, "oof baseline")
        btr[out_idx] = _raw(m, Xtr[out_idx])
    D.save_npy(path, btr)
    return btr


def fit_staged(binary, seed, name, base_blocks, Xb, Xe, ytr, yva):
    """Base block first, then boost its out-of-fold residual on the extra block alone.

    Concatenating lets the extra block win splits during tree induction, which boosting has
    no backward pass to undo. Staged, the extra block never competes with the base features:
    it only sees what the base model left, and stage 2's early stopping floors the result at
    the base model's own performance.
    """
    (Xtr_b, Xva_b, Xte_b), (Xtr_e, Xva_e, Xte_e) = Xb, Xe
    base = _new(binary, seed)
    base.fit(Xtr_b, ytr, eval_set=(Xva_b, yva))
    _check_stopped(base, "stage1")
    btr = oof_baseline(base_blocks, name, seed, binary, Xtr_b, ytr, Xva_b, yva)
    bva, bte = _raw(base, Xva_b), _raw(base, Xte_b)
    top = _new(binary, seed)
    top.fit(Pool(Xtr_e, ytr, baseline=btr), eval_set=Pool(Xva_e, yva, baseline=bva))
    _check_stopped(top, "stage2")
    raw = bte + _raw(top, Xte_e)
    imp = (f"  importances {np.round(top.get_feature_importance(), 1)}"
           if Xtr_e.shape[1] <= 8 else "")
    print(f"       stage2 kept {top.tree_count_:4d} trees{imp}", flush=True)
    return 1.0 / (1.0 + np.exp(-raw)) if binary else raw


def _run_plain(group, arm, name, binary, te_ids):
    blocks, kind = ARMS[arm]
    Xte = D.load_features(te_ids, blocks)
    Ete = D.load_features(te_ids, EMBEDDINGS) if kind == "head" else None
    Gte = D.load_features(te_ids, GP_IN) if kind == "gpstack" else None
    for seed in SEEDS:
        out = RES / "predictions" / arm / f"{name}_seed{seed}.npy"
        if out.exists():
            continue
        train, valid = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
        t = time.time()
        tr_ids, va_ids = mol_ids(train), mol_ids(valid)
        Xtr, Xva = D.load_features(tr_ids, blocks), D.load_features(va_ids, blocks)
        ytr, yva = train["Y"].to_numpy(), valid["Y"].to_numpy()
        Xte_seed, fit_kind = Xte, kind
        if kind in ("head", "gpstack"):
            B = (head.bottleneck(D.load_features(tr_ids, EMBEDDINGS), ytr,
                                 D.load_features(va_ids, EMBEDDINGS), yva, Ete, binary, seed)
                 if kind == "head" else
                 gp.stack_columns(D.load_features(tr_ids, GP_IN), ytr,
                                  D.load_features(va_ids, GP_IN), Gte, seed, binary))
            Xtr, Xva, Xte_seed = (np.hstack(p) for p in zip((Xtr, Xva, Xte), B))
            fit_kind = "catboost"
        pred, sd = fit_predict(fit_kind, binary, seed, Xtr, ytr, Xva, yva, Xte_seed)
        D.save_npy(out, pred.astype(np.float64))
        if sd is not None:
            D.save_npy(out.with_suffix(".sd.npy"), sd.astype(np.float64))
        print(f"{arm:6s} {name:32s} seed {seed}  {time.time() - t:5.0f} s", flush=True)


def _run_staged(group, arm, name, binary, te_ids):
    base_blocks, extra = STAGED[arm]
    shuffle = isinstance(extra, tuple)
    blocks_e = extra[1] if shuffle else extra
    # blocks_e is a block list for most arms and a model name for the two that build their
    # extra block from a GP; only the latter can index GP_STACK, and a list is unhashable.
    gp_kind = blocks_e if isinstance(blocks_e, str) and blocks_e in GP_STACK else None
    Xte_b = D.load_features(te_ids, base_blocks)
    Ete = D.load_features(te_ids, EMBEDDINGS) if blocks_e == "head" else None
    Gte = D.load_features(te_ids, GP_STACK[gp_kind]) if gp_kind else None
    Xte_e = (None if blocks_e == "head" or gp_kind
             else D.load_features(te_ids, blocks_e))
    for seed in SEEDS:
        out = RES / "predictions" / arm / f"{name}_seed{seed}.npy"
        if out.exists():
            continue
        train, valid = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
        t = time.time()
        tr_ids, va_ids = mol_ids(train), mol_ids(valid)
        ytr, yva = train["Y"].to_numpy(), valid["Y"].to_numpy()
        Xb = (D.load_features(tr_ids, base_blocks), D.load_features(va_ids, base_blocks), Xte_b)
        if blocks_e == "head":
            Xe = head.bottleneck(D.load_features(tr_ids, EMBEDDINGS), ytr,
                                 D.load_features(va_ids, EMBEDDINGS), yva, Ete, binary, seed)
        elif gp_kind:
            gin = GP_STACK[gp_kind]
            cut = sum(D.BLOCKS[b][1] for b in GP_IN) if gp_kind == "gp2" else None
            Xe = gp.stack_columns(D.load_features(tr_ids, gin), ytr,
                                  D.load_features(va_ids, gin), Gte, seed, binary, cut=cut)
        else:
            Xe = (D.load_features(tr_ids, blocks_e), D.load_features(va_ids, blocks_e), Xte_e)
        if shuffle:                       # same shape and density, row-label link destroyed
            rng = np.random.default_rng(seed)
            Xe = tuple(X[rng.permutation(len(X))] for X in Xe)
        pred = fit_staged(binary, seed, name, base_blocks, Xb, Xe, ytr, yva)
        D.save_npy(out, pred.astype(np.float64))
        print(f"{arm:6s} {name:32s} seed {seed}  {time.time() - t:5.0f} s", flush=True)


def run(group, arms, datasets):
    for name in datasets:
        test = group.get(name)["test"]
        binary = set(test["Y"].unique()) <= {0, 1}
        te_ids = mol_ids(test)
        for arm in arms:
            if arm in STAGED:
                _run_staged(group, arm, name, binary, te_ids)
            else:
                _run_plain(group, arm, name, binary, te_ids)


def summary(group):
    rows = []
    for name in group.dataset_names:
        for arm in list(ARMS) + list(STAGED):
            paths = [RES / "predictions" / arm / f"{name}_seed{s}.npy" for s in SEEDS]
            if all(p.exists() for p in paths):
                (mean, std), = group.evaluate_many([{name: np.load(p)} for p in paths]).values()
                rows.append({"dataset": name, "arm": arm, "mean": mean, "std": std})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "summary.csv", index=False)
    wide = df.pivot(index="dataset", columns="arm", values="mean")
    print(wide.round(3).to_string())


def main():
    global RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="train", choices=["train", "summary"])
    ap.add_argument("--arms", nargs="+", choices=list(ARMS) + list(STAGED),
                    default=[a for a in ARMS if a not in PARKED],
                    help="default: the twelve active arms; parked ones must be named")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--results", type=Path, default=RES,
                    help="where predictions and baseline caches live (default: results)")
    args = ap.parse_args()
    RES = args.results
    group = admet_group(path=str(ROOT / "data" / "tdc"))
    if args.command == "summary":
        return summary(group)
    try:
        run(group, args.arms, args.datasets or group.dataset_names)
    except KeyboardInterrupt:
        print("\nInterrupted. Finished runs are saved; rerun to continue.")
        sys.exit(130)


if __name__ == "__main__":
    main()
