"""One place that loads results, so every figure and table reads the same numbers."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train as T                                              # noqa: E402
from tdc.benchmark_group import admet_group                    # noqa: E402

SEEDS = T.SEEDS
PRED = ROOT / "results" / "predictions"
FIGS = ROOT / "writeup" / "figures"
DATASETS = ["lipophilicity_astrazeneca", "caco2_wang"]
NICE = {"lipophilicity_astrazeneca": "Lipophilicity (logD$_{7.4}$)",
        "caco2_wang": "Caco-2 permeability"}
_group = None


def group():
    global _group
    if _group is None:
        _group = admet_group(path=str(ROOT / "data" / "tdc"))
    return _group


def labels(name):
    return group().get(name)["test"]["Y"].to_numpy()


def have(arm, name, suffix=""):
    return all((PRED / arm / f"{name}_seed{s}{suffix}.npy").exists() for s in SEEDS)


def preds(arm, name, suffix=""):
    """(n_seeds, n_test) predictions, or the posterior sd with suffix='.sd'."""
    return np.array([np.load(PRED / arm / f"{name}_seed{s}{suffix}.npy") for s in SEEDS])


def mae(arm, name):
    """Per-seed test MAE, so paired statistics keep their 4 degrees of freedom."""
    return np.abs(preds(arm, name) - labels(name)).mean(1)


def tanimoto_max(name):
    """For each test molecule, its highest Tanimoto similarity to any training molecule."""
    import data_prep as D
    tr = group().get(name)["train_val"]
    te = group().get(name)["test"]
    A = np.nan_to_num(D.load_features(T.mol_ids(te), ["ecfp"]), nan=0.0)
    B = np.nan_to_num(D.load_features(T.mol_ids(tr), ["ecfp"]), nan=0.0)
    A, B = (A > 0).astype(np.float64), (B > 0).astype(np.float64)   # bits, as Tanimoto assumes
    out = np.empty(len(A))
    for i in range(0, len(A), 256):                                 # blocked: 840x3360 is fine,
        a = A[i:i + 256]                                            # but keep it general
        dot = a @ B.T
        den = (a * a).sum(1)[:, None] + (B * B).sum(1)[None, :] - dot
        out[i:i + 256] = np.divide(dot, den, out=np.zeros_like(dot), where=den > 0).max(1)
    return out
