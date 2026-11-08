"""Objective vs learning rate at matched budget, every fit selected on validation MAE."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys
import numpy as np
sys.path.insert(0, str(_ROOT))
import data_prep as D, train as T
from tdc.benchmark_group import admet_group

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
name = "lipophilicity_astrazeneca"
te = g.get(name)["test"]
Xte = D.load_features(T.mol_ids(te), T.STANDARD)
yte = te["Y"].to_numpy()

for seed in (1, 2):
    tr, va = g.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
    Xtr, Xva = (D.load_features(T.mol_ids(d), T.STANDARD) for d in (tr, va))
    ytr, yva = (d["Y"].to_numpy() for d in (tr, va))
    print(f"\nseed {seed}   (all fits: iterations 6000, early stopping 200 on validation MAE)")
    print(f"  {'loss':18s} {'lr':>5s} {'trees':>6s} {'capped':>6s} {'test MAE':>9s} {'pred sd':>8s}")
    for loss in ("RMSE", "MAE", "Huber:delta=1.0"):
        for lr in (0.03, 0.06, 0.12):
            m = T.CatBoostRegressor(random_seed=seed, verbose=0, iterations=6000,
                                    learning_rate=lr, early_stopping_rounds=200,
                                    use_best_model=True, loss_function=loss,
                                    eval_metric="MAE")
            m.fit(Xtr, ytr, eval_set=(Xva, yva))
            p = m.predict(Xte)
            print(f"  {loss:18s} {lr:5.2f} {m.tree_count_:6d} "
                  f"{'YES' if m.tree_count_ >= 6000 else '':>6s} "
                  f"{np.abs(p - yte).mean():9.4f} {p.std():8.3f}", flush=True)
    print(f"  y sd {yte.std():.3f}")
