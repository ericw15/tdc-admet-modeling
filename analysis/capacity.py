"""Is the staging gain capacity? Arm A with only the tree cap raised, against Zs as it is."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys, time
import numpy as np
sys.path.insert(0, str(_ROOT))
import data_prep as D, train as T
from tdc.benchmark_group import admet_group

g = admet_group(path=str(T.ROOT / "data" / "tdc"))
name = "lipophilicity_astrazeneca"
te = g.get(name)["test"]
Xte, yte = D.load_features(T.mol_ids(te), T.STANDARD), te["Y"].to_numpy()

for iters in (1000, 6000):
    maes, trees = [], []
    for seed in T.SEEDS:
        tr, va = g.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
        Xtr, Xva = (D.load_features(T.mol_ids(d), T.STANDARD) for d in (tr, va))
        ytr, yva = (d["Y"].to_numpy() for d in (tr, va))
        t = time.time()
        m = T.CatBoostRegressor(random_seed=seed, verbose=0, early_stopping_rounds=100,
                                use_best_model=True, iterations=iters)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
        maes.append(np.abs(m.predict(Xte) - yte).mean())
        trees.append(m.tree_count_)
        print(f"  iters {iters} seed {seed}  trees {m.tree_count_:5d}  "
              f"MAE {maes[-1]:.4f}  {time.time()-t:4.0f}s", flush=True)
    a = np.array(maes)
    print(f"A @ {iters} iterations: {a.mean():.4f} +/- {a.std(ddof=1):.4f}   "
          f"trees {np.mean(trees):.0f}  capped {sum(t >= iters for t in trees)}/5\n", flush=True)
