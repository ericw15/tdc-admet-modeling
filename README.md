# ADMET property prediction

A Gaussian process benchmarked against gradient-boosted trees on two
[TDC ADMET](https://tdcommons.ai/benchmark/admet_group/overview/) endpoints, asking whether a
statistical model matches a tree and quantifies its own uncertainty, whether simulated
features earn their place, and what ensembling adds.

**Findings and method: [`writeup/admet.pdf`](writeup/admet.pdf).**

| test MAE, mean of 5 re-splits | lipophilicity | Caco-2 |
|---|---|---|
| CatBoost, matched ECFP features (I0) | 0.6535 | 0.3720 |
| Gaussian process, same features (I) | 0.5964 | 0.3118 |
| CatBoost, full features (A) | 0.5025 | 0.2907 |
| CatBoost + ensemble-weighted σ-profile (Hbw) | 0.4852 | 0.2943 |
| NNLS-weighted ensemble of six arms | **0.4760** | **0.2830** |

## Layout

```
train.py      arms, fitting, CLI        data_prep.py  feature blocks + cache
gp.py         kernels, OOF stacking     head.py       embedding bottleneck
analysis/     scripts behind each derived number in the paper
writeup/      paper source; data.py is the single accessor for every result
results/      saved test predictions, 5 seeds per arm — tracked, the paper is built from it
data/ models/ feature caches — gitignored
```

An *arm* is one model plus one set of feature blocks, named in `ARMS` in `train.py`. Twelve
are `PARKED`: still defined, predictions still in `results/`, just out of the default run.

## Running

```bash
uv run python data_prep.py all --blocks ecfp rdkit_desc --datasets lipophilicity_astrazeneca
uv run python train.py --arms A Hbw --datasets lipophilicity_astrazeneca caco2_wang
uv run pytest
```

Rebuild the paper: `cd writeup && uv run python tables.py && uv run python fig_main.py &&
uv run python fig_appendix.py && pdflatex admet.tex`

## Before you change anything

**`ITERATIONS = 1000` binds.** Training ends there rather than at convergence. Raising it
gains 0.0105 MAE — larger than most effects here — but CatBoost derives the learning rate
from it (0.060 at 1000, 0.020 at 6000), so it moves two things at once.

**Do not switch the objective to MAE.** The benchmark scores MAE, so this looks obvious. It
costs 0.046 MAE on all five runs; `train.py`'s docstring explains why.

**`data/` is 2.3 GB and `sigma_bw` in it was ~8 h of xTB.** Rebuildable in principle; back it
up anyway. The cache key is `sha256(smiles + chunk)`, so changing `CHUNK` invalidates all of
it.
