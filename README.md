# ADMET property prediction

Benchmarks a Gaussian process against gradient-boosted trees on two
[TDC ADMET](https://tdcommons.ai/benchmark/admet_group/overview/) endpoints — lipophilicity
(3,360 train / 840 test) and Caco-2 permeability (728 / 182) — around three questions:

1. **RQ1** Can a statistical model match a tree, and what can it say about its own uncertainty?
2. **RQ2** Do simulation-derived features earn their place?
3. **RQ3** What does ensembling add?

The write-up is [`writeup/admet.pdf`](writeup/admet.pdf).

## Findings

| | lipophilicity | Caco-2 |
|---|---|---|
| CatBoost, matched ECFP features (I0) | 0.6535 | 0.3720 |
| Gaussian process, same features (I) | **0.5964** | **0.3118** |
| CatBoost, full features (A) | 0.5025 | 0.2907 |
| CatBoost + ensemble-weighted σ-profile (Hbw) | 0.4852 | 0.2943 |
| NNLS-weighted ensemble of six arms | **0.4760** | 0.2830 |

Test MAE, mean of five train/validation re-splits. Lower is better.

- **RQ1** On identical inputs the GP beats the tree by 0.0571 and 0.0601 MAE, five runs of
  five. Its error bars are calibrated untouched (95% rescale factor 1.03); CatBoost matches
  that only in a mode costing a third of its accuracy, and its cheap "virtual ensembles"
  estimate is ~48× too narrow. The tree *can* rank its own errors — discrimination is
  effectively tied — so the cost is in turning that into an interval. All of this holds on
  lipophilicity and fails on Caco-2, which is smaller and less covered by its training set.
- **RQ2** How the simulation is summarised carries the effect. A σ-profile from one
  lowest-energy conformer adds nothing (−0.0018, p=0.63). The same 26 columns recomputed as a
  Boltzmann average over the conformer ensemble gain 0.0083 MAE, five of five, p<0.001.
- **RQ3** Averaging a tree with a GP beats either alone on both endpoints, even though the GP
  is the weaker member. Weights fitted by NNLS on out-of-fold training predictions beat equal
  weighting on lipophilicity (−0.0037, 5/5, p=0.006) and not on Caco-2, where fitting six
  coefficients on 728 rows overfits. The procedure drives the weakest arm to exactly zero
  weight in all ten fits.

## Layout

```
train.py          arm definitions, fitting, CLI          data_prep.py   feature blocks + cache
gp.py             Tanimoto/composite kernels, OOF stack  head.py        embedding bottleneck
embed_*.py        one-shot embedding producers
analysis/         the scripts behind each derived number in the paper
writeup/          paper source; data.py is the single accessor for every result
results/          saved test predictions, 5 seeds per arm  (tracked — the paper is built from it)
data/ models/     feature caches  (ignored — large, but see the warning below)
```

An **arm** is one model paired with one set of feature blocks, named in `ARMS` in `train.py`.
Twelve arms are `PARKED`: still defined and their predictions still in `results/`, just out of
the default run.

## Running

Everything goes through [uv](https://docs.astral.sh/uv/).

```bash
uv run python data_prep.py all --blocks ecfp rdkit_desc --datasets lipophilicity_astrazeneca
uv run python train.py --arms A Hbw --datasets lipophilicity_astrazeneca caco2_wang
uv run python train.py summary
uv run pytest
```

Rebuild the paper with `cd writeup && uv run python tables.py && uv run python fig_main.py &&
uv run python fig_appendix.py && pdflatex admet.tex`.

## Three things to know before changing anything

**The iteration ceiling binds.** `ITERATIONS = 1000` in `train.py` is not an inert cap —
training usually ends there rather than at convergence, and raising it improves the baseline
arm by 0.0105 MAE, larger than most effects measured here. CatBoost also *derives its learning
rate from it* (0.060 at 1000, 0.020 at 6000), so raising the limit moves two things at once
and any before/after comparison confounds them.

**Do not switch the objective to MAE.** The benchmark scores MAE, so this looks obvious. It
makes test MAE worse by 0.046 on all five runs: the gradient of absolute error is the same
size for every molecule, so the model loses which errors are large and converges onto a
compressed predictor. The `train.py` docstring has the numbers.

**The feature caches are expensive.** `data/` is gitignored at 2.3 GB, and `sigma_bw` inside
it was ~8 hours of xTB across eight workers (≈50× the single-conformer block). It is
rebuildable in principle; back it up separately rather than relying on that. The cache key is
`sha256(smiles + chunk)`, so changing `CHUNK` in `data_prep.py` invalidates all of it.
