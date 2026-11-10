# admet

Gaussian processes against gradient-boosted trees on the TDC ADMET benchmark, with
simulation-derived features and model ensembling.

Report: [`writeup/admet.pdf`](writeup/admet.pdf)

## Install

```bash
uv sync
```

## Usage

```bash
# build feature blocks (cached; see Notes)
uv run python data_prep.py all --blocks ecfp rdkit_desc --datasets lipophilicity_astrazeneca

# train arms and write predictions to results/
uv run python train.py --arms A Hbw --datasets lipophilicity_astrazeneca caco2_wang
uv run python train.py summary

uv run pytest
```

Rebuild the report:

```bash
cd writeup && uv run python tables.py && uv run python fig_main.py \
  && pdflatex admet.tex && bibtex admet && pdflatex admet.tex && pdflatex admet.tex
```

## Results

Test MAE, mean of five train/validation re-splits.

| Arm | Lipophilicity | Caco-2 |
| --- | --- | --- |
| I0 — CatBoost, ECFP only | 0.6535 | 0.3720 |
| I — Gaussian process, same features | 0.5964 | 0.3118 |
| A — CatBoost, full features | 0.5025 | 0.2907 |
| Hbw — CatBoost + ensemble-weighted σ-profile | 0.4852 | 0.2943 |
| NNLS ensemble of six arms | **0.4760** | **0.2830** |

## Layout

```
train.py        arm definitions, fitting, CLI
data_prep.py    feature blocks and the content-addressed cache
gp.py           Tanimoto and composite kernels, out-of-fold stacking
head.py         embedding bottleneck
embed_*.py      one-shot embedding producers
analysis/       scripts behind each derived number in the report
writeup/        report source; data.py is the single accessor for every result
results/        saved test predictions, five seeds per arm
data/ models/   feature caches (gitignored)
```

An *arm* is one model plus one set of feature blocks, defined in `ARMS` in `train.py`.
Twelve are `PARKED` — still defined, predictions still in `results/`, out of the default run.

## Notes

- `ITERATIONS = 1000` binds: training ends there, not at convergence. Raising it gains
  0.0105 MAE, but CatBoost derives the learning rate from it (0.060 at 1000, 0.020 at 6000),
  so it moves two things at once.
- Training on an MAE objective costs 0.046 MAE despite the benchmark scoring MAE.
  `train.py`'s docstring explains why.
- `data/` is 2.3 GB and `sigma_bw` in it took ~8 h of xTB. The cache key is
  `sha256(smiles + chunk)`, so changing `CHUNK` invalidates all of it.

## AI usage

This project was built with substantial assistance from Claude (Anthropic), used for code,
analysis and drafting throughout. All research questions, design decisions and conclusions
are the author's, and every reported number is reproducible from `results/` and `analysis/`
by the commands above.

The write-up in `writeup/` is an unofficial report. It has not been peer reviewed or
submitted anywhere.
