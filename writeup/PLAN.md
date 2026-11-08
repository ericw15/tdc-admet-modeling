# Writeup plan — ADMET property prediction

Target: `writeup/admet.tex` -> `admet.pdf`, built with the pdflatex/latexmk/biber
toolchain already installed. Figures as vector PDFs from matplotlib into
`writeup/figures/`. Bibliography in BibTeX, every entry verified against a real
source before it goes in (see §6).

---

## 1. Framing

The work is a controlled ablation on a public benchmark, so the paper should be
organised around the questions rather than around the chronology of what was tried.
Three questions, in the order they are answered:

- **RQ1** Can a statistical model capture what a gradient-boosted tree captures, and
  what can it say about uncertainty that the tree cannot?
- **RQ2** Does physics simulation act as useful feature engineering?
- **RQ3** How does ensembling the two affect outcomes? *(partially addressed; stated
  as open)*

RQ1 is the strongest result and carries the paper. RQ2 is currently weak-to-negative
and should be reported as such. RQ3 is scoped as future work unless the blend numbers
are promoted.

## 2. Section outline

1. **Abstract** — three findings in ~150 words.
2. **Introduction** — ADMET in drug discovery; why benchmark-controlled ablation;
   contributions as a bulleted list.
3. **Research questions** — the three above, stated formally with what would count as
   an answer.
4. **Data and provenance** (§4)
   - TDC ADMET Benchmark Group; the two endpoints used and why (one large/one small,
     both MAE-scored, different physics: partition vs permeability).
   - Original assay provenance: AstraZeneca shake-flask logD7.4; Caco-2 apparent
     permeability. Assay dynamic range and what it implies for the tails.
   - **Split protocol, stated precisely**: the test set is fixed by scaffold split; the
     five seeds re-split train/valid only. Consequence: reported SDs measure *split
     variance, not test variance*, and paired tests have 4 degrees of freedom. This
     governs how every p-value in the paper should be read.
   - Molecule pooling: 46,200 canonical SMILES across all 22 TDC sets; 5,039 carry the
     expensive blocks. Cross-dataset overlap (344 of 840 lipophilicity test molecules
     appear in >=1 other TDC set) — relevant to any multi-task extension.
5. **Preprocessing and features** (§5)
   - Canonicalisation, parse failures, NaN masking, the per-block cache and its
     content-hash key.
   - Feature block table: name, dimension, what it is, cost.
   - Simulation pipeline in detail: ETKDG v3 -> MMFF94 -> GFN2-xTB single points;
     ALPB implicit solvation; sigma-profile as a COSMO-RS surrogate (xTB Mulliken
     charges for screening charge density, per-atom SASA for surface segments).
   - The ensemble-weighted variant: per-phase partition function, and why a weighted
     mean of per-conformer differences cannot represent the same physics.
6. **Models** (§6)
   - CatBoost: objective, stopping, and the two parameters that turned out to matter.
   - Exact GP: Tanimoto kernel and its PSD status; composite Tanimoto+RBF kernel;
     marginal-likelihood hyperparameters; O(n^3) cost and what that caps.
   - Uncertainty variants: RMSEWithUncertainty Gaussian head; virtual ensembles;
     seed spread as the free baseline.
   - Stacking, with the capacity confound stated up front.
7. **Protocol** (§7) — arms table, the two controls that matter (I0 feature-matched,
   Zs capacity null), paired testing, and an explicit power statement: with 4 df and
   SDs of 0.004-0.013, effects below ~0.010 are not separable.
8. **Results** (§8)
   - 8.1 Statistical vs tree on matched features
   - 8.2 **Uncertainty** — the headline
   - 8.3 Simulation features
   - 8.4 Methodological findings (objective choice; capacity and its coupling to
     learning rate)
9. **Discussion** — what is endpoint-specific vs general; the n/neighbourhood-density
   explanation for why everything GP-related works on lipophilicity and not caco-2.
10. **Limitations** — two endpoints; 4 df; the binding iteration cap underlying the
    whole table; the staging confound; single conformer-generator; no pH speciation.
11. **Conclusion**
12. **References**
13. **Appendix A — EDA**
14. **Appendix B — full arm results, all 24 arms both endpoints**
15. **Appendix C — reproduction**: exact commands, versions, seeds, runtimes.

## 3. Main figures

| # | Figure | Source | Why it earns space |
|---|--------|--------|--------------------|
| F1 | Calibration: observed vs nominal coverage, 5 uncertainty signals, diagonal reference | `results/predictions/{I,K,U,U0}/*.sd.npy` | The headline. GP sits on the diagonal; virtual ensembles are off by 48x |
| F2 | Error by uncertainty quintile, GP vs CatBoost vs seed spread | same | Separates *discrimination* from *calibration* — the two are different and only one is unique to the GP |
| F3 | Paired deltas with 95% CI vs the stated control, two panels (one per endpoint) | all arm predictions | Shows effect sizes against the noise floor; makes the power problem visible rather than asserted |
| F4 | Pipeline schematic: SMILES -> blocks -> models -> predictions | TikZ | Orients the reader; carries the arm structure |
| F5 | Simulation ladder: single-conformer vs ensemble sigma-profile for one flexible molecule, plus the distribution of logP shifts | `sigma` vs `sigma_bw` | Makes the new block concrete; pending the build |

## 4. Appendix EDA figures

| # | Figure | Point |
|---|--------|-------|
| A1 | Label distributions with assay dynamic range marked | Tails sit at the edge of what shake-flask can measure |
| A2 | Test->train max-Tanimoto distributions, both endpoints | Why the GP works on one and not the other (0.607 vs 0.427 median) |
| A3 | Error by max-Tanimoto quintile | Similarity predicts error on lipophilicity, not on caco-2 |
| A4 | Residual QQ, both endpoints | Lipophilicity excess kurtosis +2.12 vs caco-2 -0.33 |
| A5 | Descriptor covariance spectrum, participation ratio 26.3 of 217 | Effective dimensionality is far below nominal |
| A6 | Learning rate vs iterations coupling | The methodological finding, in one plot |

## 5. Figure style

Apply the project's visualisation rules: one axis per panel (never dual-axis; paired
endpoints get two panels), categorical colours assigned in fixed order and never
recycled, sequential ramps single-hue, direct labels on the few series that carry the
argument rather than a number on every point, recessive grid and axes, legend whenever
there are >=2 series. Vector PDF output, Type-1/TrueType embedded fonts matching the
document, colourblind-safe palette checked before use rather than by eye.

## 6. References — to verify, not to recall

Every entry gets checked against a real record before inclusion. Candidates:

- TDC benchmark (Huang et al.); MoleculeNet / scaffold splitting (Wu et al.)
- CatBoost (Prokhorenkova et al.)
- GP textbook (Rasmussen & Williams); GP LOO closed form (Sundararajan & Keerthi)
- Tanimoto kernel PSD (Ralaivola et al.); Tanimoto triangle inequality (Lipkus);
  similarity-activity folklore (Martin, Kofron & Traphagen); size bias (Flower)
- ECFP (Rogers & Hahn); Avalon (Gedeck et al.); ErG (Stiefl et al.)
- ETKDG (Riniker & Landrum); MMFF94 (Halgren)
- GFN2-xTB (Bannwarth et al.); ALPB (Ehlert et al.); COSMO-RS (Klamt)
- MoLFormer (Ross et al.); CheMeleon
- Conformal prediction / calibration references for the uncertainty discussion

Anything that cannot be verified is cut rather than guessed.

## 7. Build order

1. Verify references; write `refs.bib`.
2. Write the figure scripts (`writeup/figures.py`), one function per figure, all
   reading from `results/` so the paper regenerates from data.
3. Generate F1-F3 and A1-A6 (F5 waits on the sigma_bw build).
4. Draft the LaTeX body section by section against the real numbers, no placeholders
   that could survive into the PDF.
5. Appendix tables generated from `results/`, not retyped.
6. Compile with latexmk, check for overfull boxes and missing references, iterate.

## 8. Decisions taken

1. **Short report**: single-column, 6-10 pages, results-led, methods compressed to what
   is needed to read the results. EDA stays, in an appendix.
2. **Methodological findings -> one Limitations paragraph.** The MAE-objective result,
   the binding iteration cap and its coupling to learning rate, and the staging
   confound are stated plainly as caveats on the table; the matched-budget grid and the
   lr-coupling figure are cut. Figure A6 is dropped.
3. **RQ3 is a result**, computed clean and already in hand (below).

Figure budget under the short format: F1-F3 and F5 in the main text, F4 only if it
fits on half a page; appendix keeps A1-A5.

## 9. RQ3 result (computed, unconfounded)

Members restricted to single-model arms, so no staged arm's tree-count confound enters
the blend. Weights fixed at 1/k in advance.

**Pre-specified rule** — average the best tree arm with the best GP arm, chosen from the
single-arm table, no search:

| endpoint | best tree | best GP | blend | delta | seeds | p |
|---|---|---|---|---|---|---|
| lipophilicity | H 0.4934 | K 0.5207 | (H+K)/2 **0.4836** | -0.0098 | 5/5 | 0.017 |
| caco-2 | A 0.2907 | K 0.3008 | (A+K)/2 **0.2841** | -0.0067 | 5/5 | 0.035 |

Mechanism: the GP is worse alone on both endpoints (+0.0273, +0.0100) and improves both
blends anyway, residual correlation +0.80 / +0.78. This is the one GP result that holds
on caco-2, where calibration and discrimination both failed.

**Exploratory search** over all 120 two- and three-way blends found G+H+K at 0.4806 and
A+Cprime+I at 0.2762, with a GP in every one of the top eight on both endpoints. Those
numbers are selected on the test set and their p-values are not valid as stated; the
paper reports them as exploratory, separately from the pre-specified result, with the
search size given. The "GP in every top blend" observation is reported as a pattern
across the search, not as a test.
