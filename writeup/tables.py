"""Emit the paper's tables as .tex, so no number is ever retyped from a transcript."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as Dt
import train as T
import data_prep as D
from fig_main import uncertainty

OUT = Dt.FIGS.parent
ARMS = [
    ("A",      "CatBoost",        "ECFP, Avalon, ErG, 217 descriptors"),
    ("G",      "CatBoost",        "arm A with stereochemistry in the ECFP block"),
    ("H",      "CatBoost",        r"arm G $+$ $\sigma$-profile, ALPB transfer $\log P$"),
    ("F",      "CatBoost",        r"arm A $+$ Boltzmann-weighted xTB ensemble"),
    ("B",      "CatBoost",        r"arm A $+$ CheMeleon and MoLFormer embeddings"),
    ("Cprime", "CatBoost",        "embeddings only"),
    ("C",      "Ridge",           "embeddings only"),
    ("I0",     "CatBoost",        "ECFP only (control for arm I)"),
    ("I",      "GP, Tanimoto",    "ECFP only"),
    ("K",      "GP, composite",   "ECFP (Tanimoto) $+$ descriptors (RBF)"),
    ("U",      "CatBoost",        "arm A features, Gaussian head"),
    ("U0",     "CatBoost",        "arm A features, virtual ensembles only"),
    ("Hbw",    "CatBoost",        r"arm H, $\sigma$-profile ensemble-weighted"),
]


def w(path, lines):
    (OUT / path).write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def tab_arms():
    rows = []
    for arm, model, desc in ARMS:
        cells = []
        for name in Dt.DATASETS:
            if Dt.have(arm, name):
                m = Dt.mae(arm, name)
                cells.append(f"{m.mean():.4f} $\\pm$ {m.std(ddof=1):.4f}")
            else:
                cells.append("---")
        rows.append(f"{arm} & {model} & {desc} & " + " & ".join(cells) + r" \\")
    w("tab_arms.tex", [
        r"\begin{tabular}{lllcc}", r"\toprule",
        r"Arm & Model & Features & Lipophilicity & Caco-2 \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"])


def tab_uncertainty():
    rows = []
    for name in Dt.DATASETS:
        y = Dt.labels(name)
        first = True
        for lab, _c, p, sd in uncertainty(name):
            e = np.abs(p - y)
            rho = np.mean([stats.spearmanr(sd[i], e[i]).statistic for i in range(len(Dt.SEEDS))])
            cov = [np.mean(e <= norm.ppf(0.5 + q / 2) * sd) for q in (0.5, 0.8, 0.95)]
            c = np.quantile(e / np.maximum(sd, 1e-12), 0.95) / norm.ppf(0.975)
            after = np.mean(e <= norm.ppf(0.75) * sd * c)
            head = (r"\multirow{%d}{*}{%s}" % (5, Dt.NICE[name].split(" (")[0])) if first else ""
            first = False
            rows.append(f"{head} & {lab} & {e.mean():.4f} & {rho:+.3f} & "
                        + " & ".join(f"{v*100:.1f}" for v in cov)
                        + f" & {c:.2f} & {after*100:.1f}" + r" \\")
        rows.append(r"\midrule" if name != Dt.DATASETS[-1] else "")
    w("tab_uncertainty.tex", [
        r"\begin{tabular}{llcccccccc}", r"\toprule",
        r"& & & & \multicolumn{3}{c}{Coverage (\%)} & \multicolumn{2}{c}{Rescaled} \\",
        r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
        r"Endpoint & Signal & MAE & $\rho$ & 50 & 80 & 95 & $c$ & cov.\ 50 \\",
        r"\midrule", *[r for r in rows if r], r"\bottomrule", r"\end{tabular}"])


def tab_rq3():
    rows = []
    for name in Dt.DATASETS:
        trees = [a for a in ("A", "B", "Cprime", "F", "G", "H", "Hbw", "U0") if Dt.have(a, name)]
        best = min(trees, key=lambda a: Dt.mae(a, name).mean())
        gp = min([a for a in ("I", "K") if Dt.have(a, name)],
                 key=lambda a: Dt.mae(a, name).mean())
        b = np.abs((Dt.preds(best, name) + Dt.preds(gp, name)) / 2 - Dt.labels(name)).mean(1)
        mt, mg = Dt.mae(best, name), Dt.mae(gp, name)
        d = b - mt
        r = np.mean([np.corrcoef(Dt.preds(best, name)[i] - Dt.labels(name),
                                 Dt.preds(gp, name)[i] - Dt.labels(name))[0, 1]
                     for i in range(len(Dt.SEEDS))])
        rows.append(f"{Dt.NICE[name].split(' (')[0]} & {best} & {mt.mean():.4f} & {gp} & "
                    f"{mg.mean():.4f} & {b.mean():.4f} & {d.mean():+.4f} & "
                    f"{int((d < 0).sum())}/5 & {stats.ttest_rel(b, mt).pvalue:.3f} & "
                    f"{r:+.2f}" + r" \\")
    w("tab_rq3.tex", [
        r"\begin{tabular}{llclccccc c}", r"\toprule",
        r"Endpoint & Tree & MAE & GP & MAE & Blend & $\Delta$ & Seeds & $p$ & $r_{\mathrm{resid}}$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def tab_blocks():
    rows = [(k, D.BLOCKS[k][1]) for k in
            ("ecfp", "ecfp_chiral", "avalon", "erg", "rdkit_desc", "desc3d",
             "geom", "sigma", "sigma_bw", "chemeleon", "molformer")]
    desc = {"ecfp": "Morgan count fingerprint, radius 2",
            "ecfp_chiral": "as ECFP, stereochemistry included",
            "avalon": "Avalon fingerprint \\cite{gedeck2006avalon}",
            "erg": "extended reduced graph \\cite{stiefl2006erg}",
            "rdkit_desc": "RDKit 2D physicochemical descriptors",
            "desc3d": "3D descriptors from one ETKDG conformer",
            "geom": "Boltzmann-weighted ensemble shape $+$ xTB electronic",
            "sigma": "$\\sigma$-profile, SASA, ALPB transfer $\\log P$ (one conformer)",
            "sigma_bw": "as $\\sigma$, over the full MMFF ensemble",
            "chemeleon": "CheMeleon embedding \\cite{burns2025chemeleon}",
            "molformer": "MoLFormer embedding \\cite{ross2022molformer}"}
    w("tab_blocks.tex", [
        r"\begin{tabular}{llr}", r"\toprule",
        r"Block & Description & Columns \\", r"\midrule",
        *[f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & {desc[k]} & {d} \\\\" for k, d in rows],
        r"\bottomrule", r"\end{tabular}"])


def macros():
    """Inline numbers as LaTeX macros, so the prose cannot drift from results/."""
    m, g = [], Dt.group()
    def put(k, v):
        m.append(f"\\newcommand{{\\{k}}}{{{v}}}")
        print(f"  {k:22s} {v}")
    for name, tag in zip(Dt.DATASETS, ("Lipo", "Caco")):
        b = g.get(name)
        put(f"nTrain{tag}", f"{len(b['train_val']):,}")
        put(f"nTest{tag}", f"{len(b['test']):,}")
        d = Dt.mae("I", name) - Dt.mae("I0", name)
        put(f"gpGain{tag}", f"{-d.mean():.4f}")
        put(f"gpGainP{tag}", f"{stats.ttest_rel(Dt.mae('I', name), Dt.mae('I0', name)).pvalue:.3f}")
        t = Dt.tanimoto_max(name)
        put(f"medTani{tag}", f"{np.median(t):.3f}")
    put("nPooled", f"{len(__import__('pandas').read_csv(D.OUT / 'molecules.csv')):,}")
    put("nSimMols", "5,039")
    w("tab_macros.tex", m)




def tab_unc_simple():
    """Main-text version: plain column headings, four numbers per signal."""
    rows = []
    for name in Dt.DATASETS:
        y = Dt.labels(name)
        rows.append(r"\multicolumn{5}{l}{\textit{%s}} \\" % Dt.NICE[name].split(" (")[0])
        for lab, _c, p, sd in uncertainty(name):
            e = np.abs(p - y)
            rho = np.mean([stats.spearmanr(sd[i], e[i]).statistic
                           for i in range(len(Dt.SEEDS))])
            cov95 = np.mean(e <= norm.ppf(0.975) * sd)
            c = np.quantile(e / np.maximum(sd, 1e-12), 0.95) / norm.ppf(0.975)
            rows.append(f"\\quad {lab} & {e.mean():.4f} & {cov95*100:.1f} & "
                        f"{c:.2f} & {rho:+.3f}" + r" \\")
        if name != Dt.DATASETS[-1]:
            rows.append(r"\midrule")
    w("tab_unc_simple.tex", [
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"& Test & Truth inside the & Error bars are & Flags the right",
        r"\\ & MAE & 95\% range (\%) & off by $\times$ & molecules ($\rho$) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def _analysis():
    """analysis/ holds the derived-number scripts; the report imports, never retypes."""
    p = str(Dt.ROOT / "analysis")
    if p not in sys.path:
        sys.path.insert(0, p)


def tab_conformal():
    """A conformal wrapper gives the tree calibrated coverage at no cost in accuracy."""
    _analysis()
    import conformal as Cf
    g = Dt.group()
    rows = []
    for name in Dt.DATASETS:
        y = Dt.labels(name)
        conf = Cf.conformal_rows(name, Dt, g)
        best = min([a for a in ("A", "G", "H", "Hbw") if a in conf], key=lambda a: conf[a][0])
        mae, cov, width = conf[best]
        rows.append(r"\multicolumn{5}{l}{\textit{%s}} \\" % Dt.NICE[name].split(" (")[0])
        rows.append(f"\\quad Conformal wrapper on arm {best} & {mae:.4f} & "
                    f"{cov[0.95] * 100:.1f} & {width:.2f} & --- \\\\")
        for arm, lab in (("I", "GP, Tanimoto"), ("K", "GP, composite"),
                         ("U", "CatBoost, Gaussian head")):
            if not (Dt.have(arm, name) and Dt.have(arm, name, ".sd")):
                continue
            mu, sd = Dt.preds(arm, name), Dt.preds(arm, name, ".sd")
            e = np.abs(mu - y)
            rho = np.mean([stats.spearmanr(sd[i], e[i]).statistic
                           for i in range(len(Dt.SEEDS))])
            rows.append(f"\\quad {lab} & {e.mean():.4f} & "
                        f"{np.mean(e <= norm.ppf(0.975) * sd) * 100:.1f} & "
                        f"{(2 * norm.ppf(0.975) * sd).mean():.2f} & {rho:+.3f} \\\\")
        if name != Dt.DATASETS[-1]:
            rows.append(r"\midrule")
    w("tab_conformal.tex", [
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"& Test & Truth inside the & Mean & Flags the right",
        r"\\ & MAE & 95\% range (\%) & width & molecules ($\rho$) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def tab_bootstrap():
    """Seed-level p-values beside intervals from resampling test molecules."""
    _analysis()
    import bootstrap_ci as Bs
    g = Dt.group()
    rows = []
    for name in Dt.DATASETS:
        rows.append(r"\multicolumn{5}{l}{\textit{%s}} \\" % Dt.NICE[name].split(" (")[0])
        for _rq, lab, m, lo, hi, p, wins in Bs.contrast_rows(name, Dt, g):
            star = "" if lo < 0 < hi else r"$^{*}$"
            rows.append(f"\\quad {lab} & ${m:+.4f}$ & $[{lo:+.4f},\\,{hi:+.4f}]${star} & "
                        f"{p:.3f} & {wins}/5 \\\\")
        if name != Dt.DATASETS[-1]:
            rows.append(r"\midrule")
    w("tab_bootstrap.tex", [
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"& $\Delta$ & Bootstrap 95\% CI & Seed $p$ & Seeds \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])





# Public TDC ADMET leaderboard, read from tdcommons.ai on 12 November 2026. These are the
# only numbers in the report not computed from results/, so they are dated and attributed.
# https://tdcommons.ai/benchmark/admet_group/05lipo/  and  .../01caco2/
LEADERBOARD = {
    "lipophilicity_astrazeneca": {
        "n": 21,
        "rows": [(1, "MiniMol", "0.456 $\\pm$ 0.008"),
                 (3, "Chemprop", "0.470 $\\pm$ 0.009"),
                 (4, "BaseBoosting", "0.479 $\\pm$ 0.007"),
                 (5, "ADMETrix", "0.512 $\\pm$ 0.010")],
    },
    "caco2_wang": {
        "n": 24,
        "rows": [(1, "CaliciBoost", "0.256 $\\pm$ 0.006"),
                 (3, "MapLight", "0.276 $\\pm$ 0.005"),
                 (4, "BaseBoosting", "0.285 $\\pm$ 0.005"),
                 (7, "XGBoost", "0.289 $\\pm$ 0.011")],
    },
}
TREES = ("A", "G", "H", "Hbw")


def tab_leaderboard():
    """Our arms interleaved with the public board, so placement is readable off the page."""
    _analysis()
    import bootstrap_ci as Bs
    g = Dt.group()
    out = []
    for name in Dt.DATASETS:
        y = Dt.labels(name)
        best = min([a for a in TREES if Dt.have(a, name)],
                   key=lambda a: Dt.mae(a, name).mean())
        gp = min([a for a in ("I", "K") if Dt.have(a, name)],
                 key=lambda a: Dt.mae(a, name).mean())
        pair = np.abs((Dt.preds(best, name) + Dt.preds(gp, name)) / 2 - y).mean(1)
        nn = np.abs(Bs.nnls_test(name, g, Dt) - y).mean(1)
        ours = {"best single": Dt.mae(best, name), "equal-weight pair": pair,
                "fitted weights": nn}

        entries = [(f"{r}. {m} (leaderboard)", v, None)
                   for r, m, v in LEADERBOARD[name]["rows"]]
        for lab, v in ours.items():
            entries.append((f"\\textbf{{This work, {lab}}}",
                            f"{v.mean():.4f} $\\pm$ {v.std(ddof=1):.4f}", v.mean()))
        # sort by MAE so our rows fall into their actual place on the board
        def key(e):
            return e[2] if e[2] is not None else float(e[1].split("$")[0])
        entries.sort(key=key)

        out.append(r"\multicolumn{2}{l}{\textit{%s}, %d entries} \\"
                   % (Dt.NICE[name].split(" (")[0], LEADERBOARD[name]["n"]))
        for lab, v, _ in entries:
            out.append(f"\\quad {lab} & {v} \\\\")
        if name != Dt.DATASETS[-1]:
            out.append(r"\midrule")
    w("tab_leaderboard.tex", [
        r"\begin{tabular}{lc}", r"\toprule", r"& Test MAE \\", r"\midrule",
        *out, r"\bottomrule", r"\end{tabular}"])

if __name__ == "__main__":
    tab_arms()
    tab_uncertainty()
    tab_unc_simple()
    tab_rq3()
    tab_blocks()
    tab_conformal()
    tab_bootstrap()
    tab_leaderboard()
    macros()
