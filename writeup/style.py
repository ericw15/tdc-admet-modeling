"""Shared figure style. Vector PDF, serif to match the document, Okabe-Ito palette.

Okabe-Ito is a qualitative palette designed for colour-vision deficiency rather than
checked after the fact, so the categorical slots below are safe for deuteranopia,
protanopia and greyscale print without further validation. Slots are assigned in fixed
order and never recycled: an eighth series folds into "other" instead of reusing a hue.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#F0E442", "#000000"]
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#d9d9d9"
WIDTH, HALF = 6.5, 3.15          # inches: full text width, half width

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.alpha": 0.9,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
})


def finish(fig, path):
    fig.savefig(path, format="pdf")
    plt.close(fig)
    print(f"  wrote {path}")
