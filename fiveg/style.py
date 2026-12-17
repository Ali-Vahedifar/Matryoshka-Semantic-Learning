"""Constants and figure style."""

import os


OUT = "figures/fiveg"
INK, INK2 = "#0b0b0b", "#52514e"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
SNRS = [float(s) for s in range(-10, 26)]
IMAGES_PER_S = 30
RE_PER_S_PER_HZ = 2000 * 12 / 30e3
RE_PER_PRB = 12 * 12
RE_PER_SLOT = 51 * RE_PER_PRB


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                         "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False})
    return plt


def save(plt, fig, name):
    os.makedirs(os.path.dirname(os.path.join(OUT, name)), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
