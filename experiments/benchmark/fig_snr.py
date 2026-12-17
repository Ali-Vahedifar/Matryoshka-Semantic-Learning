"""Score vs SNR, six tasks.

    python -m experiments.benchmark.fig_snr
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import protocol
from experiments.benchmark.table import LABEL, MSL, OUT, PERCENT, RUNS, TASKS, curves

COL = {MSL: "#C0392B", "U-DeepSC": "#8E44AD", "SSCC": "#8D99AE", "VQ-VAE-SC": "#F2CC8F",
       "DeepSC": "#81B29A", "MU-SC": "#3A7CA5"}
YLAB = {"textr": "BLEU", "imgr": "PSNR (dB)"}


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 6.5, "axes.labelsize": 6.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 6, figsize=(7.16, 1.55))
    data, handles = {}, {}
    for ax, task in zip(axes, TASKS):
        span, data[task] = [], {}
        for method in COL:
            cs = curves(method, task) if task in RUNS[method] else []
            if not cs:
                continue
            k = 100 if task in PERCENT else 1
            y = np.array([c[1] for c in cs], dtype=float)
            mean, sd = y.mean(0), (y.std(0, ddof=1) if len(y) > 1 else np.zeros(y.shape[1]))
            ours = method == MSL
            handles[method], = ax.plot(cs[0][0], k * mean, "s--" if method == "SSCC" else "o-", color=COL[method],
                                       lw=1.6 if ours else 0.9, ms=3.0 if ours else 2.2, zorder=4 if ours else 3)
            if sd.any():
                ax.fill_between(cs[0][0], k * (mean - sd), k * (mean + sd), color=COL[method], alpha=0.18, lw=0, zorder=2)
            span += [k * (mean - sd).min(), k * (mean + sd).max()]
            data[task][method] = {"snr": cs[0][0], "mean": mean.tolist(), "std": sd.tolist(), "n_seeds": len(cs)}
            if method == "SSCC":
                ax.text(0.97, 0.04, f"SSCC\n{cs[0][2]:,}u", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=5.5, color="0.35", linespacing=1.0)
        ax.axvspan(protocol.SNR_TRAIN_LO, protocol.SNR_TRAIN_HI, color="0.9", zorder=0, lw=0)
        ax.set_title(LABEL[task], fontsize=7, weight="bold", pad=2)
        ax.set_xlabel("SNR (dB)", labelpad=1)
        ax.set_ylabel(YLAB.get(task, "Acc. (%)"), labelpad=1)
        ax.set_xticks([-4, 0, 4, 8, 12])
        ax.grid(alpha=0.3, lw=0.4)
        if span:
            pad = 0.05 * (max(span) - min(span)) or 1.0
            ax.set_ylim(min(span) - pad, max(span) + pad)
    names = [m for m in COL if m in handles]
    fig.legend([handles[m] for m in names], names, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               ncol=len(names) or 1, frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    os.makedirs(OUT, exist_ok=True)
    for ext, dpi in (("pdf", 600), ("png", 300)):
        fig.savefig(os.path.join(OUT, f"fig_snr_six_tasks.{ext}"), dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    with open(os.path.join(OUT, "fig_snr_six_tasks.json"), "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {OUT}/fig_snr_six_tasks.{{pdf,png,json}}")


if __name__ == "__main__":
    main()
