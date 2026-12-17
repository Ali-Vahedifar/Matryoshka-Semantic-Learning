"""Image quality over time at a fixed bandwidth.

    python -m fiveg.latency [--channel awgn|rayleigh] [--snr 12]
"""

import argparse
import os

import numpy as np

from fiveg import link
link.TBS_ROUND = False
from fiveg.tables import load
from fiveg.search import cheapest, evaluate_all
from fiveg.style import CAT, OUT, SNRS, setup
from fiveg.equal_bandwidth import DIR
from fiveg.link import mcs_table
from fiveg.scoring import table_score

GRANT_RES, PERIOD_S, TARGET, STREAM = 144, 0.1, 20.0, 30
PIECES = (("fullslot", 144, 0.1), ("minislot", 18, 0.0125))  # delay figures: (name, REs, period), 1,440 REs/s
WINDOW_S = 1.0
RUNS = (("MSL", "msl_imgr_paper_norec", CAT[0]), ("U-DeepSC", "udeepsc_imgr", CAT[1]))


def delay_curve(T, rows, piece_res, n):
    """Best fixed plan: PSNR after grant 0..n (largest prefix whose REs fit the grants so far)"""
    nothing = float(table_score(T)[0, 0].float().mean())
    plans = {}
    for r in rows:
        if r["map"] == "per-segment":
            plans.setdefault((r["q"], r["mcs"]), []).append((r["m"], r["res"], r["acc"]))
    best, best_mean = None, -1.0
    for segs in plans.values():
        segs.sort()
        y = []
        for k in range(n + 1):
            got = [acc for _, res, acc in segs if res <= k * piece_res]
            y.append(max([nothing] + got))
        if np.mean(y) > best_mean:
            best, best_mean = y, np.mean(y)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh"])
    p.add_argument("--snr", type=float, default=12.0, help="SNR of the delay figure")
    p.add_argument("--scale", type=int, default=1, help="delay figure only: budget x scale (10 = ~20 kHz)")
    a = p.parse_args()
    mcs = mcs_table()
    sfx = "" if a.channel == "awgn" else "_" + a.channel
    os.makedirs(os.path.join(OUT, DIR), exist_ok=True)
    plt = setup()

    dsfx = sfx + ("" if a.scale == 1 else f"_{2 * a.scale}kHz")
    for piece, res, period in PIECES:
        period, window = period / a.scale, WINDOW_S / a.scale
        n = round(window / period)
        t = [k * period * 1000 for k in range(n + 1)]
        with plt.rc_context({"font.size": 14, "lines.linewidth": 2.6}):
            fig, ax = plt.subplots(figsize=(6.8, 4.4))
            for name, run, col in RUNS:
                T = load(run)
                rows = evaluate_all(T, [a.snr], mcs, 1.0, mappings=("per-segment",), channel=a.channel)
                y = delay_curve(T, rows, res, n)
                print(f"[delay {piece}] {name}: " + "  ".join(f"{t[j]:g}ms {y[j]:.1f}" for j in range(len(y))
                                                            if j == 0 or y[j] != y[j - 1]))
                ax.step(t, y, where="post", color=col, label=name)
            ax.set_ylim(10.5, 25)
            ax.set_xlabel("time since the image was taken (ms)")
            ax.set_ylabel("PSNR at the receiver (dB)")
            ax.legend(fontsize=12, frameon=False, loc="lower right")
            fig.savefig(os.path.join(OUT, DIR, f"imgr_delay_{piece}{dsfx}.pdf"), bbox_inches="tight")
            plt.close(fig)

    if a.scale != 1:
        return

    per_s = GRANT_RES / PERIOD_S
    rate = {}
    for name, run, _ in RUNS:
        rows = evaluate_all(load(run), SNRS, mcs, 1.0, channel=a.channel)
        rate[name] = []
        for s in SNRS:
            c = cheapest([r for r in rows if r["snr"] == s], TARGET)
            rate[name].append(per_s / c["res"] if c else float("nan"))
        print(f"[rate] {name}: " + "  ".join(f"{s:+.0f}dB {v:.1f}" for s, v in zip(SNRS, rate[name]) if s % 5 == 0))
    with plt.rc_context({"font.size": 14, "lines.linewidth": 2.6}):
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for name, _, col in RUNS:
            ax.plot(SNRS, rate[name], color=col, label=name)
        ax.axhline(STREAM, color="0.6", linewidth=1.2, linestyle="--")
        ax.text(SNRS[0], STREAM * 1.12, "30 images/s", color="0.4", fontsize=11)
        ax.set_yscale("log", base=10)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("images/s delivered at 20 dB")
        ax.legend(fontsize=12, frameon=False, loc="lower right")
        fig.savefig(os.path.join(OUT, DIR, f"imgr_rate{sfx}.pdf"), bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for name, _, col in RUNS:
            ax.plot(SNRS, [min(100.0, 100 * v / STREAM) for v in rate[name]], color=col, label=name)
        ax.set_ylim(0, 105)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("images delivered at 20 dB (% of 30/s)")
        ax.legend(fontsize=12, frameon=False, loc="upper left")
        fig.savefig(os.path.join(OUT, DIR, f"imgr_skip{sfx}.pdf"), bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
