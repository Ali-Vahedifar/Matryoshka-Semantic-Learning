"""Quality at equal bandwidth.

    python -m fiveg.equal_bandwidth [--snr 10] [--channel awgn|rayleigh]
"""

import argparse
import os

import numpy as np

from fiveg.tables import MSL_RUN, load
from fiveg.search import evaluate_all
from fiveg.style import CAT, OUT, setup
from fiveg.link import mcs_table
from fiveg.scoring import table_score

DIR = "equal_bandwidth"
KHZ_PER_RE = 30 * 20e6 / (2000 * 7344) / 1e3
TASKS = {"imgc": "accuracy (%)", "textc": "accuracy (%)", "msa": "accuracy (%)",
         "vqa": "VQA accuracy (%)", "imgr": "PSNR (dB)"}


def curve(T, snr, mcs, channel, budgets):
    rows = [r for r in evaluate_all(T, [snr], mcs, 1.0, channel=channel)]
    nothing = float(table_score(T)[0, 0].float().mean())
    pts = sorted((r["res"], r["acc"]) for r in rows)
    out, best, i = [], nothing, 0
    for b in budgets:
        while i < len(pts) and pts[i][0] <= b:
            best = max(best, pts[i][1])
            i += 1
        out.append(best)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snr", type=float, default=10.0)
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh", "rayleigh-item"])
    a = p.parse_args()
    mcs = mcs_table()
    run = {**MSL_RUN, "imgr": "msl_imgr_paper_norec"}
    budgets = np.unique(np.round(np.logspace(0, 4.7, 300))).astype(int)
    khz = budgets * KHZ_PER_RE
    os.makedirs(os.path.join(OUT, DIR), exist_ok=True)
    plt = setup()
    print(f"[fixed bandwidth] SNR {a.snr:g} dB, {a.channel}")
    for task, ylab in TASKS.items():
        M, U = load(run[task]), load(f"udeepsc_{task}")
        psnr = task == "imgr"
        k = 1 if psnr else 100
        cm = [v * k for v in curve(M, a.snr, mcs, a.channel, budgets)]
        cu = [v * k for v in curve(U, a.snr, mcs, a.channel, budgets)]
        for bw in (1, 2, 5, 10, 20, 50, 100):
            j = int(np.searchsorted(khz, bw, side="right")) - 1
            if j >= 0:
                print(f"  {task:5s} {bw:4d} kHz: MSL {cm[j]:6.2f}  U-DeepSC {cu[j]:6.2f}  gain {cm[j] - cu[j]:+6.2f}"
                      f" {'dB' if psnr else 'pp'}")
        with plt.rc_context({"font.size": 13, "lines.linewidth": 2.6}):
            fig, ax = plt.subplots(figsize=(8.5, 4.6))
            ax.plot(khz, cm, color=CAT[0], label="MSL", drawstyle="steps-post")
            ax.plot(khz, cu, color=CAT[1], label="U-DeepSC", drawstyle="steps-post")
            ax.fill_between(khz, cu, cm, where=np.array(cm) >= np.array(cu), step="post",
                            color=CAT[0], alpha=0.10, linewidth=0)
            ax.set_xscale("log", base=10)
            ch = [j for j in range(1, len(khz)) if cm[j] != cm[j - 1] or cu[j] != cu[j - 1]]
            ax.set_xlim(khz[max(ch[0] - 1, 0)] / 1.5, min(khz[ch[-1]] * 1.5, khz[-1]))
            ax.set_xlabel("bandwidth per user at 30 messages/s (kHz)")
            ax.set_ylabel(ylab)
            ax.legend(fontsize=12, frameon=False, loc="lower right")
            sfx = "" if a.channel == "awgn" else "_" + a.channel
            fig.savefig(os.path.join(OUT, DIR, f"{task}_quality_vs_bandwidth{sfx}.pdf"), bbox_inches="tight")
            plt.close(fig)


RES_PER_MSG = 480


def summary(channel="awgn", res_per_msg=RES_PER_MSG, unified=False):
    """Gain of MSL at a fixed budget, vs SNR"""
    from fiveg import link
    from fiveg.style import SNRS
    link.TBS_ROUND = False
    mcs = mcs_table()
    run = {**MSL_RUN, "imgr": "msl_imgr_paper_norec"}
    names = {"imgc": "image classification", "textc": "text classification", "msa": "sentiment",
             "vqa": "VQA", "imgr": "image reconstruction (dB)"}
    plt = setup()
    print(f"[fixed bandwidth summary] {'unified' if unified else 'per-task'} models, {res_per_msg} REs/message = {res_per_msg * KHZ_PER_RE:.1f} kHz/user, {channel}")
    with plt.rc_context({"font.size": 13, "lines.linewidth": 2.6}):
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        for (task, _), col in zip(TASKS.items(), CAT):
            k = 1 if task == "imgr" else 100
            g = []
            pair = ((f"msl_unified_{task}", f"udeepsc_unified_{task}") if unified
                    else (run[task], f"udeepsc_{task}"))
            for T in (load(pair[0]), load(pair[1])):
                rows = evaluate_all(T, SNRS, mcs, 1.0, channel=channel)
                nothing = float(table_score(T)[0, 0].float().mean())
                g.append([k * max([nothing] + [r["acc"] for r in rows if r["snr"] == s and r["res"] <= res_per_msg])
                          for s in SNRS])
            gain = [a - b for a, b in zip(*g)]
            print(f"  {task:5s}: " + "  ".join(f"{s:+.0f}dB {v:+.1f}" for s, v in zip(SNRS, gain) if s % 5 == 0))
            ax.plot(SNRS, gain, color=col, label=names[task])
        ax.axhline(0, color="0.6", linewidth=1)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("quality gain of MSL (points; dB for images)")
        ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        sfx = ("_unified" if unified else "_per_task") + ("" if channel == "awgn" else "_" + channel)
        fig.savefig(os.path.join(OUT, DIR, f"summary_fixed_bandwidth{sfx}.pdf"), bbox_inches="tight")
        plt.close(fig)


def examples(unified=False, channel="awgn", res_per_msg=RES_PER_MSG):
    """Quality vs SNR at the fixed budget for imgc and imgr, one chart per task (own y axis)"""
    from fiveg import link
    from fiveg.style import SNRS
    link.TBS_ROUND = False
    mcs = mcs_table()
    run = {**MSL_RUN, "imgr": "msl_imgr_paper_norec"}
    plt = setup()
    tag = "unified" if unified else "per_task"
    for task, ylab, k in (("imgc", "accuracy (%)", 100), ("imgr", "PSNR (dB)", 1)):
        pair = (f"msl_unified_{task}", f"udeepsc_unified_{task}") if unified else (run[task], f"udeepsc_{task}")
        with plt.rc_context({"font.size": 14, "lines.linewidth": 2.6}):
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            for (name, col), r in zip((("MSL", CAT[0]), ("U-DeepSC", CAT[1])), pair):
                T = load(r)
                rows = evaluate_all(T, SNRS, mcs, 1.0, channel=channel)
                nothing = float(table_score(T)[0, 0].float().mean())
                y = [k * max([nothing] + [x["acc"] for x in rows if x["snr"] == s and x["res"] <= res_per_msg])
                     for s in SNRS]
                ax.plot(SNRS, y, color=col, label=name)
                print(f"  [{tag} {channel} {res_per_msg} REs] {task} {name}: "
                      + "  ".join(f"{s:+.0f}dB {v:.1f}" for s, v in zip(SNRS, y) if s % 5 == 0))
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylab)
            ax.legend(fontsize=12, frameon=False, loc="center right" if task == "imgc" else "upper left")
            sfx = "" if channel == "awgn" else "_" + channel
            fig.savefig(os.path.join(OUT, DIR, f"fixed_bandwidth_{task}_{tag}{sfx}.pdf"), bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--summary" in sys.argv:
        for uni in (False, True):
            for ch in ("awgn", "rayleigh"):
                summary(ch, unified=uni)
    elif "--examples" in sys.argv:
        for uni in (False, True):
            for ch in ("awgn", "rayleigh"):
                examples(unified=uni, channel=ch)
    else:
        main()
