"""Rate and bandwidth per user in a cell of 10.

    python -m fiveg.cell_bandwidth
"""

import math
import os
import random

import numpy as np

from fiveg.tables import MSL_RUN, clean, load
from fiveg.style import CAT, OUT, setup
from fiveg.link import mcs_table
from fiveg import link

# messages share a grant, so padding is charged per PRB, not per message
link.TBS_ROUND = False
from fiveg.cell import CCE_PER_SLOT, DIR, RE_PER_SLOT, cces, drop, fronts, ue_cost

SLOTS_PER_S, PERIOD_S, UNIT = 2000, 0.1, 144
HZ_PER_RE_S = 20e6 / (SLOTS_PER_S * RE_PER_SLOT)  # 20 MHz carries 2,000 x 7,344 data REs/s
TASKS = [("imgc", None, "image\nclassification"), ("textc", None, "text\nclassification"),
         ("msa", None, "sentiment"), ("vqa", None, "VQA"), ("imgr", 20.0, "image\nreconstruction")]
CHANNEL = "rayleigh"


def options(task, target, mcs):
    run = {**MSL_RUN, "imgr": "msl_imgr_paper_norec"}
    M, U = load(run[task]), load(f"udeepsc_{task}")
    FM, _ = fronts(M, mcs, CHANNEL)
    FU, _ = fronts(U, mcs, CHANNEL)
    if target is None:
        best = max(acc for f in FU.values() for _, acc in f)
        target = math.floor(min(clean(U), best) * 1000) / 1000
    return {"MSL": FM, "U-DeepSC": FU}, target


def cost(snr, F, target):
    """REs per image, or None"""
    return ue_cost(snr, F, target, batch=math.ceil(30 * PERIOD_S), period_slots=round(PERIOD_S * SLOTS_PER_S))


def load_of(costs, snrs, rate):
    """(PRB-units/s, CCEs/s) to carry `rate` images/s for every user"""
    grants = 1 / PERIOD_S
    batch = max(1, math.ceil(rate * PERIOD_S))
    units = sum(grants * math.ceil(batch * c / UNIT) for c in costs)
    cce = sum(grants * cces(s) for s in snrs)
    return units, cce


def max_rate(costs, snrs):
    U, C = SLOTS_PER_S * (RE_PER_SLOT // UNIT), SLOTS_PER_S * CCE_PER_SLOT
    if not costs or load_of(costs, snrs, 1)[1] > C:
        return 0.0
    lo, hi = 1.0, 1e6
    for _ in range(60):
        mid = (lo + hi) / 2
        u, _ = load_of(costs, snrs, mid)
        lo, hi = (mid, hi) if u <= U else (lo, mid)
    return lo


def main(drops=200, seed=0):
    mcs = mcs_table()
    rng = random.Random(seed)
    os.makedirs(os.path.join(OUT, DIR), exist_ok=True)
    plt = setup()
    rate = {m: [] for m in ("MSL", "U-DeepSC")}
    bw = {m: [] for m in ("MSL", "U-DeepSC")}
    share_F = None
    print(f"[cell] {CHANNEL}, 10 users/cell, grant every {PERIOD_S * 1000:g} ms, whole PRBs")
    for task, target, _ in TASKS:
        F, tgt = options(task, target, mcs)
        if task == "imgr":
            share_F, share_tgt = F, tgt
        r_acc = {m: [] for m in F}
        b_acc = {m: [] for m in F}
        cov = {m: [] for m in F}
        for _ in range(drops):
            snrs = drop(10, rng)
            for m, Fm in F.items():
                c = [(cost(s, Fm, tgt), s) for s in snrs]
                ok = [(x, s) for x, s in c if x is not None]
                cov[m].append(len(ok) / len(snrs))
                r_acc[m].append(max_rate([x for x, _ in ok], [s for _, s in ok]))
                per = [(1 / PERIOD_S) * math.ceil(math.ceil(30 * PERIOD_S) * x / UNIT) * UNIT * HZ_PER_RE_S
                       for x, _ in ok]
                b_acc[m].append(np.mean(per) if per else float("nan"))
        for m in F:
            rate[m].append(float(np.median(r_acc[m])))
            bw[m].append(float(np.nanmean(b_acc[m])) / 1e3)
        t = f"{tgt:g} dB" if task == "imgr" else f"{tgt * 100:.1f}%"
        print(f"  {task:5s} (target {t}): max rate/user  MSL {rate['MSL'][-1]:8.0f}  U-DeepSC {rate['U-DeepSC'][-1]:8.0f} img/s"
              f" | bandwidth/user @30 img/s  MSL {bw['MSL'][-1]:6.1f}  U-DeepSC {bw['U-DeepSC'][-1]:6.1f} kHz"
              f" | coverage  MSL {np.mean(cov['MSL']) * 100:.0f}%  U-DeepSC {np.mean(cov['U-DeepSC']) * 100:.0f}%")

    labels = [lab for _, _, lab in TASKS]
    x = np.arange(len(TASKS))
    for what, data, ylab in (("rate", rate, "max messages/s per user (10 users, log)"),
                             ("bandwidth", bw, "bandwidth per user at 30 messages/s (kHz)")):
        with plt.rc_context({"font.size": 13}):
            fig, ax = plt.subplots(figsize=(9.5, 4.6))
            for j, (m, col) in enumerate((("MSL", CAT[0]), ("U-DeepSC", CAT[1]))):
                ax.bar(x + (j - 0.5) * 0.38, data[m], 0.38, color=col, label=m)
            ax.set_xticks(x, labels)
            if what == "rate":
                ax.set_yscale("log", base=10)
            ax.set_ylabel(ylab.replace(" (10 users, log)", " (10 users)"))
            ax.legend(fontsize=12, frameon=False)
            fig.savefig(os.path.join(OUT, DIR, f"{what}.pdf"), bbox_inches="tight")
            plt.close(fig)

    Ks = [5, 10, 20, 50, 100, 200]
    left = {m: [] for m in share_F}
    Utot = SLOTS_PER_S * (RE_PER_SLOT // UNIT)
    for K in Ks:
        acc = {m: [] for m in share_F}
        for _ in range(drops):
            snrs = drop(K, rng)
            for m, Fm in share_F.items():
                c = [x for x in (cost(s, Fm, share_tgt) for s in snrs) if x is not None]
                u, _ = load_of(c, snrs, 30)
                acc[m].append(max(0.0, 1 - u / Utot))
        for m in share_F:
            left[m].append(100 * float(np.mean(acc[m])))
        print(f"  share left for broadband, {K:3d} imgr users: MSL {left['MSL'][-1]:5.1f}%  U-DeepSC {left['U-DeepSC'][-1]:5.1f}%")
    with plt.rc_context({"font.size": 13, "lines.linewidth": 2.6}):
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        for m, col in (("MSL", CAT[0]), ("U-DeepSC", CAT[1])):
            ax.plot(Ks, left[m], color=col, label=m, marker="o", markersize=5)
        ax.set_xscale("log", base=10)
        ax.set_xticks(Ks, [str(k) for k in Ks])
        ax.set_ylim(0, 100)
        ax.set_xlabel("MSL / U-DeepSC users in the cell, 30 images/s each")
        ax.set_ylabel("spectrum left for other users (%)")
        ax.legend(fontsize=12, frameon=False)
        fig.savefig(os.path.join(OUT, DIR, "imgr_share.pdf"), bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
