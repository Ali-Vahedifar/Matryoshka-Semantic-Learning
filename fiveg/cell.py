"""K users share one slot of a UMi cell.

    python -m fiveg.cell --task imgc --channel rayleigh
"""

import argparse
import heapq
import math
import os
import random

from fiveg.tables import MSL_RUN, clean, load
from fiveg.search import evaluate_all
from fiveg.style import CAT, OUT, save, setup
from fiveg.link import mcs_table
from fiveg.scoring import table_score

SNR_GRID = [float(s) for s in range(-10, 26)]
RE_PER_SLOT, CCE_PER_SLOT = 7344, 17
KS = [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]
DIR = "cell"


def umi_snr_db(d, rng, fc=3.5, p_tx=23.0, nf=5.0, bw=20e6):
    p_los = min(18 / d, 1) * (1 - math.exp(-d / 36)) + math.exp(-d / 36)
    pl_los = 32.4 + 21 * math.log10(d) + 20 * math.log10(fc)
    if rng.random() < p_los:
        pl = pl_los + rng.gauss(0, 4.0)
    else:
        pl_n = 35.3 * math.log10(d) + 22.4 + 21.3 * math.log10(fc) - 0.3 * (1.5 - 1.5)
        pl = max(pl_los, pl_n) + rng.gauss(0, 7.82)
    noise = -174 + 10 * math.log10(bw) + nf
    return p_tx - pl - noise


def drop(K, rng, r_max=150.0, r_min=10.0):
    out = []
    for _ in range(K):
        d = math.sqrt(rng.uniform(r_min ** 2, r_max ** 2))
        out.append(umi_snr_db(d, rng))
    return out


def cces(snr):
    return 1 if snr >= 10 else 2 if snr >= 4 else 4 if snr >= 0 else 8 if snr >= -4 else 16


def fronts(T, mcs, channel):
    """{snr: [(REs, score)] Pareto front, cheapest first} and the 'nothing sent' score"""
    rows = evaluate_all(T, SNR_GRID, mcs, 1.0, channel=channel)
    out = {}
    for s in SNR_GRID:
        pts = sorted(((r["res"], r["acc"]) for r in rows if r["snr"] == s), key=lambda t: (t[0], -t[1]))
        front, best = [], -1e9
        for res, acc in pts:
            if acc > best + 1e-9:
                front.append((res, acc))
                best = acc
        out[s] = front
    nothing = float(table_score(T)[0, 0].float().mean())
    return out, nothing


def convex(front, base):
    """Upper convex hull of [(0, base)] + front: the greedy's increments"""
    pts = [(0, base)] + [p for p in front if p[1] > base]
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (y2 - y1) * (p[0] - x1) <= (p[1] - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def grid(s):
    return max(SNR_GRID[0], min(SNR_GRID[-1], float(math.floor(s))))


POWER_ON_PRBS = True  # False: 23 dBm spread over 20 MHz
BW_HZ, PRB_HZ, PRB_RES, PRBS = 20e6, 360e3, 144, 51


def ue_cost(snr_full, F, target, batch=1, period_slots=1):
    """Cheapest REs that meet the target, or None"""
    def at(s):
        if s < SNR_GRID[0]:
            return None
        ok = [res for res, acc in F[grid(s)] if acc >= target]
        return min(ok) if ok else None
    if not POWER_ON_PRBS:
        return at(snr_full)
    M = 1
    while True:
        c = at(snr_full + 10 * math.log10(BW_HZ / (M * PRB_HZ)))
        if c is None:
            return None
        need = max(1, math.ceil(math.ceil(batch * c / PRB_RES) / period_slots))
        if need <= M:
            return c
        if need > PRBS:
            return None
        M = need


def served(snrs, F, target, control):
    cost = []
    for s in snrs:
        if s < SNR_GRID[0]:
            continue
        ok = [res for res, acc in F[grid(s)] if acc >= target]
        if ok:
            cost.append((min(ok), cces(s) if control else 0))
    cost.sort()
    re_left, cce_left, n = RE_PER_SLOT, CCE_PER_SLOT, 0
    for res, c in cost:
        if res <= re_left and (not control or c <= cce_left):
            re_left -= res
            cce_left -= c
            n += 1
    return n


def quality(snrs, F, nothing, control):
    total = nothing * len(snrs)
    heap = []
    hulls = []
    for i, s in enumerate(snrs):
        h = convex(F[grid(s)], nothing) if s >= SNR_GRID[0] else [(0, nothing)]
        hulls.append(h)
        if len(h) > 1:
            dx, dy = h[1][0] - h[0][0], h[1][1] - h[0][1]
            heapq.heappush(heap, (-dy / max(dx, 1e-9), i, 1))
    re_left, cce_left = RE_PER_SLOT, CCE_PER_SLOT
    while heap:
        _, i, k = heapq.heappop(heap)
        h = hulls[i]
        dx, dy = h[k][0] - h[k - 1][0], h[k][1] - h[k - 1][1]
        c = cces(snrs[i]) if (control and k == 1) else 0
        if dx > re_left or c > cce_left:
            continue
        re_left -= dx
        cce_left -= c
        total += dy
        if k + 1 < len(h):
            dx2, dy2 = h[k + 1][0] - h[k][0], h[k + 1][1] - h[k][1]
            heapq.heappush(heap, (-dy2 / max(dx2, 1e-9), i, k + 1))
    return total / len(snrs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="imgc")
    p.add_argument("--msl", default=None, help="MSL table (default: the per-task network-study table)")
    p.add_argument("--comp", default=None, help="competitor table (default: udeepsc_<task>)")
    p.add_argument("--target", type=float, default=None, help="default: competitor's best clean score")
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh", "rayleigh-item"])
    p.add_argument("--control", default="pdcch", choices=["pdcch", "none"])
    p.add_argument("--drops", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run = {**MSL_RUN, "imgr": "msl_imgr_paper_norec"}
    M, U = load(a.msl or run[a.task]), load(a.comp or f"udeepsc_{a.task}")
    mcs = mcs_table()
    FM, nm = fronts(M, mcs, a.channel)
    FU, nu = fronts(U, mcs, a.channel)
    psnr = M.get("metric") == "psnr"
    target = a.target if a.target is not None else math.floor(
        min(clean(U), max(acc for f in FU.values() for _, acc in f)) * (10 if psnr else 1000)) / (10 if psnr else 1000)
    control = a.control == "pdcch"
    tgt = f"{target:.1f} dB" if psnr else f"{target * 100:.1f}%"
    print(f"[cell] {a.task}: target {tgt}, channel {a.channel}, control {a.control}, {a.drops} drops")

    rng = random.Random(a.seed)
    res = {k: {"MSL": [0.0, 0.0], "U-DeepSC": [0.0, 0.0]} for k in KS}
    for K in KS:
        for _ in range(a.drops):
            snrs = drop(K, rng)
            for name, F, nth in (("MSL", FM, nm), ("U-DeepSC", FU, nu)):
                res[K][name][0] += served(snrs, F, target, control) / a.drops
                res[K][name][1] += quality(snrs, F, nth, control) / a.drops
        print(f"  K={K:4d}: served at target  MSL {res[K]['MSL'][0]:6.1f}  U-DeepSC {res[K]['U-DeepSC'][0]:6.1f}"
              f"   | mean score  MSL {res[K]['MSL'][1]:.3f}  U-DeepSC {res[K]['U-DeepSC'][1]:.3f}")

    os.makedirs(os.path.join(OUT, DIR), exist_ok=True)
    sfx = ("" if a.channel == "awgn" else "_" + a.channel) + ("" if control else "_nocontrol")
    if a.msl:
        sfx += "_" + os.path.basename(a.msl)
    plt = setup()
    for idx, (what, ylab) in enumerate((("served", "users served at target per slot"),
                                        ("quality", "mean score per user"))):
        with plt.rc_context({"font.size": 13, "lines.linewidth": 2.6}):
            fig, ax = plt.subplots(figsize=(8.5, 4.6))
            for name, col in (("MSL", CAT[0]), ("U-DeepSC", CAT[1])):
                ax.plot(KS, [res[k][name][idx] for k in KS], color=col, label=name, marker="o", markersize=5)
            if what == "served":
                ax.plot(KS, KS, color="0.7", linewidth=1.2, linestyle="--", label="all users")
                ax.set_yscale("log", base=10)
            elif psnr:
                ax.set_ylabel("mean PSNR per user (dB)")
            ax.set_xscale("log", base=2)
            ax.set_xticks(KS, [str(k) for k in KS])
            ax.set_xlabel("users in the cell (K)")
            if not (what == "quality" and psnr):
                ax.set_ylabel(ylab)
            ax.legend(fontsize=12, frameon=False)
            save(plt, fig, f"{DIR}/{a.task}_{what}{sfx}")


if __name__ == "__main__":
    main()
