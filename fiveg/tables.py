"""Messages per slot vs SNR, one model per task.

    python -m fiveg.tables [--channel awgn|rayleigh|rayleigh-item]
"""

import argparse
import math
import os

import torch

from fiveg.search import cheapest, evaluate_all
from fiveg.style import CAT, INK, RE_PER_SLOT, SNRS, save, setup
from fiveg.link import mcs_table
from fiveg.scoring import table_score

MOD = {2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM"}
MSL_RUN = {"imgc": "msl_imgc_G10", "imgr": "msl_imgr_G10", "textc": "msl_textc_G10",
           "msa": "msl_msa_G10", "vqa": "msl_vqa_G10"}
CHANNEL = "awgn"
ITEM = {"imgc": "images", "imgr": "images", "textc": "sentences", "msa": "video clips",
        "vqa": "questions"}


def load(run):
    return torch.load(f"runs/fiveg/table/{run}/digital_table.pt", weights_only=False)


def clean(T):
    G, off = T["G"], T["offset"]
    return float(table_score(T)[T["q"].index(0), off[G] + 2 ** G - 1].float().mean())


def figure(plt, task, target=None, ours="MSL", run=None, unit="slot", comp_run=None, name=None, all_line=True):
    """unit "slot": items per slot; "re": REs per item (same savings)"""
    Y = (lambda r: RE_PER_SLOT / r["res"]) if unit == "slot" else (lambda r: r["res"])
    M, U = load(run or MSL_RUN[task]), load(comp_run or f"udeepsc_{task}")
    metric = M.get("metric", "accuracy")
    own = target is None
    mcs = mcs_table()
    ru = evaluate_all(U, SNRS, mcs, 1.0, channel=CHANNEL)
    if own:
        target = clean(U)
        if not any(r["acc"] >= target for r in ru):
            # quantisation keeps U-DeepSC just below its unquantised score
            best = max(r["acc"] for r in ru)
            target = math.floor(best * (10 if metric == "psnr" else 1000)) / (10 if metric == "psnr" else 1000)
    rm = evaluate_all(M, SNRS, mcs, 1.0, channel=CHANNEL)
    G = M["G"]
    lines = {f"{ours}, minimal segments": [], f"{ours}, all {G} segments": [], "U-DeepSC": []}
    for s in SNRS:
        rs = [r for r in rm if r["snr"] == s]
        lines[f"{ours}, minimal segments"].append(cheapest(rs, target))
        lines[f"{ours}, all {G} segments"].append(cheapest([r for r in rs if r["m"] == G], target))
        lines["U-DeepSC"].append(cheapest([r for r in ru if r["snr"] == s], target))
    tgt = f"{target * 100:.1f}%" if metric == "accuracy" else f"{target:.1f} dB"
    print(f"\n{task}: target {tgt} ({'U-DeepSC on the link' if own else 'given'}); "
          f"{ours} clean {clean(M) if metric == 'psnr' else clean(M) * 100:.1f}, "
          f"U-DeepSC clean {clean(U) if metric == 'psnr' else clean(U) * 100:.1f}")
    print("  SNR | " + " | ".join(lines))
    for i, s in enumerate(SNRS):
        if s % 5 == 0:
            print(f"  {s:+3.0f} | " + " | ".join(
                f"{v[i]['res']} REs (m={v[i]['m']}, q={v[i]['q']}, {MOD[v[i]['Qm']]} {v[i]['R']:.2f})"
                if v[i] else "--" for v in lines.values()))

    mn, ud = lines[f"{ours}, minimal segments"], lines["U-DeepSC"]
    with plt.rc_context({"font.size": 13, "lines.linewidth": 2.6}):
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        for (lab, b), col in zip(lines.items(), (CAT[0], CAT[5], CAT[1])):
            if not all_line and lab.startswith(f"{ours}, all "):
                continue
            y = [Y(r) if r else float("nan") for r in b]
            if any(v == v for v in y):
                ax.plot(SNRS, y, color=col, label=lab)
        both = [i for i in range(len(SNRS)) if mn[i] and ud[i]]
        if both:
            ya = [Y(mn[i]) for i in both]
            yb = [Y(ud[i]) for i in both]
            ax.fill_between([SNRS[i] for i in both], yb, ya, color=CAT[0], alpha=0.10, linewidth=0)
            for s in (-5, 5, 15, 22):
                i = SNRS.index(float(s))
                if i in both:
                    saved = 1 - mn[i]["res"] / ud[i]["res"]
                    ym = (Y(mn[i]) * Y(ud[i])) ** 0.5
                    txt = f"{saved * 100:.0f}% saved" if saved >= 0 else f"{-saved * 100:.0f}% more"
                    ax.text(s, ym, txt, ha="center", va="center", fontsize=13, color=INK,
                            weight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
        ax.set_yscale("log", base=10)
        ticks = [0.1, 1, 10, 100, 1000, 10000, 100000]
        ys = [Y(r) for b in lines.values() for r in b if r]
        keep = [t for t in ticks if min(ys) / 10 <= t <= max(ys) * 10]
        ax.set_yticks(keep, [f"{t:g}" for t in keep])
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(f"{ITEM[task]} per slot" if unit == "slot" else f"REs per {ITEM[task][:-1]}")
        ax.legend(fontsize=12, loc="upper left" if unit == "slot" else "upper right", frameon=False)
        top = ax.secondary_xaxis("top")
        tk = [t for t in (-10, -5, 0, 5, 10, 15, 20, 25) if mn[SNRS.index(float(t))]]
        top.set_xticks(tk, [f"{MOD[mn[SNRS.index(float(t))]['Qm']]}\n{mn[SNRS.index(float(t))]['R']:.2f}"
                            for t in tk], fontsize=11)
        top.set_xlabel(f"MCS chosen for {ours} (modulation, code rate)", fontsize=12)
        suffix = "" if own else f"_{target:g}dB" if metric == "psnr" else f"_{target * 100:g}"
        save(plt, fig, name if name else f"per_task/{task}_vs_udeepsc_savings{suffix}{'' if unit == 'slot' else '_REs'}{'' if CHANNEL == 'awgn' else '_' + CHANNEL}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unit", default="slot", choices=["slot", "re"], help="y axis: items per slot or REs per item")
    p.add_argument("--target-imgr", type=float, default=20.0, help="imgr target PSNR")
    p.add_argument("--channel", default="awgn", choices=["awgn", "rayleigh", "rayleigh-item"])
    a = p.parse_args()
    global CHANNEL
    CHANNEL = a.channel
    plt = setup()
    for task in ("imgc", "textc", "msa", "vqa"):
        if os.path.exists(f"runs/fiveg/table/{MSL_RUN[task]}/digital_table.pt") and \
                os.path.exists(f"runs/fiveg/table/udeepsc_{task}/digital_table.pt"):
            figure(plt, task, unit=a.unit)
        else:
            print(f"{task}: tables missing, skipped")
    figure(plt, "imgr", a.target_imgr, run="msl_imgr_paper_norec", unit=a.unit)


if __name__ == "__main__":
    main()
