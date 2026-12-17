"""Quality target under fading: lost + 0.9 x (best - lost) of U-DeepSC.

    python -m fiveg.target [--frac 0.9]
"""

import argparse
import json
import math
import os

import torch

from fiveg import harq as fb
from fiveg import link
from fiveg.tables import load
from fiveg.search import cheapest, evaluate_all
from fiveg.style import CAT, OUT, SNRS, setup
from fiveg.scoring import table_score

TASKS = [("imgc", "image classification"), ("textc", "text classification"), ("msa", "sentiment"),
         ("vqa", "VQA"), ("imgr", "image reconstruction")]
MSL_RUN = {"imgc": "msl_imgc_G10", "textc": "msl_textc_G10", "msa": "msl_msa_G10",
           "vqa": "msl_vqa_G10", "imgr": "msl_imgr_paper_norec"}
FRACS = (0.8, 0.9, 0.95, 1.0)
SHOW = (-5, 0, 5, 10, 15, 20, 25)


def fair(urun, frac):
    U = torch.load(f"runs/fiveg/table/{urun}/digital_table.pt", weights_only=False)
    S = table_score(U).float().mean(-1)
    off, qs = U["offset"], [i for i, q in enumerate(U["q"]) if q]
    best = max(float(S[i, off[1] + 1]) for i in qs)
    lost = float(S[qs[0], off[1]])
    t = lost + frac * (best - lost)
    k = 10 if U.get("metric") == "psnr" else 1000
    return math.floor(t * k) / k, best, lost


def saving(mr, ur):
    return [100 * (1 - m["res"] / u["res"]) if m and u else float("nan") for m, u in zip(mr, ur)]


def fmt_t(task, t):
    return f"{t:.1f} dB" if task == "imgr" else f"{100 * t:.1f}%"


def line(vals):
    return "  ".join(f"{s:+.0f}dB {'  -' if math.isnan(v) else f'{v:3.0f}'}" for s, v in zip(SNRS, vals) if s in SHOW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.9)
    ap.add_argument("--plot-only", action="store_true", help="redraw from fair_target.json")
    a = ap.parse_args()
    mcs = link.mcs_table()
    out = {"frac": a.frac, "snrs": SNRS, "one_shot": {}, "one_shot_unified": {}, "harq": {}}

    for uni in (False, True):
        key = "one_shot_unified" if uni else "one_shot"
        print(f"\n== one shot, one fade per message, {'single models' if uni else 'per-task models'}", flush=True)
        for task, _ in TASKS:
            mrun = f"msl_unified_{task}" if uni else MSL_RUN[task]
            urun = f"udeepsc_unified_{task}" if uni else f"udeepsc_{task}"
            rm = evaluate_all(load(mrun), SNRS, mcs, 1.0, channel="rayleigh-item")
            ru = evaluate_all(load(urun), SNRS, mcs, 1.0, channel="rayleigh-item")
            per = {}
            targets = [(f, fair(urun, f)[0]) for f in FRACS]
            if task == "imgr" and not uni:
                targets.append(("20dB", 20.0))
            for f, t in targets:
                ms = [cheapest([r for r in rm if r["snr"] == s], t) for s in SNRS]
                us = [cheapest([r for r in ru if r["snr"] == s], t) for s in SNRS]
                per[str(f)] = {"target": t, "saving": saving(ms, us),
                               "bler_msl": [m["bler_max"] if m else None for m in ms],
                               "bler_udeepsc": [u["bler_max"] if u else None for u in us]}
                print(f"  {task:5s} frac {f!s:5s} target {fmt_t(task, t):>8s}: {line(per[str(f)]['saving'])}", flush=True)
            out[key][task] = per

    print("\n== retransmissions (<= 4), per-task models", flush=True)
    for task, _ in TASKS:
        P = torch.load(f"runs/fiveg/table/{MSL_RUN[task]}/prefix_table.pt", weights_only=False)
        U = torch.load(f"runs/fiveg/table/udeepsc_{task}/digital_table.pt", weights_only=False)
        targets = [(a.frac, fair(f"udeepsc_{task}", a.frac)[0])] + ([("20dB", 20.0)] if task == "imgr" else [])
        out["harq"][task] = {}
        for f, t in targets:
            r = {}
            for fading in ("indep", "static"):
                r[fading] = (fb.msl(P, mcs, fading, 4, t, feedback=True), fb.udeepsc(U, mcs, fading, 4, t))
            mix = []
            for i in range(len(SNRS)):
                m = [r[fd][0][i] for fd in ("indep", "static")]
                u = [r[fd][1][i] for fd in ("indep", "static")]
                mix.append(100 * (1 - sum(x["res"] for x in m) / sum(x["res"] for x in u))
                           if all(m) and all(u) else float("nan"))
            res = {"target": t, "moving": saving(*r["indep"]), "slow": saving(*r["static"]), "mixed": mix,
                   "tx": {fd: [[x["tx"] if x else None for x in r[fd][j]] for j in (0, 1)] for fd in r}}
            out["harq"][task][str(f)] = res
            for k in ("moving", "slow", "mixed"):
                print(f"  {task:5s} target {fmt_t(task, t):>8s} {k:6s}: {line(res[k])}", flush=True)

    os.makedirs("runs/fiveg/harq", exist_ok=True)
    json.dump(out, open("runs/fiveg/harq/fair_target.json", "w"))
    plot(out, a.frac)


def plot(out, frac):
    """Figures from fair_target.json; per-task image reconstruction at the 20 dB target"""
    plt = setup()
    os.makedirs(os.path.join(OUT, "harq"), exist_ok=True)
    figs = (("summary_fading_fair", out["one_shot"], "one"), ("summary_fading_fair_unified", out["one_shot_unified"], "one"),
            ("summary_harq_mixed_fair", out["harq"], "mixed"))
    with plt.rc_context({"font.size": 13, "lines.linewidth": 2.6}):
        for name, data, kind in figs:
            fig, ax = plt.subplots(figsize=(10.5, 4.8))
            for (task, label), col in zip(TASKS, CAT):
                d = data[task]["20dB"] if "20dB" in data[task] else data[task][str(frac)]
                y = d["saving"] if kind == "one" else d["mixed"]
                ax.plot(SNRS, y, color=col, label=f"{label} (target {fmt_t(task, d['target'])})")
            ax.set_ylim(0, 100)
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel("REs saved vs U-DeepSC (%)")
            ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
            fig.savefig(os.path.join(OUT, "harq", f"{name}.pdf"), bbox_inches="tight")
            plt.close(fig)
    print("wrote figures/fiveg/harq/summary_{fading_fair,fading_fair_unified,harq_mixed_fair}.pdf", flush=True)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        o = json.load(open("runs/fiveg/harq/fair_target.json"))
        plot(o, o["frac"])
    else:
        main()
