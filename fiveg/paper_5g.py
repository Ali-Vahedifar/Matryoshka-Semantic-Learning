"""Figures and tables of the paper's 5G section.

    python -m fiveg.paper_cell | tee results/fiveg/cell.log
    python -m fiveg.paper_5g [png_dir]
"""
import json
import multiprocessing as mp
import pickle
import os
import re
import sys

import numpy as np

from fiveg import link
from fiveg.tables import load
from fiveg.search import cheapest, evaluate_all, pareto
from fiveg.target import fair
from fiveg.style import INK, INK2, SNRS, setup
from fiveg.equal_bandwidth import KHZ_PER_RE, RES_PER_MSG
from fiveg.latency import delay_curve
from fiveg.link import mcs_table
from fiveg.scoring import table_score

FIGS = "results/fiveg"
NUMS = f"{FIGS}/paper_5g.json"
TASKS = (("imgc", "Image cls.", "Accuracy (%)", 100), ("textc", "Text cls.", "Accuracy (%)", 100),
         ("msa", "Video sent.", "Accuracy (%)", 100), ("vqa", "VQA", "Accuracy (%)", 100),
         ("imgr", "Image rec.", "PSNR (dB)", 1))
TITLE = {"imgc": "Image Classification", "textc": "Text Classification", "msa": "Video Sentiment Analysis",
         "vqa": "Visual Question Answering", "imgr": "Image Reconstruction"}
METHODS = (("MSL", "#C0392B", "-"), ("U-DeepSC", "#8E44AD", "-"))
MARK = {"MSL": "o", "U-DeepSC": "s"}


def mk(name, n, every=8):
    """Marker style for a method; about `every` markers along a dense curve"""
    return dict(marker=MARK[name], ms=3, markevery=1.0 / every if n > 1 else None,
                lw=1.6 if name == "MSL" else 1.3)
TRADEOFF_SNR, LATENCY_SNR = 10.0, 12.0
XLIM = {"imgc": (10, 95), "textc": (50, 80), "msa": (52, 86), "vqa": (25, 51), "imgr": (12, 26)}
COL_W, PAGE_W = 3.5, 7.16
RE_SLOT = 7344

IMGR_RUNS = ("msl_imgr_full3", "udeepsc_imgr")  # image reconstruction: one dedicated model per method
IMGR_TARGET = 20.0  # dB, inside the 20-25 dB range for wireless images


def runs(task):
    if task == "imgr":
        return IMGR_RUNS
    return f"msl_unified_{task}", f"udeepsc_unified_{task}"


CHANNEL = "rayleigh-item"
CACHE = "runs/fiveg/paper_5g_rows"


def target(task):
    """The fading target: lost + 0.9 x (best - lost) of U-DeepSC's table; image reconstruction 20 dB"""
    if task == "imgr":
        return IMGR_TARGET
    return fair(runs(task)[1], 0.9)[0]


def quality(run):
    """Mean test score, full message at 8 bits, nothing lost"""
    T = load(run)
    G, off = T["G"], T["offset"]
    return float(table_score(T)[T["q"].index(8), off[G] + 2 ** G - 1].float().mean())


def prefix_table(run):
    """Per-level scores with nothing lost ([Q, G+1, N]) from the digital table, for fiveg/harq.py"""
    T = load(run)
    G, off = T["G"], T["offset"]
    S = table_score(T)
    idx = [0] + [off[m] + 2 ** m - 1 for m in range(1, G + 1)]
    return {"G": G, "widths": T["widths"], "q": T["q"], "score": S[:, idx, :]}


def harq(task, t, mcs):
    from fiveg import harq as fb
    mrun, urun = runs(task)
    P, U = prefix_table(mrun), load(urun)
    r = {fd: (fb.msl(P, mcs, fd, 4, t, feedback=False), fb.udeepsc(U, mcs, fd, 4, t)) for fd in ("indep", "static")}
    def sv(m, u):
        return [100 * (1 - a["res"] / b["res"]) if a and b else None for a, b in zip(m, u)]
    mixed = []
    for i in range(len(SNRS)):
        m = [r[fd][0][i] for fd in r]
        u = [r[fd][1][i] for fd in r]
        mixed.append(100 * (1 - sum(x["res"] for x in m) / sum(x["res"] for x in u)) if all(m) and all(u) else None)
    return {"moving": sv(*r["indep"]), "static": sv(*r["static"]), "mixed": mixed}


def _rows(job):
    """evaluate_all on the fading link, cached on disk (the fading search takes minutes)"""
    run, snrs, tbs, maps = job
    path = os.path.join(CACHE, f"{run}_{CHANNEL}_tbs{int(tbs)}_{'+'.join(maps)}_{snrs[0]:g}_{snrs[-1]:g}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    link.TBS_ROUND = tbs
    rows = evaluate_all(load(run), snrs, mcs_table(), 1.0, mappings=maps, channel=CHANNEL)
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(rows, open(path, "wb"))
    return rows


def compute():
    both = ("per-segment", "single")
    jobs = {}
    for task, *_ in TASKS:
        for run in runs(task):
            jobs[(run, True)] = (run, SNRS, True, both)
            jobs[(run, False)] = (run, SNRS, False, both)
    for run in runs("imgr"):
        jobs[(run, "lat")] = (run, [LATENCY_SNR], False, ("per-segment",))
    keys = list(jobs)
    with mp.get_context("fork").Pool(min(len(keys), 32)) as pool:
        R = dict(zip(keys, pool.map(_rows, [jobs[k] for k in keys])))
    link.TBS_ROUND = True

    out = {"snrs": SNRS, "channel": CHANNEL, "tradeoff_snr": TRADEOFF_SNR, "tradeoff": {}, "link": {},
           "bandwidth": {}, "latency": {}, "res_per_msg": RES_PER_MSG, "khz_per_user": RES_PER_MSG * KHZ_PER_RE}
    for task, *_ in TASKS:
        mrun, urun = runs(task)
        rm, ru = R[(mrun, True)], R[(urun, True)]
        t = target(task)
        ms = [cheapest([r for r in rm if r["snr"] == s], t) for s in SNRS]
        us = [cheapest([r for r in ru if r["snr"] == s], t) for s in SNRS]
        out["link"][task] = {
            "target": t,
            "saving": [100 * (1 - m["res"] / u["res"]) if m and u else None for m, u in zip(ms, us)],
            "msl": [[m["res"], m["m"], m["q"], m["Qm"], m["R"], m["map"]] if m else None for m in ms],
            "udeepsc": [[u["res"], u["q"], u["Qm"], u["R"]] if u else None for u in us]}
        out["tradeoff"][task] = {name: [(r["res"], r["acc"], r["m"], r["q"]) for r in
                                        pareto([x for x in rows if x["snr"] == TRADEOFF_SNR])]
                                 for name, rows in (("MSL", rm), ("U-DeepSC", ru))}
        print(f"[{CHANNEL}] {task}: target {t:.4f}, saving " + " ".join(
            f"{s:+.0f}:{v:.0f}" for s, v in zip(SNRS, out["link"][task]["saving"]) if v is not None and s % 5 == 0), flush=True)

    for task, *_ in TASKS:
        out["bandwidth"][task] = {}
        for name, run in zip(("MSL", "U-DeepSC"), runs(task)):
            nothing = float(table_score(load(run))[0, 0].float().mean())
            rows = R[(run, False)]
            out["bandwidth"][task][name] = [max([nothing] + [r["acc"] for r in rows if r["snr"] == s and r["res"] <= RES_PER_MSG])
                                            for s in SNRS]
    for piece, res, period_ms in (("fullslot", 144, 10.0), ("minislot", 18, 1.25)):
        n = round(100.0 / period_ms)
        out["latency"][piece] = {"t_ms": [k * period_ms for k in range(n + 1)]}
        for name, run in zip(("MSL", "U-DeepSC"), runs("imgr")):
            out["latency"][piece][name] = delay_curve(load(run), R[(run, "lat")], res, n)
    out["quality"] = {task: {name: quality(run) for name, run in zip(("MSL", "U-DeepSC"), runs(task))}
                      for task, *_ in TASKS}
    out["harq"] = {task: harq(task, out["link"][task]["target"], mcs_table()) for task, *_ in TASKS}
    return out


def first_time(t, y, level=None):
    """First time the receiver holds `level` (default: anything better than nothing)"""
    return next((a for a, b in zip(t, y) if (b > y[0] if level is None else b >= level)), None)


def cell_from_log(path=f"{FIGS}/cell.log"):
    """Numbers printed by fiveg/paper_cell.py"""
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    bw = {t: (float(a), float(b), float(c), float(d)) for t, a, b, c, d in re.findall(
        r"^\s+(\w+)\s+\(target [^)]*\):.*?MSL\s+([\d.]+)\s+U-DeepSC\s+([\d.]+) kHz \| coverage\s+MSL (\d+)%\s+U-DeepSC (\d+)%",
        txt, re.M)}
    share = [(int(k), float(a), float(b)) for k, a, b in re.findall(
        r"share left for broadband,\s+(\d+) imgr users: MSL\s+([\d.]+)%\s+U-DeepSC\s+([\d.]+)%", txt)]
    return {"bandwidth_khz": bw, "share_left": share} if bw and share else None


def style(plt):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                         "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "#333333",
                         "axes.titleweight": "bold", "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "xtick.color": "#333333", "ytick.color": "#333333", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7.5, "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 2})


def method_legend(fig, y=1.0):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, ls=ls, label=n, **{k: v for k, v in mk(n, 1).items() if k != "markevery"})
         for n, c, ls in METHODS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False,
               handlelength=2.2, columnspacing=1.6)


def save(fig, name, png):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name + ".pdf"), bbox_inches="tight", pad_inches=0.01)
    if png:
        fig.savefig(os.path.join(png, name + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.01)


def plot(d, png=None):
    plt = setup()
    style(plt)

    fig, axes = plt.subplots(1, 4, figsize=(PAGE_W, 1.55))
    for ax, (task, label, unit, k) in zip(axes, [t for t in TASKS if t[0] != "msa"]):
        tgt = None if task == "msa" else d["link"][task]["target"]
        eps = 0.15 if task == "imgr" else 0.01
        for name, col, ls in METHODS:
            f = d["tradeoff"][task][name]
            best = max(a for _, a, _, _ in f)
            stop = next(i for i, (_, a, _, _) in enumerate(f)
                        if a >= best - eps and (tgt is None or a >= tgt or best < tgt))
            f = f[:stop + 1]
            ax.step([k * a for _, a, _, _ in f], [r for r, _, _, _ in f], where="pre", color=col, ls=ls, **mk(name, len(f)))
        if tgt is not None:
            ax.axvline(k * tgt, color=INK2, lw=0.7, ls=":", zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(*((8, 4000) if task == "imgr" else (5, 200)))
        f2 = d["tradeoff"][task]
        lo = min(f2[n][0][1] for n in ("MSL", "U-DeepSC"))
        hi = max(f2[n][-1][1] for n in ("MSL", "U-DeepSC"))
        ax.set_xlim(k * lo, k * (hi + 0.03 * (hi - lo)))
        ax.set_xlabel(f"Target {unit[0].lower() + unit[1:] if unit.startswith('A') else unit}")
        ax.set_title(TITLE[task], fontsize=7.5, pad=3)
    axes[0].set_ylabel("REs per instance")
    method_legend(fig, 0.98)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig5g_tradeoff", png)
    plt.close(fig)

    shown = [t for t in TASKS if t[0] != "msa"]
    fig, axes = plt.subplots(1, len(shown), figsize=(PAGE_W, 2.25))
    for ax, (task, label, unit, k) in zip(axes, shown):
        a = d["link"][task]
        for name, key in (("MSL", "msl"), ("U-DeepSC", "udeepsc")):
            idx = [i for i, r in enumerate(a[key]) if r]
            ax.plot([SNRS[i] for i in idx], [RE_SLOT / a[key][i][0] for i in idx],
                    color={n: c for n, c, _ in METHODS}[name], **mk(name, len(idx)))
        both = [i for i, (m, u) in enumerate(zip(a["msl"], a["udeepsc"])) if m and u]
        ax.fill_between([SNRS[i] for i in both], [RE_SLOT / a["udeepsc"][i][0] for i in both],
                        [RE_SLOT / a["msl"][i][0] for i in both], color=METHODS[0][1], alpha=0.10, lw=0)
        i = max(both, key=lambda j: a["saving"][j])
        s_, v = SNRS[i], a["saving"][i]
        lo, hi = RE_SLOT / a["udeepsc"][i][0], RE_SLOT / a["msl"][i][0]
        ax.plot([s_, s_], [lo, hi], color=INK, lw=0.8, zorder=4, clip_on=False)
        ax.plot([s_, s_], [lo, hi], ls="none", marker="o", ms=5, mfc="none", mec=INK, mew=0.8, zorder=5,
                clip_on=False)
        right = s_ < 18
        ax.text(s_ + (1.3 if right else -1.3), (lo * hi) ** 0.5, f"{1 / (1 - v / 100):.1f}\u00d7 instances",
                ha="left" if right else "right", va="center", fontsize=5.8, weight="bold", color=INK, zorder=3,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
        ax.set_yscale("log")
        ax.set_xlim(-11, 26)
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_xlabel("SNR (dB)")
        t = f"{a['target']:.1f} dB" if task == "imgr" else f"{100 * a['target']:.1f}%"
        ax.set_title(f"{TITLE[task]}\ntarget {t}", fontsize=7, pad=4, linespacing=1.3)
    axes[0].set_ylabel("Instances per slot")
    method_legend(fig, 0.98)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig5g_savings", png)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55))
    for ax, task in zip(axes, ("imgc", "imgr")):
        _, label, unit, k = next(t for t in TASKS if t[0] == task)
        for name, col, ls in METHODS:
            ax.plot(SNRS, [k * v for v in d["bandwidth"][task][name]], color=col, ls=ls, **mk(name, len(SNRS)))
        ax.set_xlim(-10, 25)
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(unit)
        ax.set_title(TITLE[task], fontsize=7.5, pad=3)
    method_legend(fig, 0.97)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5g_bandwidth", png)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), sharey=True)
    for ax, (piece, title) in zip(axes, (("fullslot", "Full slot / 10 ms"), ("minislot", "Mini-slot / 1.25 ms"))):
        L = d["latency"][piece]
        for name, col, ls in METHODS:
            ax.step(L["t_ms"], L[name], where="post", color=col, ls=ls, **mk(name, len(L["t_ms"])))
        ax.set_xlim(0, 60)
        lo = min(min(L[n]) for n in ("MSL", "U-DeepSC"))
        hi = max(max(L[n]) for n in ("MSL", "U-DeepSC"))
        ax.set_ylim(lo - 0.5, hi + 0.5)
        ax.set_xlabel("Time (ms)")
        ax.set_title(title, fontsize=8, pad=3)
    axes[0].set_ylabel("PSNR at receiver (dB)")
    method_legend(fig, 0.97)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig5g_latency", png)
    plt.close(fig)

    c = d.get("cell")
    if c:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.65), gridspec_kw={"width_ratios": [1.15, 1]})
        tasks = [t for t in TASKS if t[0] in c["bandwidth_khz"]]
        x = np.arange(len(tasks))
        for j, (name, col, _) in enumerate(METHODS):
            a1.bar(x + (j - 0.5) * 0.38, [c["bandwidth_khz"][t[0]][j] for t in tasks], 0.38, color=col)
        a1.set_xticks(x, [{"imgc": "Img\ncls.", "textc": "Text\ncls.", "msa": "Sent.", "vqa": "VQA",
                           "imgr": "Img\nrec."}[t[0]] for t in tasks], fontsize=6.5)
        a1.set_ylabel("Bandwidth per user (kHz)")
        a1.grid(axis="x", visible=False)
        K = [k for k, _, _ in c["share_left"]]
        for (name, col, ls), j in zip(METHODS, (1, 2)):
            a2.plot(K, [r[j] for r in c["share_left"]], color=col, ls=ls, **mk(name, len(K)))
        a2.set_xscale("log")
        a2.set_xticks([k for k in K if k in (5, 20, 50, 200)], [str(k) for k in K if k in (5, 20, 50, 200)])
        a2.minorticks_off()
        a2.set_ylim(0, 100)
        a2.set_xlabel("Image-rec. users")
        a2.set_ylabel("Carrier left (%)")
        method_legend(fig, 0.97)
        fig.tight_layout(w_pad=1.0)
        save(fig, "fig5g_cell", png)
        plt.close(fig)


def fading_table(d, path=f"{FIGS}/tab5g_fading.tex", show=(0.0, 10.0, 20.0)):
    idx = [d["snrs"].index(s) for s in show]

    def cells(vals):
        return " & ".join("--" if vals[i] is None else f"{vals[i]:.0f}" for i in idx)

    rows, tgts = [], []
    for task, label, unit, k in TASKS:
        t = d["link"][task]["target"]
        rows.append(f"{label} & {cells(d['link'][task]['saving'])} & {cells(d['harq'][task]['mixed'])} \\\\")
        tgts.append(f"{label} {t:.1f}\\,dB" if task == "imgr" else f"{label} {100 * t:.1f}\\%")
    snr_hdr = " & ".join(f"{s:g}\\,dB" for s in show)
    tex = "\n".join([
        "% generated by fiveg/paper_5g.py -- do not edit by hand",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Radio resources saved by MSL against U-DeepSC under block fading (one Rayleigh fade per message, no CSI), in \\%. "
        "One shot: no retransmission. HARQ: up to four transmissions, half the users moving and half static. "
        "-- : U-DeepSC cannot reach the target.}",
        "\\label{tab:5g_fading}",
        "\\small",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}l cccccc@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{One shot} & \\multicolumn{3}{c}{HARQ} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        f"SNR & {snr_hdr} & {snr_hdr} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular*}",
        "\\par\\smallskip",
        "\\parbox{\\columnwidth}{\\scriptsize Targets $\\tau_k$: " + "; ".join(tgts) + ".}",
        "\\end{table}", ""])
    open(path, "w").write(tex)
    print("wrote", path)


def models_table(d, path=f"{FIGS}/tab5g_models.tex"):
    """Quality of the single models, full message at 8 bits, nothing lost (the better one in bold)"""
    names = {"imgc": "Image classification (acc., \\%)", "textc": "Text classification (acc., \\%)",
             "msa": "Video sentiment (acc., \\%)", "vqa": "VQA (acc., \\%)", "imgr": "Image reconstruction$^{\\ast}$ (PSNR, dB)"}
    rows = []
    for task, label, unit, k in TASKS:
        u, m = (k * d["quality"][task][n] for n in ("U-DeepSC", "MSL"))
        cell = lambda v, w: f"\\textbf{{{v:.1f}}}" if v > w else f"{v:.1f}"
        rows.append(f"{names[task]} & {cell(u, m)} & {cell(m, u)} \\\\")
    tex = "\n".join([
        "% generated by fiveg/paper_5g.py -- do not edit by hand",
        "\\begin{table}[t]", "\\centering",
        "\\caption{Quality of the models used in this section, full message quantized to 8 bits, nothing lost.}",
        "\\label{tab:5g_models}", "\\small",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}l c c@{}}", "\\toprule", "Task (metric) & U-DeepSC & MSL \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular*}", "\\par\\smallskip",
        "\\parbox{\\columnwidth}{\\scriptsize $^{\\ast}$Dedicated model per method, trained for this task alone "
        "because it is the heaviest; the other four tasks share one model per method.}", "\\end{table}", ""])
    open(path, "w").write(tex)
    print("wrote", path)


def main():
    png = sys.argv[1] if len(sys.argv) > 1 else None
    d = compute()
    d["cell"] = cell_from_log()
    for piece in ("fullslot", "minislot"):
        L = d["latency"][piece]
        print(f"[latency {piece}] first image MSL {first_time(L['t_ms'], L['MSL'])} ms, "
              f"U-DeepSC {first_time(L['t_ms'], L['U-DeepSC'])} ms; 20 dB: MSL {first_time(L['t_ms'], L['MSL'], 20)} ms, "
              f"U-DeepSC {first_time(L['t_ms'], L['U-DeepSC'], 20)} ms")
    os.makedirs(os.path.dirname(NUMS), exist_ok=True)
    json.dump(d, open(NUMS, "w"))
    plot(d, png)
    fading_table(d)
    models_table(d)


if __name__ == "__main__":
    main()
