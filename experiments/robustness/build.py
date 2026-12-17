"""Tables and figures E1.1 to E1.8, from results/robustness/raw/.

    python -m experiments.robustness.build
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.robustness import lib

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})
RAW = os.path.join(lib.RES, "raw")
METHODS = ("SSCC", "DeepSC", "MU-SC", "VQ-VAE-SC", "U-DeepSC", "MSL")
SCOPE = {"SSCC": lib.TASKS, "DeepSC": ("textr",), "MU-SC": ("vqa",), "VQ-VAE-SC": ("imgc", "imgr"),
         "U-DeepSC": lib.TASKS, "MSL": lib.TASKS}
STYLE = {"MSL": ("#C0392B", "o", "-"), "U-DeepSC": ("#8E44AD", "s", "-"), "MU-SC": ("#2E86C1", "^", "-"),
         "VQ-VAE-SC": ("#27AE60", "D", "-"), "DeepSC": ("#D68910", "v", "-"), "SSCC": ("#7F8C8D", "x", "--")}
LABEL = {"MSL": "MSL (ours)", "U-DeepSC": "U-DeepSC", "MU-SC": "MU-SC", "VQ-VAE-SC": "VQ-VAE-SC",
         "DeepSC": "DeepSC", "SSCC": "SSCC (threshold model)"}
FLAGS = []  # sanity-check violations, saved in summary.json


def raw(method, task):
    p = os.path.join(RAW, f"{method}_{task}", "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def full(r):
    return str(r["G"]) if r["method"] == "MSL" else "1"


def cond(r, k, m=None):
    c = r["conditions"].get(k)
    if c is None:
        return None
    return c["levels"].get(m or full(r))


def missing_reason(method, task):
    if (method, task) in lib.MISSING_CKPT:
        return f"no checkpoint on disk ({lib.MISSING_CKPT[(method, task)]})"
    if task not in SCOPE[method]:
        return "outside the method's task scope"
    return "raw run missing (failed or not finished; see its run.log)"


def retention(r, k):
    """score(k) / score(eps = 0), ratio of the draw means; sd over draw-wise ratios"""
    a, b = cond(r, k), cond(r, "erase|0")
    if a is None or b is None:
        return None, None
    ratios = [x / y for x, y in zip(a["draws"], b["draws"]) if y]
    return a["mean"] / b["mean"], lib.mean_sd(ratios)[1]


def best_idx(vals):
    ok = [(v, i) for i, v in enumerate(vals) if v is not None]
    return max(ok)[1] if ok else None


def save_fig(fig, d, name, caption):
    fig.savefig(os.path.join(d, name + ".pdf"), dpi=600, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    with open(os.path.join(d, "caption.txt"), "a") as f:
        f.write(f"{name}.pdf: {caption}\n")


def new_dir(exp_id):
    d = os.path.join(lib.RES, exp_id)
    os.makedirs(d, exist_ok=True)
    for f in ("caption.txt",):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    return d


def raw_sources(pairs):
    out = {}
    for m, t in pairs:
        r = raw(m, t)
        if r:
            out[f"{m}_{t}"] = {"metrics": os.path.join(RAW, f"{m}_{t}", "metrics.json"),
                               "log": os.path.join(RAW, f"{m}_{t}", "run.log"),
                               "checkpoint": r.get("checkpoint") or r.get("seed_files"),
                               "gpu_hours": r.get("gpu_hours")}
    return out


def write_runlog(d, lines):
    with open(os.path.join(d, "run.log"), "w") as f:
        f.write("\n".join(lines) + "\n")


def sanity():
    for method in METHODS:
        for task in lib.TASKS:
            r = raw(method, task)
            if not r:
                continue
            for k, c in r["conditions"].items():
                for m, v in c["levels"].items():
                    x = v["mean"]
                    tag = f"{method} {task} {k} m={m}"
                    if task == "textr" and not (0 <= x <= 1):
                        FLAGS.append(f"BLEU outside [0, 1]: {tag} = {x:.4f}")
                    if task == "imgr" and not (5 <= x <= 50):
                        FLAGS.append(f"PSNR outside [5, 50] dB: {tag} = {x:.2f}")
                    if task in lib.CHANCE and x < lib.CHANCE[task] - 1e-6:
                        why = " (level 0: no segment received, the head's prior output)" if m == "0" else ""
                        if method == "SSCC":
                            why = (" (SSCC outage: the receiver outputs one fixed class, so the score is that class's "
                                   "share of the test set)")
                        FLAGS.append(f"accuracy below chance ({100 * lib.CHANCE[task]:.0f}%): {tag} = "
                                     f"{100 * x:.1f}%{why}")
                for mn, v in c.get("extra", {}).items():
                    if mn == "psnr" and not (5 <= v["mean"] <= 50):
                        FLAGS.append(f"PSNR outside [5, 50] dB: {method} {task} {k} extra = {v['mean']:.2f}")
            if r["method"] == "MSL":
                G = r["G"]
                for k, c in r["conditions"].items():
                    if c["kind"] not in ("awgn", "rayleigh"):
                        continue
                    q = [c["levels"][str(m)]["mean"] for m in range(1, G + 1)]
                    drops = [(m + 2, q[m] - q[m + 1]) for m in range(G - 1) if q[m + 1] < q[m]]
                    if drops:
                        unit = 100 if task != "imgr" and task != "textr" else 1
                        FLAGS.append(f"non-monotone quality vs prefix: MSL {task} {k}: drops at m = " + ", ".join(
                            f"{m} (-{unit * dv:.3g})" for m, dv in drops))
            for k in r["conditions"]:
                if k.startswith(("erase", "pattern")):
                    ret, _ = retention(r, k)
                    if ret is not None and ret > 1.05:
                        FLAGS.append(f"retention above 105%: {method} {task} {k} = {100 * ret:.1f}%")


def e11():
    d = new_dir("E1.1_erasure_table")
    rows, met = [], {}
    for method in ("DeepSC", "MU-SC", "VQ-VAE-SC", "SSCC", "U-DeepSC", "MSL"):
        met[method] = {}
        for task in lib.TASKS:
            r = raw(method, task) if task in SCOPE[method] else None
            if r is None:
                met[method][task] = {"missing": missing_reason(method, task)} if task in SCOPE[method] else None
                continue
            a, e = cond(r, "erase|0"), cond(r, "erase|0.5")
            ret, rsd = retention(r, "erase|0.5")
            met[method][task] = {"all": a, "erased": e, "retention": ret, "retention_sd": rsd,
                                 "lost_fraction": r["conditions"]["erase|0.5"]["lost_fraction_mean"],
                                 "channel_uses": r["channel_uses"][full(r)]}
    summ = {}
    for method, tasks in met.items():
        have = [t for t in lib.TASKS if tasks.get(t) and "retention" in tasks[t] and tasks[t]["retention"] is not None]
        shared = [t for t in have if t in SCOPE["MSL"]]
        summ[method] = {"tasks": have, "mean_retention": lib.mean_sd([tasks[t]["retention"] for t in have])[0]
                        if have else None}
        if method != "MSL":
            ms_ = [met["MSL"][t]["retention"] for t in shared if met["MSL"].get(t) and met["MSL"][t].get("retention")]
            summ[method]["msl_mean_on_same_tasks"] = lib.mean_sd(ms_)[0] if ms_ else None
    summ["six_task_mean"] = {"MSL": summ["MSL"]["mean_retention"] if len(summ["MSL"]["tasks"]) == 6 else None,
                             "U-DeepSC": summ["U-DeepSC"]["mean_retention"] if len(summ["U-DeepSC"]["tasks"]) == 6
                             else None,
                             "note": "U-DeepSC has no Europarl text-reconstruction checkpoint, so its six-task mean "
                                     "cannot be formed; its mean is over the tasks listed."}
    order = ("DeepSC", "MU-SC", "VQ-VAE-SC", "SSCC", "U-DeepSC", "MSL")
    cols = []
    for task in lib.TASKS:
        for which in ("all", "erased"):
            cols.append([(met[m][task][which]["mean"] if met[m].get(task) and which in met[m][task] else None)
                         for m in order])
    bi = [best_idx(c) for c in cols]
    lines = []
    for i, m in enumerate(order):
        cells = []
        for j, task in enumerate(lib.TASKS):
            v = met[m].get(task)
            for w, which in enumerate(("all", "erased")):
                ci = 2 * j + w
                if v is None:
                    cells.append("{\\ding{55}}")
                elif "missing" in v:
                    cells.append("--")
                else:
                    cells.append(lib.ms(v[which]["mean"], v[which]["sd"], task, ours=(bi[ci] == i)))
        lab = {"MSL": "MSL (ours)", "SSCC": "Conventional (SSCC)$^{\\dagger}$"}.get(m, m)
        lines.append(f"{lab}\n& " + " & ".join(cells) + " \\\\")
    ret = ["% retention = score under 50% erasure / full delivery, 6 dB AWGN (ratio of 10-draw means)"]
    for m in order:
        cells = []
        for task in lib.TASKS:
            v = met[m].get(task)
            cells.append("{\\ding{55}}" if v is None else "--" if "missing" in v else f"{100 * v['retention']:.1f}")
        ret.append(f"{m} & " + " & ".join(cells) + " \\\\")
    tex = ("% E1.1: segment erasure at 6 dB, Table I erasure-block layout: per task `all & 50% erasure`.\n"
           "% MSL: each of its 7 segments lost w.p. 0.5; baselines: 8 equal contiguous blocks, each lost w.p. 0.5.\n"
           "% mean \\pm sd over 10 draws of noise and erasures (SSCC: over its seeds, threshold-model expectation).\n"
           + "\n".join(lines) + "\n\n" + "\n".join(ret) + "\n")
    lib.write_outputs("E1.1_erasure_table", {"experiment": "E1.1", "snr_db": 6.0, "erasure_p": 0.5,
                      "msl_unit": "segment", "baseline_unit": "8 equal contiguous blocks", "draws": lib.DRAWS,
                      "sources": raw_sources([(m, t) for m in order for t in lib.TASKS])},
                      {"per_task": met, "summary": summ}, tex)
    write_runlog(d, ["E1.1 built by build.py from results/robustness/raw/*/metrics.json (raw run logs: "
                     "results/robustness/raw/<method>_<task>/run.log)"])
    return met, summ


def e12():
    d = new_dir("E1.2_erasure_sweep")
    met = {}
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6))
    handles = {}
    for ax, task in zip(axes.flat, lib.TASKS):
        met[task] = {}
        for method in METHODS:
            r = raw(method, task) if task in SCOPE[method] else None
            if r is None:
                if task in SCOPE[method]:
                    met[task][method] = {"missing": missing_reason(method, task)}
                continue
            rows = []
            for e in lib.EPS:
                k = f"erase|{e:g}"
                c = cond(r, k)
                ret, rsd = retention(r, k)
                rows.append({"eps": e, "mean": c["mean"], "sd": c["sd"], "retention": ret, "retention_sd": rsd})
            met[task][method] = rows
            col, mk, ls = STYLE[method]
            h, = ax.plot([x["eps"] for x in rows], [100 * x["retention"] for x in rows], color=col, marker=mk,
                         ls=ls, lw=1.2, ms=2.8)
            handles[method] = h
        ax.axvline(0.2, color="0.4", ls=":", lw=0.8)
        ax.set_title(lib.TASK_LABEL[task], fontsize=7, pad=2)
        ax.set_xlabel("Erasure probability $\\epsilon$")
        ax.set_ylabel("Retention (%)")
        ax.grid(alpha=0.3, lw=0.4)
    ms_ = [m for m in METHODS if m in handles]
    fig.legend([handles[m] for m in ms_], [LABEL[m] for m in ms_], loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(ms_), frameon=False, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
    save_fig(fig, d, "fig_retention_vs_eps",
             "Retention (score under erasure divided by the score with every segment delivered: accuracy, BLEU, or "
             "PSNR in dB) versus erasure probability at 6 dB SNR, MSL segments i.i.d. and baselines in 8 equal "
             "blocks; the dotted line marks MSL's training erasure rate 0.2.")
    tex = ["% E1.2: retention (%) at 6 dB, eps = " + ", ".join(f"{e:g}" for e in lib.EPS)]
    for task in lib.TASKS:
        for method, rows in met[task].items():
            if isinstance(rows, dict):
                tex.append(f"% {task} {method}: {rows['missing']}")
                continue
            tex.append(f"{lib.TASK_LABEL[task]} & {method} & " + " & ".join(
                f"{100 * x['retention']:.1f}" for x in rows) + " \\\\")
    lib.write_outputs("E1.2_erasure_sweep", {"experiment": "E1.2", "snr_db": 6.0, "eps": lib.EPS,
                      "msl_training_erasure_rate": 0.2, "draws": lib.DRAWS,
                      "sources": raw_sources([(m, t) for m in METHODS for t in lib.TASKS])}, met, "\n".join(tex) + "\n")
    write_runlog(d, ["E1.2 built by build.py from results/robustness/raw/*/metrics.json"])
    return met


def e13():
    d = new_dir("E1.3_erasure_pattern")
    pats = (("iid", "erase|0.5"), ("burst", "pattern|burst"), ("tail", "pattern|tail"), ("first", "pattern|first"))
    met, tex = {}, ["% E1.3: 6 dB; score (retention %) [share of channel uses discarded]",
                    "% MSL: iid = each segment lost w.p. 0.5; burst = one contiguous burst of half the channel uses "
                    "(MSL discards every segment it touches); tail = the last segment (= half); first = segment 1 only",
                    "% baselines: iid = 8 blocks w.p. 0.5; burst = 4 consecutive blocks; tail = blocks 5-8; first = block 1"]
    for task in lib.TASKS:
        met[task] = {}
        for method in METHODS:
            r = raw(method, task) if task in SCOPE[method] else None
            if r is None:
                if task in SCOPE[method]:
                    met[task][method] = {"missing": missing_reason(method, task)}
                continue
            row = {}
            for name, k in pats:
                c = cond(r, k)
                ret, rsd = retention(r, k)
                row[name] = {"mean": c["mean"], "sd": c["sd"], "retention": ret,
                             "lost_fraction": r["conditions"][k]["lost_fraction_mean"]}
            met[task][method] = row
            tex.append(f"{lib.TASK_LABEL[task]} & {method} & " + " & ".join(
                f"{lib.ms(row[n]['mean'], row[n]['sd'], task)} ({100 * row[n]['retention']:.1f}) "
                f"[{100 * row[n]['lost_fraction']:.0f}\\%]" for n, _ in pats) + " \\\\")
    lib.write_outputs("E1.3_erasure_pattern", {"experiment": "E1.3", "snr_db": 6.0, "patterns": [p for p, _ in pats],
                      "draws": lib.DRAWS, "sources": raw_sources([(m, t) for m in METHODS for t in lib.TASKS])},
                      met, "\n".join(tex) + "\n")
    write_runlog(d, ["E1.3 built by build.py from results/robustness/raw/*/metrics.json"])
    return met


def e14():
    d = new_dir("E1.4_channel_uses")
    met = {"channel_uses": {}, "matched": {}, "paper_claims": {}}
    for method in METHODS:
        met["channel_uses"][method] = {}
        for task in lib.TASKS:
            r = raw(method, task) if task in SCOPE[method] else None
            if r:
                met["channel_uses"][method][task] = r["channel_uses"]
    met["channel_uses"]["DeepSC"]["textr"] = {"1": 256, "source": "DeepSC/deepsc_text.py: max_len 32 x symbol_dim 16 / 2"}
    met["channel_uses"]["U-DeepSC"].setdefault("textr", {"1": 256, "source": "UDeepSC/udeepsc_tasks.py: 32 tokens x 16 / 2"})
    cls = ("textc", "msa", "imgc", "vqa")
    mf = {t: met["channel_uses"]["MSL"][t]["7"] for t in cls if t in met["channel_uses"]["MSL"]}
    uf = {t: met["channel_uses"]["U-DeepSC"][t]["1"] for t in cls if t in met["channel_uses"]["U-DeepSC"]}
    met["paper_claims"] = {"msl_full_span_on_cls_vqa": [min(mf.values()), max(mf.values())] if mf else None,
                           "paper_says_msl": [768, 2048], "udeepsc_span_on_cls_vqa":
                           [min(uf.values()), max(uf.values())] if uf else None, "paper_says_udeepsc": [8, 24]}
    tex = ["% E1.4: MSL at the smallest prefix m* whose channel uses >= U-DeepSC's message; AWGN, 10 draws",
           "% task & U-DeepSC cu & m* & MSL cu(m*) & MSL(m*) -4 dB & MSL(m*) 12 dB & U-DeepSC -4 & U-DeepSC 12 & "
           "MSL full -4 & MSL full 12 \\\\"]
    for task in lib.TASKS:
        rm, ru = raw("MSL", task), raw("U-DeepSC", task)
        if not rm:
            continue
        ucu = met["channel_uses"]["U-DeepSC"].get(task, {}).get("1")
        if ucu is None:
            continue
        cu = {int(m): v for m, v in rm["channel_uses"].items()}
        ms_ = [m for m in sorted(cu) if cu[m] >= ucu]
        if not ms_:
            continue
        m = ms_[0]
        g = lambda r, s, lv=None: cond(r, f"awgn|{s:g}", lv)
        row = {"udeepsc_cu": ucu, "m_star": m, "msl_cu": cu[m],
               "msl_m_star": {f"{s:g}": g(rm, s, str(m)) for s in lib.SNRS},
               "msl_full": {f"{s:g}": g(rm, s) for s in lib.SNRS},
               "udeepsc": {f"{s:g}": g(ru, s) for s in lib.SNRS} if ru else {"missing": missing_reason("U-DeepSC", task)}}
        met["matched"][task] = row
        u = (lambda s: lib.ms(row["udeepsc"][s]["mean"], row["udeepsc"][s]["sd"], task)) if ru else (lambda s: "--")
        tex.append(f"{lib.TASK_LABEL[task]} & {ucu} & {m} & {cu[m]} & "
                   f"{lib.ms(row['msl_m_star']['-4']['mean'], row['msl_m_star']['-4']['sd'], task)} & "
                   f"{lib.ms(row['msl_m_star']['12']['mean'], row['msl_m_star']['12']['sd'], task)} & "
                   f"{u('-4')} & {u('12')} & "
                   f"{lib.ms(row['msl_full']['-4']['mean'], row['msl_full']['-4']['sd'], task)} & "
                   f"{lib.ms(row['msl_full']['12']['mean'], row['msl_full']['12']['sd'], task)} \\\\")
    tex.append("% channel uses per method (MSL: m = 1..7)")
    for method, tasks in met["channel_uses"].items():
        for task, cu in tasks.items():
            tex.append(f"% {method} {task}: " + ", ".join(f"{k}:{v}" for k, v in cu.items()))
    lib.write_outputs("E1.4_channel_uses", {"experiment": "E1.4", "rule": "smallest m with cu(m) >= U-DeepSC cu",
                      "channel": "AWGN", "snrs": lib.SNRS, "draws": lib.DRAWS,
                      "sources": raw_sources([(m, t) for m in ("MSL", "U-DeepSC") for t in lib.TASKS])},
                      met, "\n".join(tex) + "\n")
    write_runlog(d, ["E1.4 built by build.py from results/robustness/raw/*/metrics.json"])
    return met


def e15():
    d = new_dir("E1.5_rayleigh")
    met = {}
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6))
    handles = {}
    for ax, task in zip(axes.flat, lib.TASKS):
        met[task] = {}
        unit = 1 if task in ("imgr", "textr") else 100
        for method in METHODS:
            r = raw(method, task) if task in SCOPE[method] else None
            if r is None:
                if task in SCOPE[method]:
                    met[task][method] = {"missing": missing_reason(method, task)}
                continue
            ray = [cond(r, f"rayleigh|{s:g}") for s in lib.SNRS]
            awg = [cond(r, f"awgn|{s:g}") for s in lib.SNRS]
            met[task][method] = {"snr": lib.SNRS, "rayleigh": ray, "awgn": awg}
            col, mk, ls = STYLE[method]
            h, = ax.plot(lib.SNRS, [unit * v["mean"] for v in ray], color=col, marker=mk, ls=ls, lw=1.2, ms=2.8)
            handles[method] = h
        ax.set_title(lib.TASK_LABEL[task], fontsize=7, pad=2)
        ax.set_xlabel("Average SNR (dB)")
        ax.set_ylabel({"textr": "BLEU", "imgr": "PSNR (dB)"}.get(task, "Accuracy (%)"))
        ax.grid(alpha=0.3, lw=0.4)
    ms_ = [m for m in METHODS if m in handles]
    fig.legend([handles[m] for m in ms_], [LABEL[m] for m in ms_], loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(ms_), frameon=False, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
    save_fig(fig, d, "fig_rayleigh",
             "Task quality (accuracy, BLEU or PSNR) versus average SNR under Rayleigh block fading with one fade "
             "per message, coherent detection and no channel knowledge at the transmitter, full message.")
    tex = ["% E1.5: Rayleigh block fading (one h ~ CN(0,1) per message), full message, low = -4 dB, high = 12 dB"]
    for method in METHODS:
        cells = []
        for task in lib.TASKS:
            v = met[task].get(method)
            if v is None:
                cells += ["{\\ding{55}}"] * 2
            elif "missing" in v:
                cells += ["--"] * 2
            else:
                lo, hi = v["rayleigh"][0], v["rayleigh"][-1]
                cells += [lib.ms(lo["mean"], lo["sd"], task), lib.ms(hi["mean"], hi["sd"], task)]
        tex.append(f"{LABEL[method]}\n& " + " & ".join(cells) + " \\\\")
    lib.write_outputs("E1.5_rayleigh", {"experiment": "E1.5", "channel": "Rayleigh block fading, one draw per "
                      "message, |h| equalised at the receiver, no CSIT; MU-SC: independent fades for its two users; "
                      "VQ-VAE-SC and SSCC: coded link decodes iff SNR |h|^2 >= +1.20 dB", "snrs": lib.SNRS,
                      "draws": lib.DRAWS, "sources": raw_sources([(m, t) for m in METHODS for t in lib.TASKS])},
                      met, "\n".join(tex) + "\n")
    write_runlog(d, ["E1.5 built by build.py from results/robustness/raw/*/metrics.json"])
    return met


def e16():
    d = new_dir("E1.6_quality_vs_prefix")
    met, tex, neg = {}, ["% E1.6: MSL quality at m = 0..7 (AWGN), and Delta_m = Q(m) - Q(m-1)"], []
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6))
    hs = {}
    for ax, task in zip(axes.flat, lib.TASKS):
        r = raw("MSL", task)
        if not r:
            continue
        G = r["G"]
        unit = 1 if task in ("imgr", "textr") else 100
        met[task] = {}
        for s, ls in ((6.0, "--"), (12.0, "-")):
            q = [cond(r, f"awgn|{s:g}", str(m)) for m in range(G + 1)]
            delta = [None] + [q[m]["mean"] - q[m - 1]["mean"] for m in range(1, G + 1)]
            met[task][f"{s:g}"] = {"m": list(range(G + 1)), "channel_uses": [0] + [r["channel_uses"][str(m)]
                                   for m in range(1, G + 1)], "quality": q, "delta": delta,
                                   "negative_delta_levels": [m for m in range(1, G + 1) if delta[m] < 0]}
            for m in range(1, G + 1):
                if delta[m] < 0:
                    neg.append(f"{task} {s:g} dB m={m}: {unit * delta[m]:+.3g}")
            tex.append(f"{lib.TASK_LABEL[task]} {s:g} dB Q & " + " & ".join(lib.fmt(v["mean"], task) for v in q) + " \\\\")
            tex.append(f"{lib.TASK_LABEL[task]} {s:g} dB $\\Delta$ & -- & " + " & ".join(
                ("\\textbf{" if dv < 0 else "") + f"{unit * dv:+.2f}" + ("}" if dv < 0 else "") for dv in delta[1:]) + " \\\\")
            h, = ax.plot(range(1, G + 1), [unit * v["mean"] for v in q[1:]], color=STYLE["MSL"][0], marker="o",
                         ls=ls, lw=1.2, ms=2.8)
            hs[f"{s:g} dB"] = h
        ax.set_title(lib.TASK_LABEL[task], fontsize=7, pad=2)
        ax.set_xlabel("Prefix length $m$ (segments)")
        ax.set_ylabel({"textr": "BLEU", "imgr": "PSNR (dB)"}.get(task, "Accuracy (%)"))
        ax.grid(alpha=0.3, lw=0.4)
    fig.legend(list(hs.values()), [f"MSL, AWGN {k}" for k in hs], loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=2, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
    save_fig(fig, d, "fig_quality_vs_prefix",
             "MSL task quality (accuracy, BLEU or PSNR) versus the number of received segments m at 6 dB and "
             "12 dB AWGN, mean of ten noise draws.")
    tex.append("% negative Delta: " + ("; ".join(neg) if neg else "none"))
    lib.write_outputs("E1.6_quality_vs_prefix", {"experiment": "E1.6", "snrs": [6.0, 12.0], "levels": "0..7",
                      "draws": lib.DRAWS, "sources": raw_sources([("MSL", t) for t in lib.TASKS])},
                      {"per_task": met, "negative_delta": neg}, "\n".join(tex) + "\n")
    write_runlog(d, ["E1.6 built by build.py from results/robustness/raw/MSL_*/metrics.json"])
    return met, neg


def e17():
    d = os.path.join(lib.RES, "E1.7_compute")
    p = os.path.join(d, "raw_costs.json")
    if not os.path.exists(p):
        return None
    R = json.load(open(p))
    tex = ["% E1.7: MSL cost at batch size 1 per prefix level: GFLOPs enc / dec / head; latency (ms) GPU and CPU (4 threads)"]
    summ = {}
    for task, rows in R["msl"].items():
        for r in rows:
            g = r["gflops"]
            tex.append(f"{lib.TASK_LABEL[task]} & {r['m']} & {r['channel_uses']} & {g['encoder']:.4f} & "
                       f"{g['decoder']:.4f} & {g['head']:.4f} & "
                       + " & ".join(f"{r[f'ms_{dv}'][part]:.2f}" for dv in ("cuda", "cpu")
                                    for part in ("encoder", "decoder", "head")) + " \\\\")
        f1, f7 = rows[0]["gflops"], rows[-1]["gflops"]
        tot = lambda g: g["encoder"] + g["decoder"] + g["head"]
        summ[task] = {"encoder_ratio_m7_over_m1": f7["encoder"] / max(f1["encoder"], 1e-12),
                      "total_ratio_m7_over_m1": tot(f7) / max(tot(f1), 1e-12),
                      "head_share_at_m7": f7["head"] / max(tot(f7), 1e-12),
                      "total_gflops_m1": tot(f1), "total_gflops_m7": tot(f7),
                      "cpu_ms_total_m1": sum(rows[0]["ms_cpu"].values()), "cpu_ms_total_m7": sum(rows[-1]["ms_cpu"].values())}
    for task, u in R.get("udeepsc", {}).items():
        tex.append(f"% U-DeepSC {task}: GFLOPs {u['gflops']}, cu {u['channel_uses']}, ms GPU {u['ms_cuda']}, CPU {u['ms_cpu']}")
    if os.path.exists(os.path.join(d, "caption.txt")):
        os.remove(os.path.join(d, "caption.txt"))
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6))
    for ax, task in zip(axes.flat, lib.TASKS):
        rows = R["msl"].get(task)
        if not rows:
            continue
        ms_ = [r["m"] for r in rows]
        for part, col, mk in (("encoder", "#C0392B", "o"), ("decoder", "#2E86C1", "s"), ("head", "#27AE60", "^")):
            ax.plot(ms_, [1e3 * r["gflops"][part] for r in rows], color=col, marker=mk, lw=1.2, ms=2.8, label=part)
        ax.set_yscale("log")
        ax.set_title(lib.TASK_LABEL[task], fontsize=7, pad=2)
        ax.set_xlabel("Prefix length $m$ (segments)")
        ax.set_ylabel("MFLOPs per item")
        ax.grid(alpha=0.3, lw=0.4)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, ["Encoder (early exit)", "Receiver restorer", "Task head"], loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
    save_fig(fig, d, "fig_flops_vs_prefix",
             "MSL floating-point operations per item (millions, log scale) of the encoder, the receiver's segment "
             "restorer and the task head versus the number of transmitted segments m, batch size one.")
    lib.write_outputs("E1.7_compute", {"experiment": "E1.7", "batch_size": 1, "flops": "torch.utils.flop_counter",
                      "latency": "median of 50 runs after 10 warm-up; GPU shared with other jobs; CPU 4 threads",
                      "gpu": R.get("device_gpu")}, {"raw": R, "summary": summ}, "\n".join(tex) + "\n")
    return summ


def e18():
    d = new_dir("E1.8_semantic_metrics")
    keys = (("awgn|-4", "-4 dB"), ("awgn|6", "6 dB"), ("awgn|12", "12 dB"), ("erase|0.5", "6 dB, 50% erasure"))
    met = {"imgr": {}, "textr": {}}
    tex = ["% E1.8 image reconstruction: PSNR (dB) / SSIM / MS-SSIM / accuracy (%) of one fixed CIFAR-10 classifier "
           "on the reconstructions"]
    for method in ("SSCC", "VQ-VAE-SC", "U-DeepSC", "MSL"):
        r = raw(method, "imgr")
        if not r:
            met["imgr"][method] = {"missing": missing_reason(method, "imgr")}
            continue
        met["imgr"][method] = {k: r["conditions"][k].get("extra") for k, _ in keys}
        if method != "SSCC":
            met["imgr"][method]["classifier_clean_accuracy"] = r.get("classifier_clean_accuracy")
        cells = []
        for k, _ in keys:
            e = r["conditions"][k].get("extra") or {}
            cells.append(" / ".join(["--" if mn not in e else (f"{e[mn]['mean']:.2f}" if mn == "psnr" else
                                     f"{100 * e[mn]['mean']:.1f}" if mn == "cls_acc" else f"{e[mn]['mean']:.3f}")
                                     for mn in ("psnr", "ssim", "ms_ssim", "cls_acc")]))
        tex.append(f"{method} & " + " & ".join(cells) + " \\\\")
    tex.append("% E1.8 text reconstruction (Europarl): BLEU / BERT sentence similarity / exact match (%)")
    r = raw("MSL", "textr")
    if r:
        cells = []
        for k, _ in keys:
            c = r["conditions"][k]
            e = c.get("extra", {})
            b = c["levels"][full(r)]
            met["textr"].setdefault("MSL", {})[k] = {"bleu": b, **e}
            cells.append(f"{b['mean']:.3f} / " + (f"{e['bert_similarity']['mean']:.3f}" if "bert_similarity" in e
                                                   else "--") + " / " +
                         (f"{100 * e['exact_match']['mean']:.1f}" if "exact_match" in e else "--"))
        tex.append("MSL & " + " & ".join(cells) + " \\\\")
        met["textr"]["bert_reference"] = r.get("bert_similarity_reference")
    for m in ("U-DeepSC", "DeepSC"):
        met["textr"][m] = {"missing": missing_reason(m, "textr")}
        tex.append(f"% {m}: {missing_reason(m, 'textr')}")
    lib.write_outputs("E1.8_semantic_metrics", {"experiment": "E1.8", "conditions": [k for k, _ in keys],
                      "ssim": "11x11 Gaussian, sigma 1.5", "ms_ssim": "3 scales, 7x7 Gaussian sigma 1.5, weights "
                      "(0.0448, 0.2856, 0.3001) renormalised (5-scale MS-SSIM is undefined on 32x32 images)",
                      "classifier": lib.CLASSIFIER, "bert": "bert-base-uncased, mean of second-to-last layer, cosine",
                      "draws": lib.DRAWS, "sources": raw_sources([(m, t) for m in METHODS for t in ("imgr", "textr")])},
                      met, "\n".join(tex) + "\n")
    write_runlog(d, ["E1.8 built by build.py from results/robustness/raw/*_{imgr,textr}/metrics.json "
                     "(+ results/robustness/raw/MSL_textr/textsim.log for the BERT similarity)"])
    return met


def main():
    out = {}
    out["E1.1"] = e11()
    out["E1.2"] = e12()
    out["E1.3"] = e13()
    out["E1.4"] = e14()
    out["E1.5"] = e15()
    out["E1.6"] = e16()
    out["E1.7"] = e17()
    out["E1.8"] = e18()
    sanity()
    out["flags"] = FLAGS
    gh = {}
    for p in sorted(os.listdir(RAW)):
        f = os.path.join(RAW, p, "metrics.json")
        if os.path.exists(f):
            gh[p] = json.load(open(f)).get("gpu_hours")
    out["gpu_hours_raw"] = gh
    lib.dump_json(out, os.path.join(lib.RES, "summary.json"))
    print(f"{len(FLAGS)} sanity flags; summary in results/robustness/summary.json")


if __name__ == "__main__":
    main()
