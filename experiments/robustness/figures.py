"""Figures F2 to F6.

    python -m experiments.robustness.figures [F2 F3 ...]
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments.robustness import lib

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})
R = lib.RES
W = 7.16
STYLE = {"MSL": ("#C0392B", "o", "-"), "U-DeepSC": ("#8E44AD", "s", "-"), "MU-SC": ("#2E86C1", "^", "-"),
         "VQ-VAE-SC": ("#27AE60", "D", "-"), "DeepSC": ("#D68910", "v", "-"), "SSCC": ("#7F8C8D", "x", "--")}
LABEL = {"MSL": "MSL (ours)", "U-DeepSC": "U-DeepSC", "MU-SC": "MU-SC", "VQ-VAE-SC": "VQ-VAE-SC",
         "DeepSC": "DeepSC", "SSCC": "SSCC (threshold model)"}
TT = {"textc": "Text Cls.", "msa": "Video Sent.", "imgc": "Image Cls.", "textr": "Text Rec.", "imgr": "Image Rec.",
      "vqa": "VQA"}
YL = {"textc": "Accuracy (%)", "msa": "Accuracy (%)", "imgc": "Accuracy (%)", "textr": "BLEU", "imgr": "PSNR (dB)",
      "vqa": "Accuracy (%)"}
ORDER = ("SSCC", "DeepSC", "MU-SC", "VQ-VAE-SC", "U-DeepSC", "MSL")


def J(*p):
    p = os.path.join(R, *p)
    return json.load(open(p)) if os.path.exists(p) else None


def scale(task, v):
    return v if task in ("textr", "imgr") else 100 * v


def out_dir(fid):
    d = os.path.join(R, fid)
    os.makedirs(d, exist_ok=True)
    return d


def finish(fig, fid, name, caption, cfg, data, log):
    d = out_dir(fid)
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(d, name + ".png"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    open(os.path.join(d, "caption.txt"), "w").write(caption.strip() + "\n")
    lib.dump_yaml(cfg, os.path.join(d, "config.yaml"))
    lib.dump_json(data, os.path.join(d, "metrics.json"))
    log(f"{fid}: wrote {name}.pdf/.png, caption, config, metrics")


def lvl(r, k, m):
    c = r["conditions"].get(k)
    return None if c is None else c["levels"].get(str(m))


def f2(log):
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.7))
    data, missing, used = {}, [], set()
    for ax, task in zip(axs.flat, lib.TASKS):
        data[task] = {}
        for meth in ORDER:
            r = J("raw", f"{meth}_{task}", "metrics.json")
            if r is None:
                if (meth, task) in lib.MISSING_CKPT:
                    missing.append(f"{meth} {TT[task].lower()}")
                continue
            used.add(meth)
            col, mk, _ = STYLE[meth]
            cu = {int(m): c for m, c in r["channel_uses"].items()}
            levels = sorted(cu) if meth == "MSL" else [r["full_level"]]
            for snr, filled, ls in ((12, True, "-"), (-4, False, "--")):
                xs, ys, sds = [], [], []
                for m in levels:
                    e = lvl(r, f"awgn|{snr}", m)
                    if e is None:
                        continue
                    xs.append(cu[m])
                    ys.append(scale(task, e["mean"]))
                    sds.append(scale(task, e["sd"]) if e["sd"] is not None else None)
                data[task].setdefault(meth, {})[f"awgn|{snr}"] = {"channel_uses": xs, "mean": ys, "sd": sds}
                kw = dict(color=col, marker=mk, ms=3.2 if mk != "x" else 4, mew=0.9,
                          mfc=col if filled else "white", zorder=3 if meth == "MSL" else 2)
                if meth == "MSL":
                    ax.plot(xs, ys, ls=ls, lw=1.1, **kw)
                else:
                    ax.plot(xs, ys, ls="none", **kw)
        ax.set_xscale("log", base=2)
        ax.set_title(TT[task], fontsize=7, pad=2)
        ax.set_xlabel("Channel uses", labelpad=1)
        ax.set_ylabel(YL[task], labelpad=1)
        ax.grid(alpha=0.3, lw=0.4)
        ax.tick_params(length=2, pad=1)
    ms_ = [m for m in ORDER if m in used]
    hs = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], ls=STYLE[m][2] if m == "MSL" else "none", ms=3.5)
          for m in ms_]
    hs += [Line2D([], [], color="k", marker="o", ls="-", ms=3.5, lw=1),
           Line2D([], [], color="k", marker="o", mfc="white", ls="--", ms=3.5, lw=1)]
    fig.legend(hs, [LABEL[m] for m in ms_] + ["12 dB", "−4 dB"], loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(hs), frameon=False, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
    cap = ("Task quality against message length in channel uses (log scale) under AWGN at 12 dB (filled markers) and "
           "-4 dB (open markers): MSL is one line through its seven prefixes, each baseline one point at its fixed "
           "message size (SSCC at its source-coding budget)" +
           (f"; no checkpoint for {', '.join(missing).rstrip('.')}." if missing else "."))
    finish(fig, "F2_quality_vs_channel_uses", "fig_quality_vs_channel_uses", cap,
           {"figure": "F2", "source": "results/robustness/raw/<method>_<task>/metrics.json", "snrs_db": [12, -4],
            "draws": lib.DRAWS, "missing": missing}, data, log)


PATS = (("iid", "Random\nhalf"), ("burst", "Burst"), ("tail", "Tail\nhalf"), ("first", "First\nblock"))


def f3(log):
    E = J("E1.3_erasure_pattern", "metrics.json")
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.6))
    data, used = {}, set()
    for ax, task in zip(axs.flat, lib.TASKS):
        meths = [m for m in ORDER if m in E.get(task, {}) and "missing" not in E[task][m]]
        n = len(meths)
        w = 0.8 / max(n, 1)
        data[task] = {}
        for j, m in enumerate(meths):
            used.add(m)
            col = STYLE[m][0]
            vals = [100 * E[task][m][p]["retention"] for p, _ in PATS]
            lost = [E[task][m][p]["lost_fraction"] for p, _ in PATS]
            data[task][m] = {p: {"retention_pct": v, "lost_fraction": lf} for (p, _), v, lf in zip(PATS, vals, lost)}
            xs = np.arange(len(PATS)) - 0.4 + w * (j + 0.5)
            ax.bar(xs, vals, w * 0.92, color=col, edgecolor="none", hatch="////" if m == "SSCC" else None,
                   alpha=0.55 if m == "SSCC" else 1.0)
            for x_, v in zip(xs, vals):
                if v < 0.5:
                    ax.text(x_, 1.5, "0", ha="center", va="bottom", fontsize=5.5, color=col)
        ax.set_xticks(range(len(PATS)))
        ax.set_xticklabels([lab for _, lab in PATS])
        ax.set_ylim(0, 108)
        ax.axhline(100, color="k", lw=0.5, ls=":")
        ax.set_title(TT[task], fontsize=7, pad=2)
        ax.set_ylabel("Quality kept (%)", labelpad=1)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
        ax.tick_params(length=2, pad=1)
    ms_ = [m for m in ORDER if m in used]
    hs = [plt.Rectangle((0, 0), 1, 1, color=STYLE[m][0], alpha=0.55 if m == "SSCC" else 1) for m in ms_]
    fig.legend(hs, [LABEL[m] for m in ms_], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(ms_),
               frameon=False)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
    cap = ("Share of the full-message quality kept at 6 dB when part of the message is lost: a random half (each of "
           "MSL's 7 segments or each of a baseline's 8 equal blocks lost with probability 0.5), a burst over half of "
           "the channel uses (MSL discards every segment it touches, about 83% of its channel uses), the last half "
           "(MSL's last segment), or the first block (MSL's first segment, 1.6% of its channel uses; 12.5% for the "
           "baselines); 10 draws, SSCC from its threshold model; no U-DeepSC or DeepSC text-reconstruction checkpoint "
           "on Europarl.")
    finish(fig, "F3_erasure_patterns", "fig_erasure_patterns", cap,
           {"figure": "F3", "source": "results/robustness/E1.3_erasure_pattern/metrics.json", "snr_db": 6.0,
            "draws": lib.DRAWS}, data, log)


def f4(log):
    import torch
    from experiments.robustness import evaluate as ev
    seed, classes = 2026, (0, 1, 2, 3)
    torch.manual_seed(seed)
    dev = "cpu"
    meths = [("MSL", ev.MSLAdapter("imgr", dev))] + \
            [(m, ev.BaselineAdapter(m, "imgr", dev)) for m in ("U-DeepSC", "VQ-VAE-SC")]
    test = meths[0][1].test.dataset
    idx = [next(i for i in range(len(test)) if test[i][1] == c) for c in classes]
    x = torch.stack([test[i][0] for i in idx])
    y = torch.tensor([test[i][1] for i in idx])
    conds = [("12 dB", {"kind": "awgn", "snr": 12.0, "channel": "awgn", "pattern": None, "p": 0.0}),
             ("6 dB, half lost", {"kind": "erase", "snr": 6.0, "channel": "awgn", "pattern": "iid", "p": 0.5})]
    cols, data = [("Original", x)], {"test_indices": idx, "seed": seed, "psnr_db": {}}
    with torch.no_grad():
        for cname, c in conds:
            for m, A in meths:
                A.model.eval()
                torch.manual_seed(seed)
                A.begin((x, y))
                o, _ = A.run(c, A.full, torch.Generator().manual_seed(seed))
                o = o.clamp(0, 1)
                cols.append((f"{m}\n{cname}", o))
                data["psnr_db"][f"{m}|{cname}"] = lib.psnr_per_image(o, x).tolist()
    nr, nc = len(idx), len(cols)
    fig, axs = plt.subplots(nr, nc, figsize=(W, W * nr / nc * 1.13))
    for j, (name, imgs) in enumerate(cols):
        for i in range(nr):
            ax = axs[i, j]
            ax.imshow(imgs[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.3)
            if j > 0:
                key = name.replace("\n", "|")
                ax.set_xlabel(f"{data['psnr_db'][key][i]:.1f} dB", fontsize=6, labelpad=1)
            if i == 0:
                ax.set_title(name, fontsize=6.5, pad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.03, wspace=0.05, hspace=0.25)
    cap = ("Reconstructions of four CIFAR-10 test images (the first airplane, automobile, bird and cat) by MSL (full "
           "message, 1,024 channel uses), U-DeepSC (512) and VQ-VAE-SC (512, coded) under AWGN at 12 dB and at 6 dB "
           "with half of the message erased (one draw, seed 2026), with each image's PSNR underneath.")
    finish(fig, "F4_image_examples", "fig_image_examples", cap,
           {"figure": "F4", "checkpoints": {m: A.ckpt for m, A in meths}, "device": "cpu", "seed": seed,
            "test_indices": idx, "conditions": {k: v for k, v in conds}, "draws": 1,
            "note": "one illustrative draw; the averaged numbers are in E1.8 / F5"}, data, log)


def f5(log):
    E = J("E1.8_semantic_metrics", "metrics.json")["imgr"]
    conds = (("awgn|12", "12 dB"), ("awgn|-4", "−4 dB"), ("erase|0.5", "6 dB,\nhalf lost"))
    mets = (("psnr", "PSNR (dB)", 1), ("ssim", "SSIM", 1), ("ms_ssim", "MS-SSIM", 1),
            ("cls_acc", "Classifier accuracy (%)", 100))
    meths = [m for m in ("SSCC", "VQ-VAE-SC", "U-DeepSC", "MSL") if m in E and "missing" not in E[m]]
    clean = next((E[m].get("classifier_clean_accuracy") for m in meths if E[m].get("classifier_clean_accuracy")),
                 None)
    if clean is None:
        r = J("raw", "MSL_imgr", "metrics.json")
        clean = r.get("classifier_clean_accuracy") if r else None
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75))
    data = {"clean_image_classifier_accuracy": clean, "values": {}}
    w = 0.8 / len(meths)
    for ax, (k, lab, sc) in zip(axs, mets):
        for j, m in enumerate(meths):
            vals = [sc * E[m][c][k]["mean"] for c, _ in conds]
            sds = [sc * (E[m][c][k]["sd"] or 0) for c, _ in conds]
            data["values"].setdefault(m, {})[k] = {c: {"mean": v, "sd": s} for (c, _), v, s in zip(conds, vals, sds)}
            xs = np.arange(len(conds)) - 0.4 + w * (j + 0.5)
            ax.bar(xs, vals, w * 0.92, yerr=sds, color=STYLE[m][0], edgecolor="none", ecolor="k",
                   error_kw={"lw": 0.5, "capsize": 1}, hatch="////" if m == "SSCC" else None,
                   alpha=0.55 if m == "SSCC" else 1.0)
        if k == "cls_acc" and clean:
            ax.axhline(100 * clean, color="k", lw=0.6, ls="--")
            ax.text(2.45, 100 * clean - 2, "original\nimages", fontsize=5.5, ha="right", va="top")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([c for _, c in conds], fontsize=6)
        ax.set_ylabel(lab, labelpad=1)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
        ax.tick_params(length=2, pad=1)
    hs = [plt.Rectangle((0, 0), 1, 1, color=STYLE[m][0], alpha=0.55 if m == "SSCC" else 1) for m in meths]
    fig.legend(hs, [LABEL[m] for m in meths], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(meths),
               frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    cap = ("Image-reconstruction quality beyond PSNR on CIFAR-10 at 12 dB, -4 dB and 6 dB with half the message "
           "erased: PSNR, SSIM, MS-SSIM (3 scales) and the accuracy of a fixed CIFAR-10 classifier on the "
           "reconstructions (dashed: " + (f"{100 * clean:.1f}% on the original images" if clean else "original images")
           + "), mean and standard deviation over 10 draws (SSCC: threshold-model expectation over its seeds).")
    finish(fig, "F5_image_quality", "fig_image_quality", cap,
           {"figure": "F5", "source": "results/robustness/E1.8_semantic_metrics/metrics.json", "draws": lib.DRAWS}, data, log)


def f6(log):
    T5 = J("T5.0_noiseless", "metrics.json")["results"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.0))
    data = {}
    conds = (("noiseless", "No noise", "-", "full"), ("12", "12 dB", "--", "left"), ("-4", "−4 dB", ":", "none"))
    for ax, task in zip(axs, ("imgr", "textr")):
        data[task] = {}
        per = 3072 if task == "imgr" else 1
        for meth in ("MSL", "U-DeepSC", "VQ-VAE-SC"):
            key = f"{meth}_{task}"
            if key not in T5:
                continue
            raw = J("raw", key, "metrics.json")
            col, mk, _ = STYLE[meth]
            for cname, lab, ls, fill in conds:
                xs, ys = [], []
                for m, e in sorted(T5[key]["levels"].items(), key=lambda kv: int(kv[0])):
                    if cname == "noiseless":
                        v = e["mean"]
                    else:
                        le = lvl(raw, f"awgn|{cname}", m)
                        v = None if le is None else le["mean"]
                    if v is None:
                        continue
                    xs.append(e["channel_uses"] / per)
                    ys.append(v)
                data[task].setdefault(meth, {})[cname] = {"x": xs, "y": ys}
                ax.plot(xs, ys, color=col, marker=mk, ms=3.4, mew=0.8, fillstyle=fill, mfc=col if fill == "full"
                        else ("white" if fill == "none" else col), mfcalt="white",
                        ls=ls if meth == "MSL" else "none", lw=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Bandwidth ratio k/n" if task == "imgr" else "Channel uses", labelpad=1)
        ax.set_ylabel(YL[task], labelpad=1)
        ax.set_title(TT[task], fontsize=7, pad=2)
        ax.grid(alpha=0.3, lw=0.4)
        ax.tick_params(length=2, pad=1)
    hs = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], ls="-" if m == "MSL" else "none", ms=3.5)
          for m in ("MSL", "U-DeepSC", "VQ-VAE-SC")]
    hs += [Line2D([], [], color="k", marker="o", ms=3.5, ls=ls, lw=1, fillstyle=fill, mfcalt="white",
                  mfc="k" if fill != "none" else "white") for _, _, ls, fill in conds]
    fig.legend(hs, [LABEL[m] for m in ("MSL", "U-DeepSC", "VQ-VAE-SC")] + [lab for _, lab, _, _ in conds],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False, handlelength=2.2)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    cap = ("Reconstruction quality against message length with no channel noise (filled markers, solid line), at "
           "12 dB (half-filled, dashed) and at -4 dB (open, dotted): MSL's curves almost coincide from 12 dB upwards, "
           "so its image-reconstruction ceiling of about 20 dB is set by the model, not by the channel (k/n: channel "
           "uses per image value, n = 32 x 32 x 3 = 3,072; the benchmark checkpoints, 10 draws; text BLEU on 896 "
           "sentences).")
    finish(fig, "F6_model_limit", "fig_model_limit", cap,
           {"figure": "F6", "source": ["results/robustness/T5.0_noiseless/metrics.json", "results/robustness/raw"],
            "noiseless_snr_db": 200, "draws": lib.DRAWS}, data, log)


FIGS = {"F2": f2, "F3": f3, "F4": f4, "F5": f5, "F6": f6}


def main():
    log = lib.Log(os.path.join(out_dir("figures_log"), "run.log"))
    for k in (sys.argv[1:] or FIGS):
        FIGS[k](log)
    log(f"done, {log.hours():.4f} h")


if __name__ == "__main__":
    main()
