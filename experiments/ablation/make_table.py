"""Ablation table. A: no light encoder, no masked reconstruction. B: light. C: masked. D: both.

    python -m experiments.ablation.make_table
"""

import json
import os
import statistics as st

AB = "results/ablation"
TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")
CLS = ("textc", "msa", "imgc", "vqa")
ROWS = [  # (light, rec, aoii, config)
    (0, 0, 0, "A"), (1, 0, 0, "B"), (0, 1, 0, "C"), (0, 0, 1, "A"),
    (1, 1, 0, "D"), (1, 0, 1, "B"), (0, 1, 1, "C"), (1, 1, 1, "D")]
E = {c: {t: json.load(open(f"{AB}/eval/{c}_{t}.json")) for t in TASKS if os.path.exists(f"{AB}/eval/{c}_{t}.json")}
     for c in "ABCD"}


def fmt(v, t):
    return f"{v:.3f}" if t == "textr" else (f"{v:.2f}" if t == "imgr" else f"{100 * v:.1f}")


def aoii_value(r, use):
    rows = {x["policy"]: x for x in r["aoii"]["rows"]}
    base = rows["static:0.01"]
    if not use:
        return base["mean_aoii"]
    ok = [x["mean_aoii"] for p, x in rows.items()
          if p.startswith("aoii:") and x["channel_uses_per_slot"] <= base["channel_uses_per_slot"] + 1e-9]
    return min(ok) if ok else None


def row(light, rec, use_aoii, cfg):
    e = E[cfg]
    if len(e) < len(TASKS):
        return None
    q = []
    for t in TASKS:
        q += [(e[t]["all"]["mean"], fmt(e[t]["all"]["mean"], t)), (e[t]["erased"]["mean"], fmt(e[t]["erased"]["mean"], t))]
    params = sum(e[t]["params_deployed_m"] for t in TASKS)
    gfl = st.mean(e[t]["gflops"] for t in TASKS)
    ret = 100 * st.mean(e[t]["erased"]["mean"] / e[t]["all"]["mean"] for t in TASKS)
    msk = 100 * st.mean(e[t]["masked"]["mean"] / e[t]["all"]["mean"] for t in TASKS)
    ao = st.mean(aoii_value(e[t], use_aoii) for t in CLS)
    return q + [(-params, f"{params:.1f}"), (-gfl, f"{gfl:.2f}"), (ret, f"{ret:.1f}"), (msk, f"{msk:.1f}"),
                (-ao, f"{ao:.2f}")]


cells = [row(*r) for r in ROWS]
ok = [c for c in cells if c]
ncol = len(ok[0]) if ok else 0
for j in range(ncol):
    top = max(c[j][0] for c in ok)
    for c in ok:
        if abs(c[j][0] - top) < 1e-12:
            c[j] = (c[j][0], f"\\textbf{{{c[j][1]}}}")

mark = lambda b: "\\ding{51}" if b else ""
lines = []
for i, ((light, rec, ao, cfg), c) in enumerate(zip(ROWS, cells), 1):
    if i in (2, 5, 8):
        lines.append("\\midrule")
    body = " & ".join(x[1] for x in c) if c else " & ".join(["--"] * 17)
    lines.append(f"{i} & {mark(light)} & {mark(rec)} & {mark(ao)} &\n {body} \\\\")

head = r"""\begin{table*}[t]
\centering
\caption{Ablation of the MSL framework. Row~1 is MSL without the three realization techniques of
Section~\ref{sec: System Realization and Adaptive Mechanisms} (standard convolutions in the image encoder, no masked
reconstruction, fixed sufficiency tolerance); rows~2--8 enable them alone and in combination. One per-task $G=7$
model per row and task, seed 0, the epoch with the best 12\,dB score. Quality at 6\,dB AWGN, full message: all
segments delivered, and each segment lost with probability 0.5 (mean of ten draws). Best value per column in bold.}
\label{tab:ablation}
\setlength{\tabcolsep}{1.3pt}
\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}c ccc cc cc cc cc cc cc cc ccc@{}}
\toprule
& & \multicolumn{3}{c}{\textbf{Technique enabled}}
& \multicolumn{12}{c}{\textbf{Task quality}}
& \multicolumn{2}{c}{\textbf{Efficiency}} & \multicolumn{2}{c}{\textbf{Robustness}} & \textbf{Timeliness} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-16}\cmidrule(lr){17-18}\cmidrule(lr){19-20}\cmidrule(lr){21-21}
& \shortstack{Light-\\weight\\encoder} & \shortstack{Masked\\semantic\\recon.} & \shortstack{AoII\\adaptive\\tolerance}
& \multicolumn{2}{c}{\shortstack{\textbf{Text}\\\textbf{Classification}\\{\footnotesize$\{\mathrm{t}\}$}}}
& \multicolumn{2}{c}{\shortstack{\textbf{Video}\\\textbf{Sentiment}\\{\footnotesize$\{\mathrm{t},\mathrm{a},\mathrm{v}\}$}}}
& \multicolumn{2}{c}{\shortstack{\textbf{Image}\\\textbf{Classification}\\{\footnotesize$\{\mathrm{v}\}$}}}
& \multicolumn{2}{c}{\shortstack{\textbf{Text}\\\textbf{Reconstruction}\\{\footnotesize$\{\mathrm{t}\}$}}}
& \multicolumn{2}{c}{\shortstack{\textbf{Image}\\\textbf{Reconstruction}\\{\footnotesize$\{\mathrm{v}\}$}}}
& \multicolumn{2}{c}{\shortstack{\textbf{Visual Question}\\\textbf{Answering}\\{\footnotesize$\{\mathrm{v},\mathrm{t}\}$}}}
& \shortstack{Params\\(M)\,$\downarrow$} & \shortstack{GFLOPs\\$\downarrow$}
& \shortstack{Erasure\\retention\\(\%)\,$\uparrow$} & \shortstack{Masked-\\input\\retention\\(\%)\,$\uparrow$} & \shortstack{AoII\\$\downarrow$} \\
\textbf{\#} & & & &
  \multicolumn{2}{c}{Acc.\ (\%)} & \multicolumn{2}{c}{Acc.\ (\%)}
& \multicolumn{2}{c}{Acc.\ (\%)} & \multicolumn{2}{c}{BLEU}
& \multicolumn{2}{c}{PSNR (dB)} & \multicolumn{2}{c}{Acc.\ (\%)} & & & & & \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}\cmidrule(lr){15-16}
& & & & all & 50\% eras. & all & 50\% eras. & all & 50\% eras. & all & 50\% eras. & all & 50\% eras. & all & 50\% eras. & & & & & \\
\midrule
"""
tail = r"""
\bottomrule
\end{tabular*}
\par\smallskip
\parbox{\textwidth}{\scriptsize
Params: deployed parameters of the six per-task models, summed; GFLOPs: one sample, full message, mean over the six
tasks. Erasure retention: 50\%-erasure score / all-segments score, mean over tasks; masked-input retention: the same
with half the input units (image patches, text tokens, MOSEI frames) hidden from the encoder. AoII: mean age of
incorrect information in slots, mean over the four classification tasks (source change rate 0.05, $-4$\,dB, segment
erasure 0.25), at the channel uses of the fixed tolerance $\eta=0.01$: rows without AoII use that fixed rule, rows
with AoII the best $\eta(a)=\eta_0e^{-\kappa a}$ within the same channel uses. Without masked reconstruction, text
reconstruction learns slowly and is still improving at the end of its 30-epoch budget (BLEU at 12\,dB 0.04 at
epoch 18, 0.14 at epoch 30, against 0.53 and 0.64 with it).}
\end{table*}
"""
open(f"{AB}/tab_ablation.tex", "w").write("% generated by experiments/ablation/make_table.py -- do not edit by hand\n"
                                          + head + "\n".join(lines) + tail)
print("wrote", f"{AB}/tab_ablation.tex")
for i, c in enumerate(cells, 1):
    print(i, "missing" if c is None else "  ".join(x[1] for x in c))


COL = {"LE": "lecol", "MR": "mrcol", "AO": "aocol"}


def main_row(light, rec, use_aoii, cfg):
    e = E[cfg]
    hl = lambda txt, c: f"\\cellcolor{{{COL[c]}}}\\textbf{{{txt}}}"
    q = []
    for t in TASKS:
        v = fmt(e[t]["all"]["mean"], t)
        q.append(v)
    par = sum(e[t]["params_deployed_m"] for t in TASKS)
    gfl = st.mean(e[t]["gflops"] for t in TASKS)
    ret = 100 * st.mean(e[t]["erased"]["mean"] / e[t]["all"]["mean"] for t in TASKS)
    msk = 100 * st.mean(e[t]["masked"]["mean"] / e[t]["all"]["mean"] for t in TASKS)
    ao = st.mean(aoii_value(e[t], use_aoii) for t in CLS)
    cells = [hl(f"{par:.1f}", "LE") if light else f"{par:.1f}",
                 hl(f"{gfl:.2f}", "LE") if light else f"{gfl:.2f}",
                 f"{ret:.1f}",
                 hl(f"{msk:.1f}", "MR") if rec else f"{msk:.1f}",
                 hl(f"{ao:.1f}", "AO") if use_aoii else f"{ao:.1f}"] + q
    ticks = [f"\\cellcolor{{{COL['LE']}}}\\ding{{51}}" if light else "",
             f"\\cellcolor{{{COL['MR']}}}\\ding{{51}}" if rec else "",
             f"\\cellcolor{{{COL['AO']}}}\\ding{{51}}" if use_aoii else ""]
    return ticks, cells


NAMES = ["\\textbf{MSL (core)}", "+ LE", "+ MR", "+ AoII", "+ LE + MR", "+ LE + AoII", "+ MR + AoII",
         "\\textbf{MSL + all three}"]
lines = []
for i, r in enumerate(ROWS, 1):
    if i in (2, 5, 8):
        lines.append("\\midrule")
    ticks, cells = main_row(*r)
    lines.append(f"{i} & {NAMES[i - 1]} & " + " & ".join(ticks) + " &\n " + " & ".join(cells) + " \\\\")


def summary(cfg, use_aoii):
    e = E[cfg]
    return {"par": sum(e[t]["params_deployed_m"] for t in TASKS), "gfl": st.mean(e[t]["gflops"] for t in TASKS),
            "ret": 100 * st.mean(e[t]["erased"]["mean"] / e[t]["all"]["mean"] for t in TASKS),
            "msk": 100 * st.mean(e[t]["masked"]["mean"] / e[t]["all"]["mean"] for t in TASKS),
            "ao": st.mean(aoii_value(e[t], use_aoii) for t in CLS)}


g1, g8 = summary("A", False), summary("D", True)
sgn = lambda v, f: ("$+$" if v >= 0 else "$-$") + f.format(abs(v))
gc = lambda txt, c: f"\\cellcolor{{{COL[c]}}}\\textbf{{{txt}}}"
qd = []
for t in TASKS:
    d = E["D"][t]["all"]["mean"] - E["A"][t]["all"]["mean"]
    f = "{:.3f}" if t == "textr" else ("{:.2f}" if t == "imgr" else "{:.1f}")
    qd.append(sgn(d if t in ("textr", "imgr") else 100 * d, f) + ("$^{\\dagger}$" if t == "textr" else ""))
gain = [gc(sgn(100 * (g8["par"] / g1["par"] - 1), "{:.0f}") + "\\,\\%", "LE"),
        gc(sgn(100 * (g8["gfl"] / g1["gfl"] - 1), "{:.0f}") + "\\,\\%", "LE"),
        sgn(g8["ret"] - g1["ret"], "{:.1f}"),
        gc(sgn(g8["msk"] - g1["msk"], "{:.1f}"), "MR"),
        gc(sgn(100 * (g8["ao"] / g1["ao"] - 1), "{:.0f}") + "\\,\\%", "AO")] + qd
lines.append("\\midrule")
lines.append("& \\textbf{Gain, 8 vs.\\ 1} & & & &\n " + " & ".join(gain) + " \\\\")

qa = {c: 100 * st.mean(E[c][t]["all"]["mean"] / E["A"][t]["all"]["mean"] for t in ("textc", "msa", "imgc", "imgr", "vqa"))
      for c in "ABCD"}
par = {c: sum(E[c][t]["params_deployed_m"] for t in TASKS) for c in "AD"}
gfl = {c: st.mean(E[c][t]["gflops"] for t in TASKS) for c in "AD"}
msk = {c: 100 * st.mean(E[c][t]["masked"]["mean"] / E[c][t]["all"]["mean"] for t in TASKS) for c in "AD"}
ao_off = st.mean(st.mean(aoii_value(E[c][t], False) for t in CLS) for c in "ABCD")
ao_on = st.mean(st.mean(aoii_value(E[c][t], True) for t in CLS) for c in "ABCD")

main_tex = r"""\begin{table*}[t]
\centering
\definecolor{lecol}{RGB}{234,242,255}\definecolor{mrcol}{RGB}{235,248,235}\definecolor{aocol}{RGB}{255,243,230}
\caption{Ablation of the realization techniques of Section~\ref{sec: System Realization and Adaptive Mechanisms}.
Row~1 is the core MSL (standard convolutions in the image encoder, no masked reconstruction, fixed tolerance);
row~8 is MSL with all three techniques on top, and the last line is the gain of row~8 over row~1. Rows~2--7 add the
techniques alone and in pairs. Each technique and the cells it improves share a colour:
\colorbox{lecol}{lightweight encoder}: """ + f"{gfl['A'] / gfl['D']:.1f}" + r"""$\times$ fewer GFLOPs and """ + \
    f"{par['A'] - par['D']:.0f}" + r"""\,M fewer parameters; \colorbox{mrcol}{masked reconstruction}: """ + \
    f"{msk['A']:.0f}" + r"""\,\%\,$\to$\,""" + f"{msk['D']:.0f}" + r"""\,\% of the quality kept when half the
input is missing; \colorbox{aocol}{AoII adaptive tolerance}: """ + f"{100 * (1 - ao_on / ao_off):.0f}" + r"""\,\% lower
age of incorrect information at the same channel cost. Task quality (6\,dB AWGN, full message) moves by at most """ + \
    f"{max(abs(v - 100) for v in qa.values()):.1f}" + r"""\,\% on the five tasks other than text reconstruction.}
\label{tab:ablation}
\setlength{\tabcolsep}{2.0pt}
\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}cl ccc cc cc c cccccc@{}}
\toprule
& & \multicolumn{3}{c}{\textbf{Technique enabled}}
& \multicolumn{2}{c}{\textbf{Efficiency}} & \multicolumn{2}{c}{\textbf{Robustness}} & \textbf{Timeliness}
& \multicolumn{6}{c}{\textbf{Task quality} (all segments delivered)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-10}\cmidrule(l){11-16}
\textbf{\#} & \textbf{Configuration} & \cellcolor{lecol}\shortstack{Light-\\weight\\enc.\ (LE)}
& \cellcolor{mrcol}\shortstack{Masked\\semantic\\rec.\ (MR)}
& \cellcolor{aocol}\shortstack{AoII\\adaptive\\tolerance}
& \shortstack{Params\\(M)\,$\downarrow$} & \shortstack{GFLOPs\\$\downarrow$}
& \shortstack{Erasure\\retention\\(\%)\,$\uparrow$} & \shortstack{Masked-\\input ret.\\(\%)\,$\uparrow$}
& \shortstack{AoII\\(slots)\\$\downarrow$}
& \shortstack{\textbf{Text Cls.}\\{\footnotesize$\{\mathrm{t}\}$}\\Acc.\ (\%)}
& \shortstack{\textbf{Video Sent.}\\{\footnotesize$\{\mathrm{t},\mathrm{a},\mathrm{v}\}$}\\Acc.\ (\%)}
& \shortstack{\textbf{Image Cls.}\\{\footnotesize$\{\mathrm{v}\}$}\\Acc.\ (\%)}
& \shortstack{\textbf{Text Rec.}\\{\footnotesize$\{\mathrm{t}\}$}\\BLEU}
& \shortstack{\textbf{Image Rec.}\\{\footnotesize$\{\mathrm{v}\}$}\\PSNR (dB)}
& \shortstack{\textbf{VQA}\\{\footnotesize$\{\mathrm{v},\mathrm{t}\}$}\\Acc.\ (\%)} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\par\smallskip
\parbox{\textwidth}{\scriptsize
One $G=7$ model per row and task, seed 0, the epoch with the best 12\,dB score. Params: deployed parameters of the six
per-task models, summed; GFLOPs: one sample, full message, mean over the six tasks. Erasure retention: score with each
segment lost with probability 0.5 / score with all segments (6\,dB, ten draws), mean over tasks; it comes from the MSL
core and no technique changes it. Masked-input retention: the same with half the input units (image patches, text
tokens, MOSEI frames) hidden from the encoder. AoII: mean age of incorrect information over the four classification
tasks (source change rate 0.05, $-4$\,dB, segment erasure 0.25), at the channel uses of the fixed tolerance $\eta=0.01$:
rows without the adaptive tolerance use that fixed rule, rows with it the best $\eta(a)=\eta_0e^{-\kappa a}$ within the
same channel uses. Gain: relative change for parameters, GFLOPs and AoII; difference in points (BLEU, dB) otherwise.
$^{\dagger}$Text reconstruction learns slowly without masked reconstruction and is still improving at the end of
its 30-epoch budget (BLEU at 12\,dB 0.04 at epoch 18, 0.14 at epoch 30, against 0.53 and 0.64 with it).}
\end{table*}
"""
open(f"{AB}/tab_ablation_compact.tex", "w").write("% generated by experiments/ablation/make_table.py -- do not edit by hand\n"
                                                  + main_tex)
print("wrote", f"{AB}/tab_ablation_compact.tex")
print({c: round(v, 2) for c, v in qa.items()}, round(ao_off, 2), round(ao_on, 2))
