"""Implementation table, read from the checkpoints.

    python -m experiments.robustness.arch_table
"""

import json
import os
import time
from types import SimpleNamespace

import torch
import yaml

from experiments.robustness import lib
from MSL.nested import segment_widths
from MSL.train_msl import build_args, make_model

OUT = os.path.join(lib.RES, "T_arch_table")
CKPT = {t: lib.MSL_CKPT[t] for t in lib.TASKS}
NAME = {"textc": "Text Cls.", "msa": "Video Sent.", "imgc": "Image Cls.",
        "textr": "Text Rec.", "imgr": "Image Rec.", "vqa": "VQA"}
MOD = {"img": r"\mathrm{v}", "txt": r"\mathrm{t}", "mosei_t": r"\mathrm{t}",
       "mosei_a": r"\mathrm{a}", "mosei_v": r"\mathrm{v}"}


def n_params(mod):
    return sum(p.numel() for p in mod.parameters())


def load(task, path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    defaults = vars(build_args().parse_args(["--tasks", blob["args"]["tasks"]]))
    args = SimpleNamespace(**{**defaults, **blob["args"]})
    model = make_model(args, blob["data_meta"])
    model.load_state_dict(blob["model"])
    return model, args, blob


def describe(task, model, args, blob):
    keys = model.keys(task)
    G = model.G
    dims = {k: model.dims[k] for k in keys}
    cu = [model.channel_uses(task, m) for m in range(1, G + 1)]
    assert cu == [sum(D >> (G - m) for D in dims.values()) // 2
                  for m in range(1, G + 1)], task
    widths = {k: segment_widths(D, G) for k, D in dims.items()}
    assert all(sum(w) == dims[k] for k, w in widths.items())
    enc = sum(n_params(model.enc[k]) for k in keys)
    res = sum(n_params(model.restorer[k]) for k in keys)
    head = n_params(model.heads[task])
    rec = sum(n_params(v) for v in model.rec.values())
    assert enc + res + head + rec == n_params(model), task
    info = dict(
        checkpoint=CKPT[task], epoch=blob["epoch"] + 1, G=G, dims=dims,
        segment_widths=widths, channel_uses=cu,
        exit_stage_per_segment={k: model.enc[k].segments.schedule for k in keys},
        params=dict(encoder=enc, restorer=res, head=head,
                    deployed_tx=enc, deployed_rx=res + head,
                    masked_rec_training_only=rec, total=n_params(model)),
        data_meta=blob["data_meta"],
        train=dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   weight_decay=args.weight_decay, erase_p=args.erase_p,
                   lambda_rec=args.lambda_rec, snr_train=blob["meta"]["snr_train"]),
    )
    if "img" in keys:
        e = model.enc["img"]
        info["image_encoder"] = dict(
            stage_channels=[e.emit[i][0].in_channels for i in range(len(e.stages))],
            blocks=[len(s) for s in e.stages],
            params=n_params(e))
    if "txt" in keys:
        e = model.enc["txt"]
        emb = sum(n_params(v) for v in e.embed.values())
        info["text_encoder"] = dict(layers=len(e.layers), d_model=e.d_model,
                                    params_without_embedding=n_params(e) - emb,
                                    embedding_params=emb)
    if task == "imgr":
        b = model.heads[task].body
        info["image_decoder"] = dict(base=b.base, start=b.s0, hidden=b.fc.in_features)
    if task == "textr":
        b = model.heads[task].body
        info["text_decoder"] = dict(layers=len(b.blocks.layers), d_model=b.d_model,
                                    memory_tokens=b.n_mem, max_len=b.max_len,
                                    hidden=b.to_mem.in_features)
    return info


def fmt_int(v):
    return f"{v:,}".replace(",", "{,}")


def latex(rows):
    def mult(vals):
        vals = list(vals)
        if len(set(vals)) == 1 and len(vals) > 1:
            return f"{len(vals)}$\\times${fmt_int(vals[0])}"
        return " + ".join(fmt_int(v) for v in vals)

    inp = {
        "textc": f"SST-2, $\\le${rows['textc']['data_meta']['max_lens']['sst2']} tokens",
        "msa": "CMU-MOSEI, 50 frames",
        "imgc": "CIFAR-10, 32$\\times$32",
        "textr": f"Europarl, $\\le${rows['textr']['data_meta']['max_lens']['europarl']} tokens",
        "imgr": "CIFAR-10, 32$\\times$32",
        "vqa": (f"VQAv2, 48$\\times$48 $+$ $\\le$"
                f"{rows['vqa']['data_meta']['max_lens']['vqa']} tokens"),
    }
    t = rows["textc"]["text_encoder"]
    m = rows["msa"]
    tx_enc = f"Transformer, {t['layers']}\\,L, {t['d_model']}\\,d"
    img_enc = "Inv.-residual CNN, 4 stages"
    enc = {
        "textc": tx_enc,
        "msa": "Conv $+$ Transformer, 2\\,L, 128\\,d (each)",
        "imgc": img_enc,
        "textr": tx_enc,
        "imgr": img_enc,
        "vqa": "CNN (v) $+$ Transformer (t)",
    }
    ans = rows["vqa"]["data_meta"]["num_answers"]
    td = rows["textr"]["text_decoder"]
    head = {
        "textc": "MLP, 512\\,d $\\to$ 2",
        "msa": "MLP, 512\\,d $\\to$ score",
        "imgc": "MLP, 512\\,d $\\to$ 10",
        "textr": f"Transformer dec., {td['layers']}\\,L, {td['d_model']}\\,d",
        "imgr": "Transp.-conv dec., 3 up-steps",
        "vqa": f"MLP, 512\\,d $\\to$ {fmt_int(ans)}",
    }
    lines = []
    for task in ("textc", "msa", "imgc", "textr", "imgr", "vqa"):
        r = rows[task]
        keys = list(r["dims"])
        mods = ",".join(MOD[k] for k in keys)
        D = mult(r["dims"].values())
        d1 = mult(w[0] for w in r["segment_widths"].values())
        cu = r["channel_uses"]
        p = r["params"]
        lines.append(
            f"{NAME[task]} & {inp[task]} & $\\{{{mods}\\}}$ & {enc[task]} & {D} & {d1} & "
            f"{fmt_int(cu[0])}--{fmt_int(cu[-1])} & {head[task]} & "
            f"{p['deployed_tx'] / 1e6:.2f} / {p['deployed_rx'] / 1e6:.2f} \\\\")

    ie = rows["imgc"]["image_encoder"]
    ch = "/".join(map(str, ie["stage_channels"]))
    bl = "/".join(map(str, ie["blocks"]))
    vocab = "/".join(fmt_int(v) for v in (
        rows["textc"]["data_meta"]["vocab_sizes"]["sst2"],
        rows["textr"]["data_meta"]["vocab_sizes"]["europarl"],
        rows["vqa"]["data_meta"]["vocab_sizes"]["vqa"]))
    md = rows["msa"]["data_meta"]["mosei_dims"]
    ex = rows["vqa"]["exit_stage_per_segment"]
    exm = rows["msa"]["exit_stage_per_segment"]["mosei_t"]
    idd = rows["imgr"]["image_decoder"]
    res2048 = rows["imgc"]["params"]["restorer"] / 1e6
    res512 = rows["msa"]["params"]["restorer"] / 3e6
    total = sum(r["params"]["deployed_tx"] + r["params"]["deployed_rx"]
                for r in rows.values()) / 1e6
    G = rows["imgc"]["G"]

    def run_of(stages):
        out, j = [], 0
        while j < len(stages):
            k = j
            while k + 1 < len(stages) and stages[k + 1] == stages[j]:
                k += 1
            seg = f"{j + 1}" if j == k else f"{j + 1}--{k + 1}"
            out.append(f"{seg} after {stages[j]}")
            j = k + 1
        return ", ".join(out)

    note = (
        f"All models use $G={G}$: $d^i_1=d^i_2=D_i/2^{{{G - 1}}}$ and "
        f"$d^i_j=D_i/2^{{{G + 1}-j}}$ for $j\\ge 2$, so each level doubles the prefix, and a "
        f"level-$m$ prefix costs $c^{{\\mathrm{{ch}}}}(m)=\\tfrac12\\sum_{{i\\in\\mathcal{{I}}_k}}"
        f"D_i/2^{{{G}-m}}$ channel uses (two real values per complex channel use); "
        f"$c^{{\\mathrm{{ch}}}}$ doubles from level 1 to level {G}. "
        f"Text encoder: pre-norm Transformer, 8 heads, trained from scratch on word tokens "
        f"(vocabularies {vocab}). Image encoder: inverted-residual (depthwise-separable) CNN, "
        f"3$\\times$3 stem, stages of {bl} blocks with {ch} channels; VQAv2 images are "
        f"96$\\times$96 crops average-pooled to 48$\\times$48. CMU-MOSEI encoders: width-3 temporal "
        f"convolution and a 2-layer Transformer (4 heads) per modality on {md[0]}-d text, "
        f"{md[1]}-d acoustic and {md[2]}-d visual features. Segment $j$ is a linear map of the "
        f"pooled features of every stage computed so far, so a short prefix runs only part of the "
        f"encoder (segments emitted after stage/layer: image {run_of(ex['img'])}; text "
        f"{run_of(ex['txt'])}; CMU-MOSEI {run_of(exm)}). Receiver: per modality, a restorer "
        f"$\\mathrm{{Dec}}_i$ (2-layer Transformer, 128\\,d, one token per segment, a learned token "
        f"for an erased one; {res2048:.2f}\\,M parameters for $D_i=2048$, {res512:.2f}\\,M for 512), "
        f"then a per-level linear map of the level-$m$ prefix into one shared task head. "
        f"Text decoder: {td['memory_tokens']} memory tokens, 8 heads, greedy decoding. Image decoder: linear map to {idd['base']}$\\times${idd['start']}"
        f"$\\times${idd['start']}, three stride-2 transposed convolutions, 3$\\times$3 output "
        f"convolution, sigmoid. Video sentiment regresses the score in $[-3,3]$ (L1 loss) and is "
        f"scored by the sign. Params: deployed parameters in millions, transmitter (encoders) / "
        f"receiver (restorers and heads); the masked-reconstruction decoders "
        f"(Section~\\ref{{sec:masked-recon}}) are used only in training and are not counted. "
        f"Sum over the six models: {total:.1f}\\,M."
    )
    head_row = (r"\textbf{Task} & \textbf{Data, input} & $\mathcal{I}_k$ & "
                r"\textbf{Encoder} $\mathrm{Enc}_i$ & $D_i$ & $d^i_1$ & "
                r"$c^{\mathrm{ch}}(1)$--$c^{\mathrm{ch}}(G)$ & \textbf{Task head} & "
                r"\shortstack{\textbf{Params (M)}\\Tx / Rx} \\")
    return "\n".join([
        "% Generated by experiments/robustness/arch_table.py from the benchmark checkpoints; do not edit by hand.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Implementation of MSL behind Table~\ref{tab:erasure_per_task}: encoders, "
        r"task heads, embedding widths and message length per task.}",
        r"\label{tab:arch}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l c l c c c l c@{}}",
        r"\toprule",
        head_row,
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\par\smallskip",
        r"\parbox{\textwidth}{\scriptsize",
        note + "}",
        r"\end{table*}",
        "",
    ])


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rows = {}
    for task, path in CKPT.items():
        model, args, blob = load(task, path)
        rows[task] = describe(task, model, args, blob)
        print(task, "epoch", rows[task]["epoch"], "c(m)", rows[task]["channel_uses"],
              "Tx/Rx M", rows[task]["params"]["deployed_tx"] / 1e6,
              rows[task]["params"]["deployed_rx"] / 1e6, flush=True)
    e17 = json.load(open(os.path.join(lib.RES, "E1.7_compute", "raw_costs.json")))
    for task, r in rows.items():
        got = [x["channel_uses"] for x in e17["msl"][task]]
        assert got == r["channel_uses"], (task, got, r["channel_uses"])
    tex = latex(rows)
    with open(os.path.join(OUT, "table.tex"), "w") as f:
        f.write(tex)
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(OUT, "config.yaml"), "w") as f:
        yaml.safe_dump(dict(script="experiments/robustness/arch_table.py", checkpoints=CKPT,
                            device="cpu", training=False,
                            note="Table I checkpoints (best.pt, G=7); parameter "
                                 "counts from the loaded models; channel uses "
                                 "cross-checked against results/robustness/E1.7_compute."),
                       f, sort_keys=False)
    msg = f"done, {time.time() - t0:.1f} s on CPU, 0 GPU-h"
    print(msg)
    with open(os.path.join(OUT, "run.log"), "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


if __name__ == "__main__":
    main()
