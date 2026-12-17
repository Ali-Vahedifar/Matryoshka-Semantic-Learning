"""Evaluate one trained MSL model.

    python -m MSL.eval_msl --ckpt runs/msl/msl_imgc/best.pt
"""

import argparse
import json
import os
from types import SimpleNamespace

import torch

from common import protocol
from MSL.evaluate import evaluate, per_sample_losses
from MSL.objective import draw_input_masks
from MSL.train_msl import build_args, cost_per_level, load_data, make_model

ETAS = (0.01, 0.05, 0.1, 0.25)


def load(ckpt, device, data=None, workers=0):
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    defaults = vars(build_args().parse_args(["--tasks", blob["args"]["tasks"]]))
    args = SimpleNamespace(**{**defaults, **blob["args"]})
    if data:
        args.data = data
    args.workers = workers
    loaders, meta = load_data(args.tasks.split(","), args)
    model = make_model(args, meta)
    model.load_state_dict(blob["model"])
    return model.to(device).eval(), args, loaders, meta


def fmt(v):
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"


@torch.no_grad()
def gallery(model, task, loader, device, path, ratio=0.75, n=8):
    from torchvision.utils import save_image
    cfg = SimpleNamespace(mask_img=ratio, mask_txt=0, mask_seq=0)
    x, _ = next(iter(loader))
    xs = model.inputs(task, x[:n].to(device))
    rows = torch.ones(n, dtype=torch.bool, device=device)
    drops = draw_input_masks(model, task, xs, cfg, ratio=ratio, rows=rows)
    zs = model.encode(task, xs, drops)
    rec = model.level_output(task, zs, model.G, protocol.SNR_HIGH)
    save_image(torch.cat([xs[0], xs[0] * (1 - drops[0]), rec]), path, nrow=n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default=None)
    p.add_argument("--erase", default="0,0.25,0.5")
    p.add_argument("--input-mask", default="0.25,0.5,0.75")
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--bleu-batches", type=int, default=None)
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, args, loaders, meta = load(a.ckpt, device, a.data)
    G, na = model.G, meta.get("num_answers")
    erase = [float(v) for v in a.erase.split(",")]
    masks = [float(v) for v in a.input_mask.split(",")]
    kw = dict(num_answers=na, eval_batches=a.eval_batches,
              bleu_batches=a.bleu_batches, seed=a.seed, cfg=args)
    report, md = {}, []

    for task in args.tasks.split(","):
        test = loaders[task][1]
        r = report[task] = {}
        md.append(f"## {task}\n")

        r["grid"] = {}
        for e in erase:
            res = evaluate(model, task, test, device, protocol.SNR_TEST,
                           args.channel, erase_p=e, **kw)
            r["grid"][str(e)] = {str(s): {str(m): v for m, v in row.items()}
                                 for s, row in res.items()}
        md.append("| eps | SNR | " + " | ".join(f"m={m}" for m in range(G + 1)) + " |")
        md.append("|---" * (G + 3) + "|")
        for e in erase:
            for s in (protocol.SNR_LOW, protocol.SNR_HIGH):
                row = r["grid"][str(e)][str(s)]
                md.append(f"| {e:g} | {s:g} | " + " | ".join(
                    fmt(row[str(m)]) for m in range(G + 1)) + " |")
        base = r["grid"]["0.0"] if "0.0" in r["grid"] else None
        if base:
            r["retention"] = {
                str(e): {str(s): r["grid"][str(e)][str(s)][str(G)]
                         / max(base[str(s)][str(G)], 1e-9)
                         for s in protocol.SNR_TEST} for e in erase}
            md.append("\nRetention at full level (metric(eps)/metric(0)): " + ", ".join(
                f"eps={e:g}: {r['retention'][str(e)][str(protocol.SNR_HIGH)]:.3f}"
                f" @{protocol.SNR_HIGH:g}dB" for e in erase if e > 0))

        r["input_mask"] = {}
        for mu in masks:
            res = evaluate(model, task, test, device, [protocol.SNR_HIGH],
                           args.channel, input_mask=mu, **kw)
            r["input_mask"][str(mu)] = {str(m): v for m, v in
                                        res[protocol.SNR_HIGH].items()}
        md.append("\nInput masking @ full level, SNR_HIGH: " + ", ".join(
            f"mu={mu:g}: {fmt(r['input_mask'][str(mu)][str(G)])}" for mu in masks))

        losses = per_sample_losses(model, task, test, device, protocol.SNR_HIGH,
                                   args.channel, num_answers=na,
                                   max_batches=a.eval_batches, seed=a.seed)
        R = losses.mean(0)
        delta = [None] + [float(R[m - 1] - R[m]) for m in range(1, G + 1)]
        deficit = [float(R[m] - R[G]) for m in range(G + 1)]
        r["risk"] = [float(v) for v in R]
        r["semantic_value"] = delta
        r["deficit"] = deficit
        r["negative_value_levels"] = [m for m in range(1, G + 1) if delta[m] < 0]
        md.append("\n| m | R^(m) | Delta | g(m) | channel uses |")
        md.append("|---|---|---|---|---|")
        for m in range(G + 1):
            md.append(f"| {m} | {R[m]:.4f} | "
                      f"{'' if delta[m] is None else f'{delta[m]:.4f}'} | "
                      f"{deficit[m]:.4f} | {model.channel_uses(task, m)} |")
        if r["negative_value_levels"]:
            md.append(f"\nDelta < 0 at levels {r['negative_value_levels']}: "
                      "that level head is worse than its predecessor.")

        g_inst = losses[:, 1:] - losses[:, G:G + 1]
        r["mstar"] = {}
        for eta in ETAS:
            ok = g_inst <= eta
            mstar = ok.float().argmax(1) + 1
            hist = torch.bincount(mstar, minlength=G + 1)[1:].tolist()
            cu = sum(h * model.channel_uses(task, m + 1) for m, h in enumerate(hist))
            r["mstar"][str(eta)] = {"hist": hist,
                                    "mean_channel_uses": cu / max(len(mstar), 1),
                                    "full_channel_uses": model.channel_uses(task)}
        md.append("\nShortest sufficient prefix m*(s): " + "; ".join(
            f"eta={eta:g} -> mean {v['mean_channel_uses']:.0f}/"
            f"{v['full_channel_uses']} channel uses"
            for eta, v in ((e, r["mstar"][str(e)]) for e in ETAS)))

        r["cost_per_level"] = cost_per_level(model, task, loaders[task][0],
                                             device, na)
        md.append("\nGFLOPs per level: " + ", ".join(
            f"m={m}: {v['gflops']}" for m, v in r["cost_per_level"].items()) + "\n")

        if task == "imgr":
            gallery(model, task, test, device,
                    os.path.join(os.path.dirname(a.ckpt), "gallery_mask75.png"))

    out = os.path.dirname(a.ckpt)
    with open(os.path.join(out, "eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out, "eval.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
