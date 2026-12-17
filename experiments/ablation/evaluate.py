"""Evaluate the ablation models.

    python -m experiments.ablation.evaluate [--configs D] [--tasks imgc,...]
"""

import argparse
import json
import os
import statistics as st

import torch

from experiments.ablation import train as abl
from MSL import aoii
from MSL.eval_msl import load
from MSL.evaluate import evaluate

RUNS, EVAL = "runs/ablation", "results/ablation/eval"
TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")
IMAGE = ("imgc", "imgr", "vqa")
SNR = 6.0


def run_dir(cfg, task):
    """The light/std switch only touches image encoders, so text models are shared"""
    if cfg == "D" or (cfg == "C" and task not in IMAGE):
        return f"runs/msl/msl_{task}"
    if cfg == "A" and task not in IMAGE:
        return f"{RUNS}/B_{task}"
    return f"{RUNS}/{cfg}_{task}"


def eval_model(path, task, do_aoii):
    std = os.path.exists(f"{path}/std_conv")
    if std:
        abl.use_std_conv()
    else:
        import MSL.encoders
        from MSL.blocks import InvertedResidual
        MSL.encoders.InvertedResidual = InvertedResidual
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, args, loaders, meta = load(f"{path}/best.pt", dev)
    test, G = loaders[task][1], model.G
    kw = dict(levels=[G], num_answers=meta.get("num_answers"), bleu_batches=getattr(args, "bleu_batches", None))
    r = {"path": path, "std_conv": std, "G": G}
    for name, p, mask, seeds in (("all", 0.0, 0.0, 10), ("erased", 0.5, 0.0, 10), ("masked", 0.0, 0.5, 3)):
        v = [evaluate(model, task, test, dev, [SNR], erase_p=p, input_mask=mask, cfg=args, seed=1234 + s, **kw)[SNR][G]
             for s in range(seeds)]
        r[name] = {"mean": st.mean(v), "sd": st.stdev(v), "runs": v}
        print(f"  {task} {name} {r[name]['mean']:.4f} +- {r[name]['sd']:.4f}", flush=True)
    met = json.load(open(f"{path}/metrics.json"))
    c = met["cost_per_level"][task] if task in met["cost_per_level"] else met["cost_per_level"]
    r["params_deployed_m"] = met["params_deployed"] / 1e6
    r["gflops"] = c[str(max(int(k) for k in c))]["gflops"]
    r["gpu_hours"] = met["gpu_hours"]
    if do_aoii and task in aoii.CLASS_TASKS + ("msa",):
        tab = aoii.tabulate(model, task, test, dev, -4.0, 0.25, 4, 5000, meta.get("num_answers"), args.channel, 0)
        cu = [model.channel_uses(task, m) for m in range(G + 1)]
        r["aoii"] = {"channel_uses": cu,
                     "rows": [aoii.simulate(task, tab, cu, pol, 500, 2000, 0.05, "proxy", 0)
                              for pol in aoii.policy_grid(G)]}
        print(f"  {task} aoii: {len(r['aoii']['rows'])} policies", flush=True)
    del model
    torch.cuda.empty_cache()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="A,B,C,D")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--no-aoii", action="store_true")
    a = p.parse_args()
    os.makedirs(EVAL, exist_ok=True)
    done = {}
    for cfg in a.configs.split(","):
        for task in a.tasks.split(","):
            out = f"{EVAL}/{cfg}_{task}.json"
            path = run_dir(cfg, task)
            if os.path.exists(out):
                continue
            if not os.path.exists(f"{path}/best.pt") or not os.path.exists(f"{path}/metrics.json"):
                print(f"{cfg} {task}: {path} not finished, skipped", flush=True)
                continue
            prev = next((f for f in os.listdir(EVAL) if f.endswith(f"_{task}.json")
                         and json.load(open(f"{EVAL}/{f}"))["path"] == path), None)
            if prev:
                r = json.load(open(f"{EVAL}/{prev}"))
            else:
                print(f"{cfg} {task}: {path}", flush=True)
                r = done[path] = eval_model(path, task, not a.no_aoii)
            json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
