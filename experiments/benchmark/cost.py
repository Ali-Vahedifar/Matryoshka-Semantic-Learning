"""Parameters and GFLOPs of every method.

    python -m experiments.benchmark.cost
"""

import json
import os
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from baselines.deepsc.model import DeepSCText
from baselines.musc.model import MUSCVQA
from baselines.udeepsc.model import UDeepSCTask
from baselines.vqvae.train import VQVAEForLoop
from common.tasks import build_data
from common.train_loop import measure_gflops
from experiments.benchmark.table import LABEL, OUT, RUNS, TASKS
from MSL.train_msl import build_args, cost_per_level, load_data, make_model

BUILD = {"DeepSC": lambda t, kw: DeepSCText(**kw), "MU-SC": lambda t, kw: MUSCVQA(**kw),
         "VQ-VAE-SC": lambda t, kw: VQVAEForLoop(task=t, coded=True, **kw),
         "U-DeepSC": lambda t, kw: UDeepSCTask(t, **kw)}


def millions(params):
    return sum(p.numel() for p in params) / 1e6


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    with sdpa_kernel(SDPBackend.MATH):
        out = count_all()
    write(out)


def count_all():
    data = SimpleNamespace(data="./data", batch_size=8, workers=0)
    out = {}
    for method, build in BUILD.items():
        for task in RUNS[method]:
            _, test, kw = build_data(task, data)
            kw.pop("_vocab", None)
            model = build(task, kw)
            out.setdefault(method, {})[task] = {"params_m": millions(model.parameters()),
                                                "gflops": measure_gflops(model, task, test, "cpu", kw.get("num_answers"))}
            print(method, task, out[method][task], flush=True)
    for task in TASKS:
        args = build_args().parse_args(["--tasks", task, "--batch-size", "8"])
        loaders, meta = load_data([task], args)
        model = make_model(args, meta)
        lv = cost_per_level(model, task, loaders[task][1], "cpu", meta.get("num_answers"))
        out.setdefault("MSL (ours)", {})[task] = {
            "params_m": millions(model.parameters()) - millions(model.rec.parameters()),
            "gflops": lv[model.G]["gflops"], "gflops_per_level": {m: v["gflops"] for m, v in lv.items()}}
        print("MSL", task, out["MSL (ours)"][task], flush=True)
    return out


def write(out):
    lines = ["Parameters (M), summed over a method's tasks, and GFLOPs per sample.", "",
             "| Method | Params (M) | " + " | ".join(LABEL[t] for t in TASKS) + " | Mean |",
             "|---|---|" + "---|" * len(TASKS) + "---|"]
    for m, row in out.items():
        g = [row[t]["gflops"] for t in row]
        lines.append(f"| {m} | {sum(r['params_m'] for r in row.values()):.1f} | "
                     + " | ".join(f"{row[t]['gflops']:.3f}" if t in row else "n/a" for t in TASKS)
                     + f" | {sum(g) / len(g):.2f} |")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "cost.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OUT, "cost.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
