"""Score of every item for each bit width, level and loss pattern.

    python -m fiveg.build_table --ckpt runs/msl/msl_unified_G10/last.pt --task imgc
"""

import argparse
import os
import time

import torch

from MSL.eval_msl import load
from MSL.nested import expand_keep, segment_widths, send_prefix
from fiveg.link import quantise
from fiveg.scoring import metric_of, score
from fiveg.testset import batches, to


def load_any(ckpt, device):
    """MSL/eval_msl.load, or the image model's own build_model for its checkpoints"""
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "trainer" not in blob:
        return load(ckpt, device)
    from types import SimpleNamespace
    from fiveg.models.train_msl_image import TASK, build_model
    from common.tasks import build_data
    args = SimpleNamespace(**{**blob["args"], "workers": 0})
    model = build_model(args)
    model.load_state_dict(blob["model"])
    _, te, _ = build_data(TASK, args)
    return model.to(device).eval(), args, {TASK: (None, te)}, {}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", default="imgc")
    p.add_argument("--q", default="0,1,2,3,4,6,8", help="bits per value; 0 = unquantised")
    p.add_argument("--limit", type=int, default=None, help="first N test items only")
    p.add_argument("--out", default=None, help="default: runs/fiveg/table/<ckpt dir name>")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, args, loaders, meta = load_any(a.ckpt, device)
    task, G = a.task, model.G
    metric = metric_of(task)
    keys = model.keys(task)
    wk = {k: segment_widths(model.dims[k], G) for k in keys}
    widths = [sum(wk[k][j] for k in keys) for j in range(G)]
    qs = [int(v) for v in a.q.split(",")]
    out = a.out or os.path.join("runs", "fiveg", "table",
                                os.path.basename(os.path.dirname(os.path.abspath(a.ckpt))))
    os.makedirs(out, exist_ok=True)

    data = batches(task, loaders[task][1], a.limit, meta.get("num_answers"))
    N = sum(b[1].size(0) if b[1] is not None else b[2][0].size(0) for b in data)
    offset = [2 ** m - 1 for m in range(G + 1)]
    P = 2 ** (G + 1) - 1
    binary = metric == "accuracy" and task != "vqa"
    correct = torch.zeros(len(qs), P, N, dtype=torch.uint8 if binary else torch.float16)
    print(f"[digital] {task} ({metric}): N={N} G={G} modalities={keys} widths={widths} q={qs} patterns={P}")

    t0 = time.time()
    i = 0
    for x, y, extra in data:
        x, y, extra = to(x, device), to(y, device), to(extra, device)
        target = x if task == "imgr" else y
        b = (x[0] if isinstance(x, tuple) else x).size(0)
        j = i + b
        zs = model.encode(task, model.inputs(task, x))

        def run(h, m):
            o = model.heads[task](h, m, b)
            return score(task, o, target, extra).to(correct.dtype).cpu()

        correct[:, 0, i:j] = run(torch.zeros(b, 0, device=device), 0)
        for m in range(1, G + 1):
            sent, _ = send_prefix(zs, keys, model.dims, G, m, None, "awgn")
            bits = (torch.arange(2 ** m)[:, None] >> torch.arange(m)[None]) & 1  # [2^m, m]
            for qi, q in enumerate(qs):
                xq = {k: quantise(sent[k], q) for k in keys}
                for pi in range(2 ** m):
                    kp = bits[pi].bool().to(device).expand(b, m)
                    h = torch.cat([model.restorer[k](xq[k] * expand_keep(kp, wk[k]).to(xq[k].dtype), kp)
                                   for k in keys], 1)
                    correct[qi, offset[m] + pi, i:j] = run(h, m)
        i = j
        print(f"  {i}/{N} [{time.time() - t0:.0f}s]", flush=True)
    for qi, q in enumerate(qs):
        full = correct[qi, offset[G] + 2 ** G - 1].float().mean()
        lvl1 = correct[qi, offset[1] + 1].float().mean()
        print(f"  q={q}: full level, nothing lost {full:.4f}; level 1 {lvl1:.4f}")

    torch.save({"score": correct, "metric": metric, "offset": offset, "q": qs, "widths": widths,
                "cu": [model.channel_uses(task, m) for m in range(G + 1)], "G": G, "task": task,
                "ckpt": os.path.abspath(a.ckpt)},
               os.path.join(out, "digital_table.pt"))
    print(f"[digital] wrote {out}/digital_table.pt ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
