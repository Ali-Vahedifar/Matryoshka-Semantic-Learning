"""The same table for the six-task U-DeepSC.

    python -m fiveg.build_table_udeepsc_unified --task imgc
"""

import argparse
import os
import time

import torch

from fiveg.models.bert_data import loaders
from fiveg.link import quantise
from fiveg.scoring import metric_of, score
from fiveg.models.udeepsc_unified import UDeepSC
from fiveg.models.train_udeepsc_unified import dev


def take(v, keep):
    if v is None:
        return None
    return tuple(t[keep] for t in v) if isinstance(v, tuple) else v[keep]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["imgc", "imgr", "textc", "msa", "vqa"])
    p.add_argument("--ckpt", default="runs/udeepsc/udeepsc_unified/best.pt")
    p.add_argument("--q", default="0,1,2,3,4,6,8")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=200)
    a = p.parse_args()
    task = a.task
    device = "cuda" if torch.cuda.is_available() else "cpu"

    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    _, te, meta = loaders(task, a.batch, 0)
    vocab = 30522
    model = UDeepSC(blob["num_answers"], vocab).to(device).eval()
    model.load_state_dict(blob["model"])
    metric = metric_of(task)
    qs = [int(v) for v in a.q.split(",")]
    dtype = torch.uint8 if metric == "accuracy" and task != "vqa" else torch.float16

    rows, n, values, t0 = [], 0, None, time.time()
    for x, y, e in te:
        x, y, e = dev(x, device), dev(y, device), dev(e, device)
        if task == "msa":
            keep = y.reshape(-1) != 0
            x, y = take(x, keep), y[keep]
        b = (x[0] if isinstance(x, tuple) else x).size(0)
        if a.limit is not None and n + b > a.limit:
            r_ = a.limit - n
            sl = torch.arange(r_, device=device)
            x, y, e = take(x, sl), (None if y is None else y[:r_]), take(e, sl)
            b = r_
        if b == 0:
            break
        sym = model.transmit(task, x)
        values = sum(v[0].numel() for v in sym.values())
        target = x if task == "imgr" else y

        def run(rx):
            o = model.receive(task, rx)
            if task == "imgr":
                o = model.patches_to_image(o).clamp(0, 1)
            return score(task, o, target, e).cpu()

        lost = run({k: torch.zeros_like(v) for k, v in sym.items()})
        r = torch.zeros(len(qs), 3, b)
        for qi, q in enumerate(qs):
            rx = {k: quantise(v.reshape(b, -1), q).reshape(v.shape) for k, v in sym.items()}
            r[qi, 0] = r[qi, 1] = lost
            r[qi, 2] = run(rx)
        rows.append(r)
        n += b
        if a.limit is not None and n >= a.limit:
            break
    S = torch.cat(rows, -1).to(dtype)
    for qi, q in enumerate(qs):
        print(f"  q={q}: decoded {S[qi, 2].float().mean():.4f}, lost {S[qi, 1].float().mean():.4f}")
    out = os.path.join("runs", "fiveg", "table", f"udeepsc_unified_{task}")
    os.makedirs(out, exist_ok=True)
    torch.save({"score": S, "metric": metric, "offset": [0, 1], "q": qs, "widths": [values],
                "cu": [0, values // 2], "G": 1, "task": task, "model": "udeepsc_unified",
                "ckpt": os.path.abspath(a.ckpt)}, os.path.join(out, "digital_table.pt"))
    print(f"[udeepsc unified digital] {task}: N={n}, {values} values; wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
