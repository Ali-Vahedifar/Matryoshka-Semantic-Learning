"""The same table for a single-task U-DeepSC.

    python -m fiveg.build_table_udeepsc --task imgr
"""

import argparse
import os
import time
from types import SimpleNamespace

import torch

from common.tasks import build_data
from baselines.udeepsc.blocks import power_norm_batchwise
from baselines.udeepsc.model import UDeepSCTask
from fiveg.link import quantise
from fiveg.scoring import metric_of, score
from fiveg.testset import batches, to


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="imgc", choices=["imgc", "imgr", "textc", "msa", "vqa"])
    p.add_argument("--limit", type=int, default=None, help="first N test items only")
    p.add_argument("--ckpt", default=None, help="default: runs/udeepsc/udeepsc_<task>/best.pt")
    p.add_argument("--data", default="./data")
    p.add_argument("--q", default="0,1,2,3,4,6,8", help="bits per value; 0 = unquantised")
    p.add_argument("--out", default=None, help="default: runs/fiveg/table/<ckpt dir name>")
    a = p.parse_args()

    task = a.task
    ckpt = a.ckpt or f"runs/udeepsc/udeepsc_{task}/best.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, test_loader, kw = build_data(task, SimpleNamespace(data=a.data, batch_size=500, workers=4))
    net = UDeepSCTask(task, **{k: v for k, v in kw.items() if not k.startswith("_")}).to(device).eval()
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    metric = metric_of(task)
    qs = [int(v) for v in a.q.split(",")]
    out = a.out or os.path.join("runs", "fiveg", "table",
                                os.path.basename(os.path.dirname(os.path.abspath(ckpt))))
    os.makedirs(out, exist_ok=True)

    values = net.n_tokens * net.num_symbols
    binary = metric == "accuracy" and task != "vqa"
    dtype = torch.uint8 if binary else torch.float16
    rows = []
    print(f"[udeepsc digital] {task}: {values} values = {values // 2} cu, q={qs}")
    t0 = time.time()
    for x, y, extra in batches(task, test_loader, a.limit, kw.get("num_answers")):
        x, y, extra = to(x, device), to(y, device), to(extra, device)
        target = x if task == "imgr" else y
        b = (x[0] if isinstance(x, tuple) else x).size(0)
        s = power_norm_batchwise(net.to_channel(net.encode(x)))  # [b, tokens, 16]
        shape = s.shape

        def run(rx):
            o = net.decode(net.from_channel(rx))
            return score(task, o.clamp(0, 1) if task == "imgr" else o, target, extra)

        lost = run(torch.zeros(shape, device=device))
        r = torch.zeros(len(qs), 3, b)
        for qi, q in enumerate(qs):
            r[qi, 0] = r[qi, 1] = lost.cpu()
            r[qi, 2] = run(quantise(s.reshape(b, -1), q).reshape(shape)).cpu()
        rows.append(r)
    score_t = torch.cat(rows, -1).to(dtype)
    for qi, q in enumerate(qs):
        print(f"  q={q}: decoded {score_t[qi, 2].float().mean():.4f}, lost {score_t[qi, 1].float().mean():.4f}")

    torch.save({"score": score_t, "metric": metric, "offset": [0, 1], "q": qs,
                "widths": [values], "cu": [0, values // 2], "G": 1, "task": task,
                "model": "udeepsc", "ckpt": os.path.abspath(ckpt)},
               os.path.join(out, "digital_table.pt"))
    print(f"[udeepsc digital] wrote {out}/digital_table.pt ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
