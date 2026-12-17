"""Score and confidence of every prefix, per item.

    python -m fiveg.build_prefix_table --ckpt runs/msl/msl_imgc_G10/best.pt --task imgc
"""

import argparse
import os
import time

import torch

from MSL.nested import expand_keep, segment_widths, send_prefix
from fiveg.build_table import load_any
from fiveg.link import quantise
from fiveg.scoring import metric_of, score
from fiveg.testset import batches, to


def confidence(task, out):
    if task == "msa":
        return out.reshape(-1).abs()
    return out.float().softmax(-1).amax(-1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", default="imgc")
    p.add_argument("--q", default="0,1,2,3,4,6,8", help="bits per value; 0 = unquantised")
    p.add_argument("--limit", type=int, default=None)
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
    has_conf = task != "imgr"
    sc = torch.zeros(len(qs), G + 1, N, dtype=torch.float16)
    cf = torch.zeros(len(qs), G + 1, N, dtype=torch.float32) if has_conf else None
    print(f"[prefix] {task} ({metric}): N={N} G={G} widths={widths} q={qs}")

    t0, i = time.time(), 0
    for x, y, extra in data:
        x, y, extra = to(x, device), to(y, device), to(extra, device)
        target = x if task == "imgr" else y
        b = (x[0] if isinstance(x, tuple) else x).size(0)
        j = i + b
        zs = model.encode(task, model.inputs(task, x))

        def run(h, m):
            o = model.heads[task](h, m, b)
            s = score(task, o, target, extra).half().cpu()
            return s, (confidence(task, o).cpu() if has_conf else None)

        s0, c0 = run(torch.zeros(b, 0, device=device), 0)
        sc[:, 0, i:j] = s0
        if has_conf:
            cf[:, 0, i:j] = c0
        for m in range(1, G + 1):
            sent, _ = send_prefix(zs, keys, model.dims, G, m, None, "awgn")
            kp = torch.ones(b, m, dtype=torch.bool, device=device)
            for qi, q in enumerate(qs):
                xq = {k: quantise(sent[k], q) for k in keys}
                h = torch.cat([model.restorer[k](xq[k] * expand_keep(kp, wk[k]).to(xq[k].dtype), kp)
                               for k in keys], 1)
                s, c = run(h, m)
                sc[qi, m, i:j] = s
                if has_conf:
                    cf[qi, m, i:j] = c
        i = j
    for qi, q in enumerate(qs):
        print(f"  q={q}: " + " ".join(f"m{m}={sc[qi, m].float().mean():.3f}" for m in range(G + 1)))
    blob = {"score": sc, "q": qs, "widths": widths, "G": G, "task": task, "metric": metric,
            "ckpt": os.path.abspath(a.ckpt)}
    if has_conf:
        blob["conf"] = cf
    torch.save(blob, os.path.join(out, "prefix_table.pt"))
    print(f"[prefix] wrote {out}/prefix_table.pt ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
