"""GFLOPs and latency vs prefix length.

    python -m experiments.robustness.compute
"""

import os
import statistics as st
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from common.tasks import split_batch
from experiments.robustness import lib

TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")


def flops(fn):
    # the fast path and CPU flash attention are invisible to the FLOP counter
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
            fn()
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return fc.get_total_flops()


def latency(fn, dev, reps=50, warm=10):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return 1000 * st.median(ts)


def first_item(test, task, dev, na):
    batch = next(iter(test))
    x, target, aux, extra = split_batch(task, batch, dev, na)
    one = lambda t: t[:1] if torch.is_tensor(t) else tuple(one(u) for u in t)
    return one(x), (None if aux is None else aux[:1])


@torch.no_grad()
def msl_costs(key, log):
    rows = []
    for dev in ("cuda", "cpu"):
        if dev == "cpu":
            torch.set_num_threads(4)
        model, args, test, meta, task = lib.load_msl(key, dev)
        x, aux = first_item(test, task, dev, meta.get("num_answers"))
        xs = model.inputs(task, x)
        G = model.G
        for m in range(1, G + 1):
            zs = model.encode(task, xs, upto=m)
            _, zh = model.restore(task, zs, m, 12.0, "awgn", None)
            h = torch.cat([zh[k] for k in model.keys(task)], 1)
            head = model.heads[task]
            fe = lambda: model.encode(task, xs, upto=m)
            fd = lambda: model.restore(task, zs, m, 12.0, "awgn", None)
            if task == "textr":
                fh = lambda: head.body.greedy(head.features(h, m, 1))
            else:
                fh = lambda: head(h, m, 1)
            r = next((r for r in rows if r["m"] == m), None)
            if r is None:
                r = {"m": m, "channel_uses": model.channel_uses(task, m),
                     "gflops": {"encoder": flops(fe) / 1e9, "decoder": flops(fd) / 1e9, "head": flops(fh) / 1e9}}
                rows.append(r)
            r[f"ms_{dev}"] = {"encoder": latency(fe, dev), "decoder": latency(fd, dev), "head": latency(fh, dev)}
            if dev == "cuda" or m in (1, G):
                log(f"  {key} m={m} {dev}: GFLOPs {r['gflops']}, ms {r[f'ms_{dev}']}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    torch.set_num_threads(os.cpu_count())
    return rows


@torch.no_grad()
def udeepsc_costs(task, log):
    out = {}
    for dev in ("cuda", "cpu"):
        if dev == "cpu":
            torch.set_num_threads(4)
        model, blob, test, kw, t = lib.load_baseline("U-DeepSC", task, dev)
        x, _ = first_item(test, task, dev, kw.get("num_answers"))
        tok = model.encode(x)
        rx = model.through_channel(tok, 12.0)
        fe = lambda: model.encode(x)
        fd = lambda: model.decode(rx)
        if "gflops" not in out:
            out["gflops"] = {"encoder": flops(fe) / 1e9, "decoder+head": flops(fd) / 1e9}
            out["channel_uses"] = model.channel_uses()
        out[f"ms_{dev}"] = {"encoder": latency(fe, dev), "decoder+head": latency(fd, dev)}
        del model
    torch.set_num_threads(os.cpu_count())
    log(f"  U-DeepSC {task}: {out}")
    return out


def main():
    log = lib.Log(os.path.join(lib.RES, "E1.7_compute", "run.log"))
    res = {"device_gpu": lib.gpu_name(), "cpu_threads": 4, "env": lib.environment(), "msl": {}, "udeepsc": {}}
    for k in TASKS:
        res["msl"][k] = msl_costs(k, log)
        if k in lib.BASE_CKPT["U-DeepSC"]:
            res["udeepsc"][k] = udeepsc_costs(k, log)
        lib.dump_json(res, os.path.join(lib.RES, "E1.7_compute", "raw_costs.json"))
    res["gpu_hours"] = log.hours()
    lib.dump_json(res, os.path.join(lib.RES, "E1.7_compute", "raw_costs.json"))
    log(f"done E1.7 raw costs, {log.hours():.3f} h")


if __name__ == "__main__":
    main()
