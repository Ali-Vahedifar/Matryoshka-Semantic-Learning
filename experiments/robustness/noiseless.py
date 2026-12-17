"""Reconstruction without channel noise (200 dB).

    python -m experiments.robustness.noiseless
"""

import os

import torch

from common.tasks import bleu_from_ids, score_batch
from experiments.robustness import evaluate as ev
from experiments.robustness import lib

SNR = 200.0
PAIRS = [("MSL", "imgr"), ("U-DeepSC", "imgr"), ("VQ-VAE-SC", "imgr"), ("MSL", "textr")]
PIXELS = 32 * 32 * 3


@torch.no_grad()
def one(method, task, dev, log):
    A = ev.MSLAdapter(task, dev) if method == "MSL" else ev.BaselineAdapter(method, task, dev)
    A.model.eval()
    levels = [m for m in A.levels if m > 0]
    c = {"kind": "awgn", "snr": SNR, "channel": "awgn", "pattern": None, "p": 0.0}
    acc, hyps, refs = {}, {}, []
    for bi, batch in enumerate(A.test):
        if task == "textr" and bi >= 7:
            break
        x, target, extra = A.begin(batch)
        b = A.b
        if task == "textr":
            refs.extend(extra[:, 1:].cpu())
        for d in range(lib.DRAWS):
            for m in levels:
                o, _ = A.run(c, m, None)
                if task == "textr":
                    hy = [h.cpu() for h in o] if method == "MSL" else list(o.argmax(-1)[:, 1:].cpu())
                    hyps.setdefault((m, d), []).extend(hy)
                    continue
                s = acc.setdefault((m, d), [0.0, 0])
                s[0] += score_batch(o, target, task, extra) * b
                s[1] += b
    out = {}
    for m in levels:
        if task == "textr":
            v = [bleu_from_ids(hyps[(m, d)], refs) for d in range(lib.DRAWS)]
        else:
            v = [acc[(m, d)][0] / acc[(m, d)][1] for d in range(lib.DRAWS)]
        mean, sd = lib.mean_sd(v)
        cu = A.cu(m)
        out[str(m)] = {"mean": mean, "sd": sd, "draws": v, "channel_uses": cu}
        if task == "imgr":
            out[str(m)]["channel_uses_per_pixel"] = cu / PIXELS
        log(f"  {method} {task} m={m}: {mean:.4f} (cu {cu})")
    return {"checkpoint": A.ckpt, "levels": out, "n_items": len(refs) if task == "textr" else None}


def main():
    out = os.path.join(lib.RES, "T5.0_noiseless")
    os.makedirs(out, exist_ok=True)
    log = lib.Log(os.path.join(out, "run.log"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1234)
    lib.dump_yaml({"experiment": "T5.0", "snr_db": SNR, "pairs": [list(p) for p in PAIRS], "draws": lib.DRAWS,
                   "selection": "benchmark checkpoints (best 12 dB epoch on the TEST split)",
                   "env": lib.environment()}, os.path.join(out, "config.yaml"))
    res = {"snr_db": SNR, "results": {}}
    for method, task in PAIRS:
        res["results"][f"{method}_{task}"] = one(method, task, dev, log)
        lib.dump_json(res, os.path.join(out, "metrics.json"))
    res["gpu_hours"] = log.hours()
    lib.dump_json(res, os.path.join(out, "metrics.json"))
    log(f"done T5.0, {log.hours():.3f} h")


if __name__ == "__main__":
    main()
