"""SSCC under fading and erasures, computed from its threshold model.

    python -m experiments.robustness.sscc
"""

import glob
import json
import math
import os

import numpy as np
import torch

from experiments.robustness import lib

TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")


def sscc_files(task):
    fs = [f"runs/sscc/sscc_{task}.json"]
    fs += sorted(glob.glob(f"runs/sscc_s[0-9]/sscc_{task}.json"))
    return [f for f in fs if os.path.exists(f)]


def binom_cdf(n, k, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def main():
    from baselines.sscc.link import IMPLEMENTATION_GAP_DB, decoding_threshold_db, qpsk_capacity
    log = lib.Log(os.path.join(lib.RES, "raw", "SSCC", "run.log"))
    thr = decoding_threshold_db()
    thr_lin = 10 ** (thr / 10)
    c6 = qpsk_capacity(6.0 - IMPLEMENTATION_GAP_DB)
    kmax = math.floor(lib.BLOCKS * (1 - 1.0 / c6) + 1e-9)
    log(f"threshold {thr:+.3f} dB; C_qpsk(6 dB - gap) = {c6:.4f} bit/use; decodes with <= {kmax} of "
        f"{lib.BLOCKS} blocks erased")
    ft = json.load(open("results/benchmark/final_table.json"))["SSCC"]
    out = {}
    for task in TASKS:
        budget = str(ft[task]["channel_uses"])
        files = sscc_files(task)[: ft[task]["n"]]
        clean, floor = [], []
        for f in files:
            ps = json.load(open(f))["results"][budget]["per_snr"]
            clean.append(ps["12.0"])
            floor.append(ps["-4.0"])
            assert all(abs(ps[s] - ps["12.0"]) < 1e-9 for s in ps if float(s) >= thr), f
            assert all(abs(ps[s] - ps["-4.0"]) < 1e-9 for s in ps if float(s) < thr), f

        def score(P):
            v = [P * c + (1 - P) * fl for c, fl in zip(clean, floor)]
            m, sd = lib.mean_sd(v)
            return {"mean": m, "sd": sd, "draws": v, "p_deliver": P}

        conds = {}
        for s in lib.SNRS:
            conds[f"awgn|{s:g}"] = {"kind": "awgn", "snr": s, "levels": {"1": score(1.0 if s >= thr else 0.0)},
                                    "lost_fraction_mean": 0.0}
            P = math.exp(-thr_lin / 10 ** (s / 10))
            conds[f"rayleigh|{s:g}"] = {"kind": "rayleigh", "snr": s, "levels": {"1": score(P)},
                                        "lost_fraction_mean": 0.0}
        for e in lib.EPS:
            conds[f"erase|{e:g}"] = {"kind": "erase", "snr": 6.0, "p": e,
                                     "levels": {"1": score(binom_cdf(lib.BLOCKS, kmax, e))}, "lost_fraction_mean": e}
        for pat, k in (("burst", lib.BLOCKS // 2), ("tail", lib.BLOCKS // 2), ("first", 1)):
            conds[f"pattern|{pat}"] = {"kind": "pattern", "snr": 6.0, "pattern": pat,
                                       "levels": {"1": score(1.0 if k <= kmax else 0.0)},
                                       "lost_fraction_mean": k / lib.BLOCKS}
        out[task] = {"method": "SSCC", "task": task, "channel_uses": {"1": int(budget)}, "full_level": 1,
                     "seed_files": files, "n_seeds": len(files), "threshold_db": thr, "k_max": kmax,
                     "draws_are": "seeds (analytic expectation per seed; no channel sampling)",
                     "conditions": conds}
        log(f"{task}: budget {budget} cu, {len(files)} seeds, clean {lib.mean_sd(clean)[0]:.4f}, "
            f"floor {lib.mean_sd(floor)[0]:.4f}")

    from common.datasets import cifar10
    from baselines.sscc.evaluate import best_fitting, jpeg_profile
    from baselines.sscc.link import payload_bytes
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clf = lib.load_classifier(dev)
    _, test = cifar10(lib.DATA, 500, 0, augment=False)
    nbytes = payload_bytes(int(ft["imgr"]["channel_uses"]))
    sums = {"delivered": {}, "outage": {}}
    n, infeasible = 0, 0
    with torch.no_grad():
        for x, y in test:
            arrs = (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
            picked = [best_fitting(jpeg_profile(a), nbytes) for a in arrs]
            infeasible += sum(p is None for p in picked)
            dec = np.stack([p[1] if p is not None else np.full_like(arrs[0], 128) for p in picked])
            got = torch.from_numpy(dec).permute(0, 3, 1, 2).float().div(255.0).to(dev)
            grey = torch.full_like(got, 128 / 255.0)
            xd, yd = x.to(dev), y.to(dev)
            for name, rec in (("delivered", got), ("outage", grey)):
                for mn, v in (("psnr", lib.psnr_per_image(rec, xd)), ("ssim", lib.ssim(rec, xd)),
                              ("ms_ssim", lib.ms_ssim(rec, xd)), ("cls_acc", (clf(rec).argmax(-1) == yd).float())):
                    sums[name][mn] = sums[name].get(mn, 0.0) + float(v.sum())
            n += x.size(0)
    per = {k: {mn: v / n for mn, v in d.items()} for k, d in sums.items()}
    log(f"imgr JPEG at {nbytes} B over {n} images ({infeasible} infeasible): delivered {per['delivered']}, "
        f"outage {per['outage']}")
    for k, c in out["imgr"]["conditions"].items():
        if k in ("awgn|-4", "awgn|6", "awgn|12", "erase|0.5"):
            P = c["levels"]["1"]["p_deliver"]
            c["extra"] = {mn: {"mean": P * per["delivered"][mn] + (1 - P) * per["outage"][mn], "sd": None,
                               "p_deliver": P} for mn in per["delivered"]}
    out["imgr"]["e18_jpeg"] = {"payload_bytes": nbytes, "n_images": n, "infeasible": infeasible, **per}
    for task, r in out.items():
        r["gpu_hours"] = log.hours() / len(out)
        d = os.path.join(lib.RES, "raw", f"SSCC_{task}")
        os.makedirs(d, exist_ok=True)
        lib.dump_json(r, os.path.join(d, "metrics.json"))
        lib.dump_yaml({"experiment": "raw", "method": "SSCC", "task": task, "model": "threshold link of "
                       "baselines/sscc/link.py; per-seed clean/outage scores from runs/sscc*",
                       "seed_files": r["seed_files"], "threshold_db": thr, "k_max": kmax},
                      os.path.join(d, "config.yaml"))
    log(f"done SSCC, {log.hours():.3f} h")


if __name__ == "__main__":
    main()
