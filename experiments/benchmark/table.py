"""Benchmark table at -4 and 12 dB.

    python -m experiments.benchmark.table
"""

import json
import os
import statistics as st

from common import protocol

TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")
LABEL = {"textc": "Text Cls.", "msa": "Video Sent.", "imgc": "Image Cls.",
         "textr": "Text Rec.", "imgr": "Image Rec.", "vqa": "VQA"}
PERCENT = {"textc", "msa", "imgc", "vqa"}
MSL = "MSL (ours)"
RUNS = {
    "SSCC": {t: f"runs/sscc/sscc_{t}.json" for t in TASKS},
    "DeepSC": {"textr": "runs/deepsc/deepsc_textr"},
    "MU-SC": {"vqa": "runs/musc/musc_vqa"},
    "VQ-VAE-SC": {"imgc": "runs/vqvae/vqvae_imgc", "imgr": "runs/vqvae/vqvae_imgr"},
    "U-DeepSC": {t: f"runs/udeepsc/udeepsc_{t}" for t in TASKS},
    MSL: {t: f"runs/msl/msl_{t}" for t in TASKS},
}
OUT = "results/benchmark"
MAX_SEEDS = 10
IQR_FENCE = 3.0  # below Q1 - 3 IQR = failed seed


def curve(path, task):
    """-> ([snr], [score], epoch) at the best high-SNR epoch, full message"""
    path = os.path.join(path, "history.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        evals = [h for h in json.load(f)["history"] if "eval" in h]
    if not evals:
        return None

    def at(h, snr):
        e = h["eval"].get(task, h["eval"])[str(float(snr))]
        return e[str(max(int(k) for k in e))] if isinstance(e, dict) else e

    best = max(evals, key=lambda h: at(h, protocol.SNR_HIGH))
    snrs = sorted(float(k) for k in best["eval"].get(task, best["eval"]))
    return snrs, [at(best, s) for s in snrs], best["epoch"] + 1


def sscc_curve(path):
    """-> ([snr], [score], channel uses) at the cheapest budget with the best high-SNR score"""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        res = json.load(f)["results"]
    ok = [(int(b), e["per_snr"]) for b, e in res.items() if e["feasible_fraction"] > 0]
    if not ok:
        return None
    hi = str(float(protocol.SNR_HIGH))
    top = max(p[hi] for _, p in ok)
    budget, per = min((b, p) for b, p in ok if p[hi] >= top - 1e-9)
    snrs = sorted(float(k) for k in per)
    return snrs, [per[str(s)] for s in snrs], budget


def seeds(method, path):
    if method == "SSCC":
        base, name = os.path.split(path)
        cand = [path] + [os.path.join(f"{base}_s{n}", name) for n in range(1, MAX_SEEDS)]
    else:
        cand = [path] + [f"{path}_s{n}" for n in range(1, MAX_SEEDS)]
    return [p for p in cand if os.path.exists(p)]


def curves(method, task):
    """One curve per finished seed: [(snrs, scores, epoch or budget, path)]"""
    out = []
    for p in seeds(method, RUNS[method][task]):
        finished = method == "SSCC" or os.path.exists(os.path.join(p, "metrics.json"))
        c = (sscc_curve(p) if method == "SSCC" else curve(p, task)) if finished else None
        if c:
            out.append((*c, p))
    return out


def diverged(highs):
    if len(highs) < 4:
        return [False] * len(highs)
    q = st.quantiles(highs, n=4, method="inclusive")
    return [h < q[0] - IQR_FENCE * (q[2] - q[0]) for h in highs]


def agg(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else None)


def gather(method, task):
    cs = curves(method, task)
    if not cs:
        return None
    lows = [c[1][c[0].index(protocol.SNR_LOW)] for c in cs]
    highs = [c[1][c[0].index(protocol.SNR_HIGH)] for c in cs]
    bad = diverged(highs)
    r = {"low": agg(lows)[0], "low_sd": agg(lows)[1], "high": agg(highs)[0], "high_sd": agg(highs)[1],
         "n": len(cs), "n_diverged": sum(bad), "diverged": [h for h, b in zip(highs, bad) if b]}
    if any(bad):
        for k, v in (("ok_low", lows), ("ok_high", highs)):
            r[k], r[k + "_sd"] = agg([x for x, b in zip(v, bad) if not b])
    if method == "SSCC":
        r["channel_uses"] = cs[0][2]
    else:
        r["epoch"] = cs[0][2]
        with open(os.path.join(cs[0][3], "metrics.json")) as f:
            m = json.load(f)
        lv = m["cost_per_level"][task] if method == MSL else None
        r["channel_uses"] = lv[str(max(int(k) for k in lv))]["channel_uses"] if lv else m["channel_uses"]
        r["gpu_hours"] = m.get("gpu_hours")
    return r


def fmt(v, task):
    return f"{v * 100:.1f}" if task in PERCENT else f"{v:.3f}" if task == "textr" else f"{v:.2f}"


def cell(r, task, pm="±"):
    if not r:
        return "--"

    def one(k):
        sd = r.get(k + "_sd")
        return fmt(r[k], task) + (f"{pm}{fmt(sd, task)}" if sd is not None else "")
    s = f"{one('low')} / {one('high')}"
    if r["n_diverged"]:
        s += f" ({one('ok_low')} / {one('ok_high')} without {r['n_diverged']} of {r['n']} failed seeds)"
    return s


def rows(table, value, outside):
    return [[m] + [value(table[m].get(t), t) if t in RUNS[m] else outside for t in TASKS] for m in RUNS]


def uses(r, _):
    return f"{r['channel_uses']:,}" if r else "--"


def markdown(table):
    head = ["| Method | " + " | ".join(LABEL[t] for t in TASKS) + " |", "|---|" + "---|" * len(TASKS)]
    lines = ["Accuracy (%), BLEU (text rec.), PSNR in dB (image rec.); -4 dB / 12 dB, mean ± std over seeds.", ""]
    lines += head + ["| " + " | ".join(r) + " |" for r in rows(table, cell, "n/a")]
    lines += ["", "Channel uses per message (MSL: the full message).", ""]
    lines += head + ["| " + " | ".join(r) + " |" for r in rows(table, uses, "n/a")]
    return "\n".join(lines) + "\n"


def latex(table):
    lines = [" & ".join(r) + r" \\" for r in rows(table, lambda r, t: cell(r, t, r"$\pm$"), "--")]
    cu = [" & ".join(r) + r" \\" for r in rows(table, uses, "--")]
    head = [r"\begin{tabular}{l" + "c" * len(TASKS) + "}", r"\toprule",
            "Method & " + " & ".join(LABEL[t] for t in TASKS) + r" \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(["% -4 dB / 12 dB"] + head + lines + tail + ["", "% channel uses"] + head + cu + tail) + "\n"


def main():
    table = {m: {t: gather(m, t) for t in RUNS[m]} for m in RUNS}
    os.makedirs(OUT, exist_ok=True)
    for name, text in (("final_table.json", json.dumps(table, indent=1)), ("table.md", markdown(table)),
                       ("table.tex", latex(table))):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(text)
    print(markdown(table))
    print(f"wrote {OUT}/{{final_table.json,table.md,table.tex}}")


if __name__ == "__main__":
    main()
