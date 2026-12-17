"""Per-item scores, higher is better."""

import torch

METRIC = {"imgc": "accuracy", "textc": "accuracy", "msa": "accuracy", "vqa": "accuracy",
          "imgr": "psnr"}
DELTAS = {"accuracy": (0.005, 0.01, 0.02), "psnr": (0.5, 1.0, 2.0)}
DEFAULT_DELTA = {"accuracy": 0.01, "psnr": 1.0}
UNIT = {"accuracy": "pp", "psnr": "dB"}


def metric_of(task):
    if task not in METRIC:
        raise ValueError(f"no 5G score for task {task!r}")
    return METRIC[task]


def score(task, out, target, extra=None):
    """-> [B] float score per sample"""
    if task == "msa":
        return ((out.reshape(-1) > 0) == (target.reshape(-1) > 0)).float()
    if task == "vqa":
        ans_idx, ans_cnt = extra
        hit = (ans_idx == out.argmax(-1).view(-1, 1)).float()
        return ((hit * ans_cnt).sum(1) / 3.0).clamp(max=1.0)
    if METRIC[task] == "accuracy":
        return (out.argmax(-1) == target).float()
    mse = (out - target).pow(2).flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def fmt_delta(d, metric):
    return f"{d * 100:g} pp" if metric == "accuracy" else f"{d:g} dB"


def table_score(T):
    """Score tensor of a table, whichever version wrote it"""
    return T["score"] if "score" in T else T["correct"]
