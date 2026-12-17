"""Test items in the same order for every model."""

import torch

from common.tasks import split_batch


def _take(x, keep):
    return tuple(t[keep] for t in x) if isinstance(x, tuple) else x[keep]


def _len(x):
    return (x[0] if isinstance(x, tuple) else x).size(0)


def batches(task, loader, limit=None, num_answers=None):
    out, n = [], 0
    for batch in loader:
        x, target, _, extra = split_batch(task, batch, "cpu", num_answers)
        if task == "vqa":
            target = None
        if task == "msa":
            keep = target.reshape(-1) != 0
            x, target = _take(x, keep), target[keep]
        if limit is not None and n + _len(x) > limit:
            r = limit - n
            sl = torch.arange(r)
            x = _take(x, sl)
            target = None if target is None else target[:r]
            extra = None if extra is None else tuple(e[:r] for e in extra)
        out.append((x, target, extra))
        n += _len(x)
        if limit is not None and n >= limit:
            break
    return out


def to(x, device):
    if x is None:
        return None
    return tuple(t.to(device) for t in x) if isinstance(x, tuple) else x.to(device)
