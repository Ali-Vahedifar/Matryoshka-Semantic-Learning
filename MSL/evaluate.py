"""Scores at every level m, for a given channel."""

import torch
import torch.nn.functional as F

from common.tasks import bleu_from_ids, score_batch, split_batch
from common.text import PAD
from MSL.nested import erasure_pattern
from MSL.objective import draw_input_masks


def _seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, task, loader, device, snr_list, channel="awgn",
             erase_p=0.0, input_mask=0.0, levels=None, num_answers=None,
             bleu_batches=None, eval_batches=None, seed=1234, cfg=None):
    model.eval()
    levels = list(range(model.G + 1)) if levels is None else levels
    out = {}
    for snr in snr_list:
        _seed_all(seed)
        gen = torch.Generator().manual_seed(seed)
        acc = {m: 0.0 for m in levels}
        hyps, refs, n = {m: [] for m in levels}, [], 0
        for bi, batch in enumerate(loader):
            if eval_batches is not None and bi >= eval_batches:
                break
            if task == "textr" and bleu_batches is not None and bi >= bleu_batches:
                break
            x, target, aux, extra = split_batch(task, batch, device, num_answers)
            xs = model.inputs(task, x)
            b = xs[0].size(0)
            drops = None
            if input_mask > 0:
                rows = torch.ones(b, dtype=torch.bool, device=device)
                drops = draw_input_masks(model, task, xs, cfg, ratio=input_mask,
                                         rows=rows)
            zs = model.encode(task, xs, drops)
            keep = {k: erasure_pattern(b, model.G, erase_p, device, gen)
                    for k in model.keys(task)}
            for m in levels:
                if task == "textr":
                    hyps[m].extend(model.level_output(
                        task, zs, m, snr, channel, keep, generate=True))
                else:
                    o = model.level_output(task, zs, m, snr, channel, keep, aux)
                    acc[m] += score_batch(o, target, task, extra) * b
            if task == "textr":
                refs.extend(extra[:, 1:])
            n += b
        if task == "textr":
            out[snr] = {m: bleu_from_ids(hyps[m], refs) for m in levels}
        else:
            out[snr] = {m: acc[m] / max(n, 1) for m in levels}
    model.train()
    return out


def _sample_loss(out, target, task):
    if task == "imgr":
        return F.mse_loss(out, target, reduction="none").flatten(1).mean(1)
    if task in ("imgc", "textc"):
        return F.cross_entropy(out, target, reduction="none")
    if task == "textr":
        ce = F.cross_entropy(out.transpose(1, 2), target, ignore_index=PAD,
                             reduction="none")
        return ce.sum(1) / (target != PAD).sum(1).clamp_min(1)
    if task == "msa":
        return (out - target).abs()
    if task == "vqa":
        return F.binary_cross_entropy_with_logits(
            out, target, reduction="none").sum(1)
    raise AssertionError(task)


def _sample_correct(out, target, task, extra):
    """Task-correctness indicator, used by the AoII simulator"""
    if task in ("imgc", "textc"):
        return out.argmax(-1) == target
    if task == "msa":
        return (out > 0) == (target > 0)
    if task == "vqa":
        pred = out.argmax(-1)
        hit = (extra[0] == pred.view(-1, 1)).float() * extra[1]
        return hit.sum(1) >= 3
    raise AssertionError(task)


@torch.no_grad()
def per_sample_losses(model, task, loader, device, snr_db, channel="awgn",
                      erase_p=0.0, num_answers=None, max_batches=None,
                      seed=1234):
    """Loss of every sample at every level, [N, G+1]"""
    model.eval()
    _seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x, target, aux, extra = split_batch(task, batch, device, num_answers)
        xs = model.inputs(task, x)
        zs = model.encode(task, xs)
        keep = {k: erasure_pattern(xs[0].size(0), model.G, erase_p, device, gen)
                for k in model.keys(task)}
        rows.append(torch.stack(
            [_sample_loss(model.level_output(task, zs, m, snr_db, channel,
                                             keep, aux), target, task)
             for m in range(model.G + 1)], 1).cpu())
    model.train()
    return torch.cat(rows)
