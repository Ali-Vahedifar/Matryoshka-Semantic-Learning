"""PSNR, accuracy, BLEU, VQA and MOSEI scores."""

import math
from collections import Counter

import torch
import torch.nn.functional as F


def psnr(rec, target, max_val=1.0):
    """Mean per-image PSNR in dB"""
    mse = F.mse_loss(rec, target, reduction="none").flatten(1).mean(1)
    return (10.0 * torch.log10(max_val ** 2 / mse.clamp_min(1e-10))).mean()


def accuracy(logits, target):
    return (logits.argmax(dim=-1) == target).float().mean()


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hypotheses, references, max_n=4):
    """BLEU with brevity penalty and smoothing"""
    clipped = [0] * max_n
    totals = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for hyp, ref in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            h = _ngrams(hyp, n)
            r = _ngrams(ref, n)
            totals[n - 1] += max(len(hyp) - n + 1, 0)
            clipped[n - 1] += sum(min(c, r[g]) for g, c in h.items())

    precisions = []
    for n in range(max_n):
        if totals[n] == 0:
            precisions.append(0.0)
        elif clipped[n] == 0:
            precisions.append(1.0 / (2.0 * totals[n]))
        else:
            precisions.append(clipped[n] / totals[n])

    if min(precisions) <= 0:
        return 0.0

    log_mean = sum(math.log(p) for p in precisions) / max_n
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(hyp_len, 1))
    return bp * math.exp(log_mean)


def ids_to_tokens(ids, eos_id, pad_id):
    """Trim a decoded id sequence at the first <eos>, dropping padding"""
    out = []
    for i in ids:
        i = int(i)
        if i == eos_id:
            break
        if i != pad_id:
            out.append(i)
    return out


def vqa_accuracy(pred_idx, ans_idx, ans_cnt):
    """VQAv2 accuracy: min(matching annotators / 3, 1)"""
    hit = (ans_idx == pred_idx.view(-1, 1)).float()
    count = (hit * ans_cnt).sum(dim=1)
    return (count / 3.0).clamp(max=1.0).mean()


def vqa_soft_targets(ans_idx, ans_cnt, num_answers):
    """Soft scores min(count / 3, 1), [B, num_answers]"""
    b = ans_idx.size(0)
    scores = (ans_cnt / 3.0).clamp(max=1.0)

    # padded answers are -1: send them to a scratch column, not to answer 0
    valid = ans_idx >= 0
    idx = torch.where(valid, ans_idx, torch.full_like(ans_idx, num_answers))
    t = torch.zeros(b, num_answers + 1, device=ans_idx.device)
    t.scatter_(1, idx, scores * valid)
    return t[:, :num_answers]


def mosei_binary_accuracy(pred, target):
    """Sign accuracy, neutral samples left out"""
    keep = target != 0
    if keep.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    return ((pred[keep] > 0) == (target[keep] > 0)).float().mean()
