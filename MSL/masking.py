"""Masking of input patches, words and frames (Sec. 4-B)."""

import torch
import torch.nn.functional as F

from common.text import PAD, START

PATCH = 4


def unit_mask(valid, ratio, rows):
    """[B, N] bool, True = masked"""
    b, n = valid.shape
    score = torch.rand(b, n, device=valid.device).masked_fill(~valid, 2.0)
    n_valid = valid.sum(1)
    k = torch.minimum((ratio * n_valid.float()).floor().long(),
                      (n_valid - 1).clamp_min(0))
    rank = score.argsort(1).argsort(1)
    return (rank < k.unsqueeze(1)) & rows.unsqueeze(1) & valid


def mask_image(x, ratio, rows):
    """-> pixel mask [B, 1, H, W] (1 = masked)"""
    b, _, h, w = x.shape
    gh, gw = h // PATCH, w // PATCH
    valid = torch.ones(b, gh * gw, dtype=torch.bool, device=x.device)
    m = unit_mask(valid, ratio, rows).view(b, 1, gh, gw).to(x.dtype)
    return m.repeat_interleave(PATCH, 2).repeat_interleave(PATCH, 3)


def mask_tokens(ids, ratio, rows):
    """-> [B, L] bool over real tokens; <start> is never masked"""
    valid = (ids != PAD) & (ids != START)
    return unit_mask(valid, ratio, rows)


def mask_frames(x, ratio, rows):
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    return unit_mask(valid, ratio, rows)


def rec_loss(kind, pred, source, drop):
    """eq"""
    if kind == "image":
        err = (pred - source).pow(2) * drop
        return err.sum() / (drop.sum() * source.size(1)).clamp_min(1.0)
    if kind == "tokens":
        if not bool(drop.any()):
            return pred.sum() * 0.0
        return F.cross_entropy(pred[drop], source[drop])
    if kind == "frames":
        if not bool(drop.any()):
            return pred.sum() * 0.0
        target = F.layer_norm(source, source.shape[-1:])
        return F.mse_loss(pred[drop], target[drop])
    raise AssertionError(kind)
