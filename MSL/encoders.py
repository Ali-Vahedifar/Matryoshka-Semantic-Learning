"""Semantic encoders. Each stage writes its own segments of the embedding."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.text import PAD, UNK
from MSL.blocks import InvertedResidual, ResNet50Trunk, sinusoid
from MSL.nested import prefix_width, segment_widths


def stage_schedule(G, S, first_exit):
    """1-based stage that emits each of the G segments"""
    assert 1 <= first_exit <= S
    span = S - first_exit + 1
    return [first_exit + ((j - 1) * span) // G for j in range(1, G + 1)]


class SegmentEmitter(nn.Module):
    def __init__(self, stage_dims, D, G, first_exit):
        super().__init__()
        self.G = G
        self.schedule = stage_schedule(G, len(stage_dims), first_exit)
        self.proj = nn.ModuleList(
            nn.Linear(sum(stage_dims[:s]), d)
            for s, d in zip(self.schedule, segment_widths(D, G)))

    def stages_needed(self, m):
        return 0 if m == 0 else self.schedule[m - 1]

    def forward(self, pooled, m):
        segs = [self.proj[j](torch.cat(pooled[: self.schedule[j]], 1))
                for j in range(m)]
        if not segs:
            return pooled[0].new_zeros(pooled[0].size(0), 0) if pooled else None
        return torch.cat(segs, 1)


def masked_pool(x, hide):
    """[B, L, C] -> [B, 2C] mean and max over the positions not in `hide`"""
    keep = (~hide).unsqueeze(-1).to(x.dtype)
    mean = (x * keep).sum(1) / keep.sum(1).clamp_min(1.0)
    peak = x.masked_fill(hide.unsqueeze(-1), -1e4).max(1).values
    return torch.cat([mean, peak], -1)


def prep_image(x):
    return F.avg_pool2d(x, 2) if x.size(-1) >= 64 else x


class LightImageEncoder(nn.Module):
    """Inverted-residual (depthwise-separable) CNN, 4 stages"""

    def __init__(self, D, G, width_mult=1.5, first_exit=3,
                 blocks=(2, 3, 4, 2)):
        super().__init__()
        w = [int(round(c * width_mult)) for c in (32, 64, 128, 256)]
        self.G = G
        self.stem = nn.Sequential(
            nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]),
            nn.ReLU6(inplace=True))
        stages, cin = [], w[0]
        for c, n, s in zip(w, blocks, (1, 2, 2, 2)):
            layers = []
            for i in range(n):
                layers.append(InvertedResidual(cin, c, s if i == 0 else 1))
                cin = c
            stages.append(nn.Sequential(*layers))
        self.stages = nn.ModuleList(stages)
        e = [2 * c for c in w]
        self.emit = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, ec, 1, bias=False), nn.BatchNorm2d(ec),
                          nn.ReLU6(inplace=True)) for c, ec in zip(w, e))
        self.norms = nn.ModuleList(nn.LayerNorm(ec) for ec in e)
        self.segments = SegmentEmitter(e, D, G, first_exit)

    def forward(self, x, drop=None, upto=None):
        """x is already prep_image'd; `drop` is a [B, 1, H, W] pixel mask"""
        upto = self.G if upto is None else upto
        if drop is not None:
            x = x * (1.0 - drop)
        need = self.segments.stages_needed(upto)
        if need == 0:
            return x.new_zeros(x.size(0), 0)
        h, pooled = self.stem(x), []
        for s in range(need):
            h = self.stages[s](h)
            pooled.append(self.norms[s](self.emit[s](h).mean((2, 3))))
        return self.segments(pooled, upto)


class ResNetImageEncoder(nn.Module):
    """ResNet50 option (--encoder resnet)"""

    def __init__(self, D, G):
        super().__init__()
        self.G = G
        self.trunk = ResNet50Trunk()
        self.proj = (nn.Identity() if D == self.trunk.out_dim
                     else nn.Linear(self.trunk.out_dim, D))
        self.D = D

    def forward(self, x, drop=None, upto=None):
        upto = self.G if upto is None else upto
        if drop is not None:
            x = x * (1.0 - drop)
        if upto == 0:
            return x.new_zeros(x.size(0), 0)
        return self.proj(self.trunk(x))[:, : prefix_width(self.D, self.G, upto)]


class StagedTextEncoder(nn.Module):
    """Pre-norm transformer, one stage per layer"""

    def __init__(self, vocabs, D, G, d_model=256, depth=4, heads=8,
                 max_len=32, first_exit=2, dropout=0.1):
        super().__init__()
        self.G, self.d_model = G, d_model
        self.embed = nn.ModuleDict(
            {k: nn.Embedding(n, d_model, padding_idx=PAD) for k, n in vocabs.items()})
        self.register_buffer("pos", sinusoid(max_len, d_model))
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                       batch_first=True, norm_first=True,
                                       activation="gelu")
            for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(depth))
        self.segments = SegmentEmitter([2 * d_model] * depth, D, G, first_exit)

    def forward(self, ids, vocab, drop=None, upto=None):
        upto = self.G if upto is None else upto
        hide = ids == PAD
        if drop is not None:
            hide = hide | drop
            ids = ids.masked_fill(drop, UNK)
        need = self.segments.stages_needed(upto)
        if need == 0:
            return self.pos.new_zeros(ids.size(0), 0)
        x = self.embed[vocab](ids) * math.sqrt(self.d_model)
        x = x + self.pos[:, : ids.size(1)].type_as(x)
        pooled = []
        for s in range(need):
            x = self.layers[s](x, src_key_padding_mask=hide)
            pooled.append(masked_pool(self.norms[s](x), hide))
        return self.segments(pooled, upto)


class StagedSequenceEncoder(nn.Module):
    """[B, 50, d_in] -> nested embedding"""

    def __init__(self, d_in, D, G, d_model=128, depth=2, heads=4, max_len=50,
                 first_exit=1, dropout=0.1):
        super().__init__()
        self.G = G
        self.norm_in = nn.LayerNorm(d_in)
        self.conv = nn.Conv1d(d_in, d_model, 3, padding=1)
        self.register_buffer("pos", sinusoid(max_len, d_model))
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                       batch_first=True, norm_first=True,
                                       activation="gelu")
            for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(depth))
        self.segments = SegmentEmitter([2 * d_model] * depth, D, G, first_exit)

    def forward(self, x, drop=None, upto=None):
        upto = self.G if upto is None else upto
        need = self.segments.stages_needed(upto)
        if need == 0:
            return x.new_zeros(x.size(0), 0)
        h = self.norm_in(x)
        hide = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        if drop is not None:
            # zero before the conv, or masked frames leak into their neighbours
            h = h.masked_fill(drop.unsqueeze(-1), 0.0)
            hide = drop
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + self.pos[:, : h.size(1)].type_as(h)
        pooled = []
        for s in range(need):
            h = self.layers[s](h, src_key_padding_mask=hide)
            pooled.append(masked_pool(self.norms[s](h), hide))
        return self.segments(pooled, upto)
