"""Restores the clean embedding prefix from the received segments."""

import torch
import torch.nn as nn

from MSL.nested import segment_widths


class SegmentRestorer(nn.Module):
    def __init__(self, D, G, d_model=128, depth=2, heads=4, dropout=0.0):
        super().__init__()
        self.widths = segment_widths(D, G)
        self.inp = nn.ModuleList(nn.Linear(d, d_model) for d in self.widths)
        self.out = nn.ModuleList(nn.Linear(d_model, d) for d in self.widths)
        for lin in self.out:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.level = nn.Parameter(torch.randn(G, d_model) * 0.02)
        self.erased = nn.Parameter(torch.randn(d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, 4 * d_model, dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth,
                                            enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, y, keep):
        m = keep.size(1)
        if m == 0:
            return y
        segs = torch.split(y, self.widths[:m], dim=1)
        tok = torch.stack([self.inp[j](s) for j, s in enumerate(segs)], 1)
        tok = torch.where(keep.unsqueeze(-1), tok, self.erased.to(tok.dtype))
        h = self.norm(self.blocks(tok + self.level[:m]))
        return torch.cat([s + self.out[j](h[:, j]) for j, s in enumerate(segs)], 1)


class ZeroFill(nn.Module):
    """--no-restorer ablation: the receiver uses the punctured prefix as is"""

    def forward(self, y, keep):
        return y
