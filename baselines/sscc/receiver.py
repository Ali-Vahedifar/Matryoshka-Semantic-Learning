"""Task networks at the SSCC receiver."""

import torch
import torch.nn as nn

from baselines.sscc.receiver_nets import build_nets


class CleanTask(nn.Module):
    """Encoder + head, no channel in between"""

    def __init__(self, task, level="M", **kw):
        super().__init__()
        self.task = task
        self.trunk, self.head = build_nets(task, level, **kw)
        self.AUTOREGRESSIVE = task == "textr"

    def encode(self, batch):
        if self.task in ("msa", "vqa"):
            return self.trunk(*batch)
        return self.trunk(batch)

    def forward(self, batch, snr_db=None, aux=None):
        """No channel here, so snr_db is ignored"""
        z = self.encode(batch)
        if self.task == "textr":
            return self.head(z, aux)
        return self.head(z)

    @torch.no_grad()
    def generate(self, batch, snr_db=None):
        return self.head.greedy(self.encode(batch))

    def channel_uses(self):
        return 0
