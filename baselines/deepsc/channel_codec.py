"""DeepSC's channel encoder and decoder, sizes from github.com/13274086/DeepSC"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelEncoder(nn.Module):
    def __init__(self, d_model, symbol_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 256), nn.ReLU(inplace=True),
            nn.Linear(256, symbol_dim),
        )

    def forward(self, x):
        return self.net(x)


class ChannelDecoder(nn.Module):
    def __init__(self, symbol_dim, d_model, hidden=512):
        super().__init__()
        self.linear1 = nn.Linear(symbol_dim, d_model)
        self.linear2 = nn.Linear(d_model, hidden)
        self.linear3 = nn.Linear(hidden, d_model)
        self.layernorm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x):
        x1 = F.relu(self.linear1(x))
        x2 = F.relu(self.linear2(x1))
        x3 = self.linear3(x2)
        return self.layernorm(x1 + x3)


def sinusoid_table(n_pos, dim):
    pos = torch.arange(n_pos).unsqueeze(1)
    i = torch.arange(dim).unsqueeze(0)
    angle = pos / torch.pow(10000, 2 * (i // 2) / dim)
    angle[:, 0::2] = torch.sin(angle[:, 0::2])
    angle[:, 1::2] = torch.cos(angle[:, 1::2])
    return angle.unsqueeze(0)
