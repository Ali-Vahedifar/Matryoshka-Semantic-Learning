"""U-DeepSC for image reconstruction.

Zhang et al., "A Unified Multi-Task Semantic Communication System for Multimodal Data," 2024.
Channel and power normalisation are copied from github.com/zhang-guangyi/t-udeepsc
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def power_norm_batchwise(signal, power=1):
    batchsize, num_elements = signal.shape[0], len(signal[0].flatten())
    num_complex = num_elements // 2
    signal_shape = signal.shape
    signal = signal.view(batchsize, num_complex, 2)
    signal_power = torch.sum((signal[:, :, 0] ** 2 + signal[:, :, 1] ** 2), dim=-1) / num_complex
    signal = signal * math.sqrt(power) / torch.sqrt(signal_power.unsqueeze(-1).unsqueeze(-1))
    signal = signal.view(signal_shape)
    return signal


def awgn(tx, n_std):
    return tx + torch.normal(0.0, n_std / math.sqrt(2.0), size=tx.shape, device=tx.device)


def snr_to_nstd(snr_db):
    return 10.0 ** (-snr_db / 20.0)


class Mlp(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class EncoderBlock(nn.Module):
    """Pre-norm multi-head self-attention + MLP"""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio)

    def forward(self, x, memory):
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.norm2(x)
        x = x + self.cross_attn(h, memory, memory, need_weights=False)[0]
        x = x + self.mlp(self.norm3(x))
        return x


def sinusoid_table(n_pos, dim):
    pos = torch.arange(n_pos).unsqueeze(1)
    i = torch.arange(dim).unsqueeze(0)
    angle = pos / torch.pow(10000, 2 * (i // 2) / dim)
    angle[:, 0::2] = torch.sin(angle[:, 0::2])
    angle[:, 1::2] = torch.cos(angle[:, 1::2])
    return angle.unsqueeze(0)


class UDeepSCImage(nn.Module):
    CHANNEL_USES = 512

    def __init__(self, img_size=32, patch_size=4, in_chans=3,
                 embed_dim=384, enc_depth=4, enc_heads=12,
                 dec_dim=512, dec_depth=8, dec_heads=8,
                 num_symbols=16, mlp_ratio=4.0):
        super().__init__()
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid
        self.patch_dim = in_chans * patch_size * patch_size

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", sinusoid_table(self.num_patches + 1, embed_dim))
        self.enc_blocks = nn.ModuleList(
            [EncoderBlock(embed_dim, enc_heads, mlp_ratio) for _ in range(enc_depth)])
        self.enc_norm = nn.LayerNorm(embed_dim)

        self.to_channel = nn.Linear(embed_dim, num_symbols)
        self.from_channel = nn.Linear(num_symbols, dec_dim)

        self.dec_blocks = nn.ModuleList(
            [DecoderBlock(dec_dim, dec_heads, mlp_ratio) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, self.patch_dim)

        trunc = lambda t: nn.init.trunc_normal_(t, std=0.02)
        trunc(self.cls_token); trunc(self.task_token)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def encode(self, img):
        b = img.size(0)
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_embed.type_as(x)
        x = torch.cat((x, self.task_token.expand(b, -1, -1)), dim=1)
        for blk in self.enc_blocks:
            x = blk(x)
        x = self.enc_norm(x)
        return x[:, 1:-1, :]

    def through_channel(self, tokens, snr_db):
        x = self.to_channel(tokens)
        x = power_norm_batchwise(x)
        x = awgn(x, snr_to_nstd(snr_db))
        return self.from_channel(x)

    def decode(self, recv):
        x = recv
        for blk in self.dec_blocks:
            x = blk(x, recv)
        x = self.dec_norm(x)
        patches = self.head(x)
        img = rearrange(patches, "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
                        h=self.grid, w=self.grid, p1=self.patch_size,
                        p2=self.patch_size, c=3)
        return img

    def forward(self, img, snr_db):
        return self.decode(self.through_channel(self.encode(img), snr_db))
