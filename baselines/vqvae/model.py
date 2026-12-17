"""Masked VQ-VAE that sends codebook indices over QPSK.

Hu et al., "Robust Semantic Communications with Masked VQ-VAE Enabled Codebook," IEEE TWC 2023.
"""

import math

import torch
import torch.nn as nn
from einops import rearrange

from baselines.sscc.link import link_delivers


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


def sinusoid_table(n_pos, dim):
    pos = torch.arange(n_pos).unsqueeze(1)
    i = torch.arange(dim).unsqueeze(0)
    ang = pos / torch.pow(10000, 2 * (i // 2) / dim)
    ang[:, 0::2] = torch.sin(ang[:, 0::2])
    ang[:, 1::2] = torch.cos(ang[:, 1::2])
    return ang.unsqueeze(0)


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes=256, dim=128, beta=0.25):
        super().__init__()
        self.num_codes = num_codes
        self.dim = dim
        self.beta = beta
        self.codebook = nn.Embedding(num_codes, dim)
        self.codebook.weight.data.uniform_(-1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z_e):
        flat = z_e.reshape(-1, self.dim)
        d = (flat.pow(2).sum(1, keepdim=True)
             - 2 * flat @ self.codebook.weight.t()
             + self.codebook.weight.pow(2).sum(1))
        idx = d.argmin(1).view(z_e.shape[:-1])  # (B, N)
        z_q = self.codebook(idx)  # (B, N, D)
        loss = ((z_q.detach() - z_e).pow(2).mean()
                + self.beta * (z_q - z_e.detach()).pow(2).mean())
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, idx, loss

    def lookup(self, idx):
        return self.codebook(idx)


def transmit_indices(idx, snr_db, nbits=8):
    """Send indices over QPSK and AWGN, hard decision"""
    B, N = idx.shape
    bit_pos = torch.arange(nbits, device=idx.device)
    bits = ((idx.unsqueeze(-1) >> bit_pos) & 1).float()  # (B,N,nbits) LSB first
    amp = math.sqrt(0.5)
    syms = bits * 2 - 1
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_std = math.sqrt(1.0 / (2.0 * snr_lin))
    rx = syms * amp + noise_std * torch.randn_like(syms)
    bits_hat = (rx > 0).long()
    return (bits_hat << bit_pos).sum(-1)  # (B,N)


class MaskedVQVAE(nn.Module):
    CHANNEL_USES = 256
    CHANNEL_USES_CODED = 512
    NBITS = 8

    def __init__(self, img_size=32, patch=4, in_chans=3, embed=256,
                 enc_depth=4, dec_depth=4, heads=8,
                 num_codes=256, code_dim=128, mask_ratio=0.5):
        super().__init__()
        self.patch = patch
        self.grid = img_size // patch
        self.num_patches = self.grid * self.grid
        self.patch_dim = in_chans * patch * patch
        self.mask_ratio = mask_ratio

        self.patch_embed = nn.Conv2d(in_chans, embed, patch, patch)
        self.register_buffer("pos", sinusoid_table(self.num_patches, embed))
        self.enc = nn.ModuleList([Block(embed, heads) for _ in range(enc_depth)])
        self.enc_norm = nn.LayerNorm(embed)
        self.to_code = nn.Linear(embed, code_dim)

        self.vq = VectorQuantizer(num_codes, code_dim)
        assert num_codes == 2 ** self.NBITS, "codebook size must be 2**NBITS"

        self.from_code = nn.Linear(code_dim, embed)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed))
        self.dec = nn.ModuleList([Block(embed, heads) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(embed)
        self.head = nn.Linear(embed, self.patch_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def encode(self, img):
        x = self.patch_embed(img).flatten(2).transpose(1, 2)  # (B,64,embed)
        x = x + self.pos.type_as(x)
        for blk in self.enc:
            x = blk(x)
        return self.to_code(self.enc_norm(x))  # (B,64,code_dim) = z_e

    def quantize(self, img):
        """img -> (z_q, idx, vq_loss)"""
        return self.vq(self.encode(img))

    def receive(self, idx, snr_db, coded=False):
        if not coded:
            return self.vq.lookup(transmit_indices(idx, snr_db, self.NBITS))
        return self.vq.lookup(idx) if link_delivers(snr_db) else None

    def outage_features(self, b, n, device):
        """What the decoder gets when the block is lost"""
        emb = self.mask_token.expand(b, n, -1).to(device)
        x = emb + self.pos.type_as(emb)
        for blk in self.dec:
            x = blk(x)
        return self.dec_norm(x)

    def decode_features(self, z_q):
        """Decoder trunk output, before the task's last layer"""
        x = self.from_code(z_q) + self.pos.type_as(z_q)
        for blk in self.dec:
            x = blk(x)
        return self.dec_norm(x)

    def decode(self, z_q):
        return torch.sigmoid(rearrange(
            self.head(self.decode_features(z_q)),
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=self.grid, w=self.grid, p1=self.patch, p2=self.patch, c=3))

    def forward(self, img, snr_db=None, mask=True, coded=False):
        """snr_db=None trains without a channel"""
        z_e = self.encode(img)
        z_q, idx, vq_loss = self.vq(z_e)

        if snr_db is not None:
            rx = self.receive(idx, snr_db, coded)
            if rx is None:
                feats = self.outage_features(idx.size(0), idx.size(1), idx.device)
                return torch.sigmoid(rearrange(
                    self.head(feats),
                    "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
                    h=self.grid, w=self.grid, p1=self.patch, p2=self.patch,
                    c=3)), vq_loss
            z_q = rx

        if mask and self.training and snr_db is None:
            b, n, _ = z_e.shape
            keep = torch.rand(b, n, device=z_e.device) > self.mask_ratio
            emb = self.from_code(z_q)
            emb = torch.where(keep.unsqueeze(-1), emb, self.mask_token.type_as(emb))
            x = emb + self.pos.type_as(emb)
            for blk in self.dec:
                x = blk(x)
            rec = torch.sigmoid(rearrange(
                self.head(self.dec_norm(x)),
                "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
                h=self.grid, w=self.grid, p1=self.patch, p2=self.patch, c=3))
            return rec, vq_loss

        return self.decode(z_q), vq_loss
