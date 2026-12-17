"""U-DeepSC on the six tasks, one model per task.

Zhang et al., "A Unified Multi-Task Semantic Communication System for Multimodal Data," 2024.
github.com/zhang-guangyi/t-udeepsc
"""

import math

import torch
import torch.nn as nn
from einops import rearrange

from baselines.udeepsc.blocks import (DecoderBlock, EncoderBlock, awgn,
                                   power_norm_batchwise, sinusoid_table,
                                   snr_to_nstd)
from common.text import PAD

TASKS = ("imgc", "imgr", "textc", "textr", "msa", "vqa")

TOKENS = {"imgc": 1, "textc": 1, "msa": 3, "vqa": 2, "textr": 32, "imgr": 64}
NUM_SYMBOLS = 16


class ViTEncoder(nn.Module):
    """Patch size 4 for reconstruction, the whole image for classification"""

    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=384,
                 depth=4, heads=12, mlp_ratio=4.0):
        super().__init__()
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed",
                             sinusoid_table(self.num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [EncoderBlock(embed_dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.task_token, std=0.02)

    def forward(self, img):
        b = img.size(0)
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self.pos_embed.type_as(x)
        x = torch.cat((x, self.task_token.expand(b, -1, -1)), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, :1, :], x[:, 1:-1, :]  # (cls token, patch tokens)


class TextEncoder(nn.Module):
    """Word ids -> (cls token, per-word tokens)"""

    def __init__(self, vocab_size, embed_dim=384, depth=4, heads=12,
                 max_len=32, mlp_ratio=4.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", sinusoid_table(max_len + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [EncoderBlock(embed_dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, ids):
        b = ids.size(0)
        x = self.embed(ids) * math.sqrt(self.embed.embedding_dim)
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self.pos_embed[:, : x.size(1)].type_as(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, :1, :], x[:, 1:, :]


class SequenceEncoder(nn.Module):
    """A dense feature sequence (MOSEI audio / vision frames) -> (cls, tokens)"""

    def __init__(self, d_in, embed_dim=384, depth=2, heads=12, max_len=50,
                 mlp_ratio=4.0):
        super().__init__()
        self.norm_in = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", sinusoid_table(max_len + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [EncoderBlock(embed_dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        b = x.size(0)
        x = self.proj(self.norm_in(x))
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self.pos_embed[:, : x.size(1)].type_as(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, :1, :], x[:, 1:, :]


class UDeepSCTask(nn.Module):
    def __init__(self, task, vocab_size=None, num_answers=None, mosei_dims=None,
                 num_classes=10, embed_dim=384, enc_depth=4, enc_heads=12,
                 dec_dim=512, dec_depth=8, dec_heads=8, num_symbols=NUM_SYMBOLS,
                 img_size=32, max_len=32, mlp_ratio=4.0):
        super().__init__()
        assert task in TASKS, task
        self.task = task
        self.num_symbols = num_symbols
        self.n_tokens = TOKENS[task]

        if task == "imgr":
            self.img_enc = ViTEncoder(img_size, 4, 3, embed_dim, enc_depth,
                                      enc_heads, mlp_ratio)
            self.patch_size, self.grid = 4, img_size // 4
        elif task == "imgc":
            self.img_enc = ViTEncoder(img_size, img_size, 3, embed_dim,
                                      enc_depth, enc_heads, mlp_ratio)
        elif task == "vqa":
            self.img_enc = ViTEncoder(96, 16, 3, embed_dim, enc_depth,
                                      enc_heads, mlp_ratio)
            self.txt_enc = TextEncoder(vocab_size, embed_dim, enc_depth,
                                       enc_heads, max_len, mlp_ratio)
        elif task in ("textc", "textr"):
            self.txt_enc = TextEncoder(vocab_size, embed_dim, enc_depth,
                                       enc_heads, max_len, mlp_ratio)
        elif task == "msa":
            d_t, d_a, d_v = mosei_dims
            self.txt_enc = SequenceEncoder(d_t, embed_dim, 2, enc_heads, 50,
                                           mlp_ratio)
            self.aud_enc = SequenceEncoder(d_a, embed_dim, 2, enc_heads, 50,
                                           mlp_ratio)
            self.vis_enc = SequenceEncoder(d_v, embed_dim, 2, enc_heads, 50,
                                           mlp_ratio)

        self.to_channel = nn.Linear(embed_dim, num_symbols)
        self.from_channel = nn.Linear(num_symbols, dec_dim)

        self.dec_blocks = nn.ModuleList(
            [DecoderBlock(dec_dim, dec_heads, mlp_ratio) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)

        if task == "imgr":
            self.head = nn.Linear(dec_dim, 3 * 4 * 4)
        elif task == "textr":
            self.head = nn.Linear(dec_dim, vocab_size)
        elif task == "imgc":
            self.head = nn.Linear(dec_dim, num_classes)
        elif task == "textc":
            self.head = nn.Linear(dec_dim, 2)
        elif task == "msa":
            self.head = nn.Linear(dec_dim, 1)
        elif task == "vqa":
            self.head = nn.Linear(dec_dim, num_answers)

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

    def encode(self, batch):
        """-> [B, n_tokens, embed_dim], the tokens that go on the channel"""
        if self.task == "imgr":
            _, patches = self.img_enc(batch)
            return patches
        if self.task == "imgc":
            # send the patch token: with the cls token the classifier never leaves ln(10)
            _, patches = self.img_enc(batch)
            return patches
        if self.task == "textc":
            cls, _ = self.txt_enc(batch)
            return cls
        if self.task == "textr":
            _, words = self.txt_enc(batch)
            return words
        if self.task == "msa":
            t, a, v = batch
            return torch.cat([self.txt_enc(t)[0], self.aud_enc(a)[0],
                              self.vis_enc(v)[0]], dim=1)
        if self.task == "vqa":
            img, q = batch
            return torch.cat([self.img_enc(img)[0], self.txt_enc(q)[0]], dim=1)
        raise AssertionError(self.task)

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
        out = self.head(x)

        if self.task == "imgr":
            return rearrange(out, "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
                             h=self.grid, w=self.grid, p1=self.patch_size,
                             p2=self.patch_size, c=3)
        if self.task == "textr":
            return out  # [B, L, vocab]
        if self.task == "msa":
            return out.mean(dim=1).squeeze(-1)
        return out.mean(dim=1)

    def forward(self, batch, snr_db):
        return self.decode(self.through_channel(self.encode(batch), snr_db))

    def channel_uses(self):
        return self.n_tokens * self.num_symbols // 2
