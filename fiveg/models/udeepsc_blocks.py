"""Building blocks of U-DeepSC, from the authors' code (github.com/zhang-guangyi/t-udeepsc)"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BERT = "prajjwal1/bert-small"


class Mlp(nn.Module):
    def __init__(self, dim, hidden, drop=0.):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        all_head_dim = head_dim * num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = self.v_bias = None
        self.proj = nn.Linear(all_head_dim, dim)

    def forward(self, x, key_padding=None):
        B, N, _ = x.shape
        bias = None
        if self.q_bias is not None:
            bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, bias).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        if key_padding is not None:
            attn = attn.masked_fill(key_padding[:, None, None, :], -1e4)
        x = (attn.softmax(-1) @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def sinusoid_table(n_position, d_hid):
    def angle(pos):
        return [pos / np.power(10000, 2 * (j // 2) / d_hid) for j in range(d_hid)]
    t = np.array([angle(p) for p in range(n_position)])
    t[:, 0::2], t[:, 1::2] = np.sin(t[:, 0::2]), np.cos(t[:, 1::2])
    return torch.FloatTensor(t).unsqueeze(0)


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class MHA(nn.Module):
    """trans_decoder.MultiHeadedAttention, including the DynamicViT `policy`"""

    def __init__(self, heads, d_model, dropout=0.1):
        super().__init__()
        self.d_k, self.h = d_model // heads, heads
        self.wq, self.wk, self.wv = (nn.Linear(d_model, d_model) for _ in range(3))
        self.dense = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, policy=None, eps=1e-6):
        B = q.size(0)
        q = self.wq(q).view(B, -1, self.h, self.d_k).transpose(1, 2)
        k = self.wk(k).view(B, -1, self.h, self.d_k).transpose(1, 2)
        v = self.wv(v).view(B, -1, self.h, self.d_k).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        if policy is None:
            p = scores.softmax(-1)
        else:
            n1, n2 = scores.size(2), scores.size(3)
            w = policy.reshape(B, 1, 1, n2).to(torch.float32)
            s = (scores - scores.max(-1, keepdim=True)[0]).to(torch.float32).exp() * w
            p = ((s + eps / n1) / (s.sum(-1, keepdim=True) + eps)).to(q.dtype)
        x = (p @ v).transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.dropout(self.dense(x))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, dff):
        super().__init__()
        self.self_mha, self.src_mha = MHA(heads, d_model), MHA(heads, d_model)
        self.w_1, self.w_2 = nn.Linear(d_model, dff), nn.Linear(dff, d_model)
        self.drop = nn.Dropout(0.1)
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d_model, eps=1e-6) for _ in range(3))

    def forward(self, x, memory, policy=None, self_policy=None):
        x = self.ln1(x + self.self_mha(x, x, x, self_policy))
        x = self.ln2(x + self.src_mha(x, memory, memory, policy))
        return self.ln3(x + self.drop(self.w_2(F.relu(self.w_1(x)))))


class Decoder(nn.Module):
    def __init__(self, depth, dim, heads, dff):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(dim, heads, dff) for _ in range(depth))

    def forward(self, x, memory, policy=None, self_policy=None):
        for layer in self.layers:
            x = layer(x, memory, policy, self_policy)
        return x


def power_norm_batchwise(signal, keep=None, power=1):
    b = signal.size(0)
    if keep is not None:
        signal = signal * keep
    x = signal.reshape(b, -1)
    n = (keep.expand_as(signal).reshape(b, -1).sum(1) if keep is not None
         else torch.full((b,), x.size(1), device=x.device, dtype=x.dtype)).clamp_min(2) / 2
    p = x.pow(2).sum(1) / n
    return (x * math.sqrt(power) / p.clamp_min(1e-12).sqrt()[:, None]).view_as(signal)


def awgn(x, n_std):
    return x + torch.randn_like(x) * n_std / math.sqrt(2)
