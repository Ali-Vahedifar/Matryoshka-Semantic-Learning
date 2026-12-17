"""Decoders, the light convolutional block and the ResNet50 trunk."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.text import END, PAD, START


def sinusoid(n_pos, dim):
    pos = torch.arange(n_pos).unsqueeze(1).float()
    i = torch.arange(dim).unsqueeze(0).float()
    angle = pos / torch.pow(10000, 2 * torch.div(i, 2, rounding_mode="floor") / dim)
    angle[:, 0::2] = torch.sin(angle[:, 0::2])
    angle[:, 1::2] = torch.cos(angle[:, 1::2])
    return angle.unsqueeze(0)


def _gn(c, groups=8):
    return nn.GroupNorm(math.gcd(groups, c), c)


class ConvDecoder(nn.Module):
    """Vector -> 3 x S x S image"""

    def __init__(self, d_in, out_size=32, base=None):
        super().__init__()
        assert out_size % 8 == 0, out_size
        base = base or max(64, min(256, d_in // 2))
        self.base, self.s0 = base, out_size // 8
        self.fc = nn.Linear(d_in, base * self.s0 * self.s0)
        self.net = nn.Sequential(
            _gn(base), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base, base // 2, 4, 2, 1),
            _gn(base // 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base // 2, base // 4, 4, 2, 1),
            _gn(base // 4), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base // 4, base // 4, 4, 2, 1),
            _gn(base // 4), nn.ReLU(inplace=True),
            nn.Conv2d(base // 4, 3, 3, 1, 1),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self.base, self.s0, self.s0)
        return torch.sigmoid(self.net(h))


class TransformerTextDecoder(nn.Module):
    """Vector -> token sequence; teacher-forced in training, greedy at test"""

    def __init__(self, vocab_size, d_in, d_model=256, depth=4, heads=8,
                 max_len=32, n_mem=8, dropout=0.1):
        super().__init__()
        self.max_len, self.n_mem, self.d_model = max_len, n_mem, d_model
        self.to_mem = nn.Linear(d_in, n_mem * d_model)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.register_buffer("pos", sinusoid(max_len, d_model))
        layer = nn.TransformerDecoderLayer(
            d_model, heads, 4 * d_model, dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerDecoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def memory(self, z):
        return self.to_mem(z).view(z.size(0), self.n_mem, self.d_model)

    def forward(self, z, tgt_in):
        mem = self.memory(z)
        x = self.embed(tgt_in) * math.sqrt(self.d_model)
        x = x + self.pos[:, : tgt_in.size(1)].type_as(x)
        mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_in.size(1), device=tgt_in.device)
        x = self.blocks(x, mem, tgt_mask=mask,
                        tgt_key_padding_mask=(tgt_in == PAD))
        return self.head(self.norm(x))

    @torch.no_grad()
    def greedy(self, z, max_len=None):
        max_len = max_len or self.max_len
        mem = self.memory(z)
        b = z.size(0)
        out = torch.full((b, 1), START, dtype=torch.long, device=z.device)
        done = torch.zeros(b, dtype=torch.bool, device=z.device)
        for _ in range(max_len - 1):
            x = self.embed(out) * math.sqrt(self.d_model)
            x = x + self.pos[:, : out.size(1)].type_as(x)
            mask = nn.Transformer.generate_square_subsequent_mask(
                out.size(1), device=z.device)
            h = self.blocks(x, mem, tgt_mask=mask)
            nxt = self.head(self.norm(h))[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == END)
            if bool(done.all()):
                break
        return out[:, 1:]


class QueryDecoder(nn.Module):
    """Vector -> [B, L, d_out], non-autoregressive"""

    def __init__(self, d_in, length, d_out, d_model=256, depth=2, heads=8,
                 n_mem=8, dropout=0.1):
        super().__init__()
        self.n_mem, self.d_model = n_mem, d_model
        self.to_mem = nn.Linear(d_in, n_mem * d_model)
        self.queries = nn.Parameter(sinusoid(length, d_model).clone())
        layer = nn.TransformerDecoderLayer(
            d_model, heads, 4 * d_model, dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerDecoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, d_out)

    def forward(self, z):
        mem = self.to_mem(z).view(z.size(0), self.n_mem, self.d_model)
        q = self.queries.expand(z.size(0), -1, -1)
        return self.out(self.norm(self.blocks(q, mem)))


class InvertedResidual(nn.Module):
    """MobileNetV2 block"""

    def __init__(self, cin, cout, stride=1, expand=4):
        super().__init__()
        hid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.net = nn.Sequential(
            nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False),
            nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
            nn.Conv2d(hid, cout, 1, bias=False), nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        out = self.net(x)
        return x + out if self.use_res else out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.short = nn.Sequential()
        if stride != 1 or in_planes != planes * 4:
            self.short = nn.Sequential(
                nn.Conv2d(in_planes, planes * 4, 1, stride, bias=False),
                nn.BatchNorm2d(planes * 4))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.short(x))


class ResNet50Trunk(nn.Module):
    """CIFAR-stem ResNet50, 2048-d pooled output"""

    def __init__(self, widths=(64, 128, 256, 512), layers=(3, 4, 6, 3)):
        super().__init__()
        self.in_planes = widths[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        blocks = []
        for i, (w, n) in enumerate(zip(widths, layers)):
            strides = [1 if i == 0 else 2] + [1] * (n - 1)
            for s in strides:
                blocks.append(Bottleneck(self.in_planes, w, s))
                self.in_planes = w * 4
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = widths[-1] * 4

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
