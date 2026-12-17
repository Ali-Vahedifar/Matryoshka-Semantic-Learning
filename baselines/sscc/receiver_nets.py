"""Encoders and heads of the SSCC receiver."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.text import END, PAD, START

D_OUT = 2048  # width of the vector between encoder and head
NUM_CLASSES = 10


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.short = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.short = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.short(x))


class ResNetTrunk(nn.Module):
    """CIFAR-stem ResNet"""

    def __init__(self, block, layers, widths):
        super().__init__()
        self.in_planes = widths[0]

        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )

        blocks = []
        for i, (w, n) in enumerate(zip(widths, layers)):
            stride = 1 if i == 0 else 2
            blocks.append(self._make_layer(block, w, n, stride))
        self.blocks = nn.Sequential(*blocks)

        self.out_dim = widths[-1] * block.expansion

    def _make_layer(self, block, planes, n, stride):
        strides = [stride] + [1] * (n - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)


TRUNKS = {"M": dict(block=Bottleneck, layers=[3, 4, 6, 3], widths=[64, 128, 256, 512])}


def _gn(c, groups=8):
    return nn.GroupNorm(math.gcd(groups, c), c)


class ConvDecoder(nn.Module):
    """d_c -> 3x32x32"""

    def __init__(self, d_c, base=None):
        super().__init__()
        base = base or max(64, min(256, d_c // 2))

        self.fc = nn.Linear(d_c, base * 4 * 4)
        self.base = base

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
        h = self.fc(z).view(-1, self.base, 4, 4)
        return torch.sigmoid(self.net(h))


class ClassifierHead(nn.Module):
    def __init__(self, d_c, num_classes=NUM_CLASSES, hidden=None):
        super().__init__()
        hidden = hidden or max(64, min(512, d_c // 2))
        self.net = nn.Sequential(
            nn.Linear(d_c, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, z):
        return self.net(z)


def sinusoid(n_pos, dim):
    pos = torch.arange(n_pos).unsqueeze(1).float()
    i = torch.arange(dim).unsqueeze(0).float()
    angle = pos / torch.pow(10000, 2 * torch.div(i, 2, rounding_mode="floor") / dim)
    angle[:, 0::2] = torch.sin(angle[:, 0::2])
    angle[:, 1::2] = torch.cos(angle[:, 1::2])
    return angle.unsqueeze(0)


class TransformerTextEncoder(nn.Module):
    def __init__(self, vocab_size, d_c, d_model=256, depth=4, heads=8,
                 max_len=32, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.register_buffer("pos", sinusoid(max_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, 4 * d_model, dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_c)

    def forward(self, ids):
        pad_mask = ids == PAD
        x = self.embed(ids) * math.sqrt(self.embed.embedding_dim)
        x = x + self.pos[:, : ids.size(1)].type_as(x)
        x = self.norm(self.blocks(x, src_key_padding_mask=pad_mask))

        keep = (~pad_mask).unsqueeze(-1).float()
        mean = (x * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        peak = x.masked_fill(pad_mask.unsqueeze(-1), -1e4).max(1).values
        return self.proj(torch.cat([mean, peak], dim=-1))


class TransformerTextDecoder(nn.Module):
    """Teacher-forced in training, greedy at test"""

    def __init__(self, vocab_size, d_c, d_model=256, depth=4, heads=8,
                 max_len=32, n_mem=8, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.n_mem = n_mem
        self.d_model = d_model

        self.to_mem = nn.Linear(d_c, n_mem * d_model)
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
        """tgt_in is the target shifted right (starts with <start>)"""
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


class ModalitySequenceEncoder(nn.Module):
    """One MOSEI modality: [B, 50, d_in] -> [B, d_model]"""

    def __init__(self, d_in, d_model=128, depth=2, heads=4, max_len=50,
                 dropout=0.1):
        super().__init__()
        self.norm_in = nn.LayerNorm(d_in)
        self.conv = nn.Conv1d(d_in, d_model, 3, padding=1)
        self.register_buffer("pos", sinusoid(max_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, 4 * d_model, dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.conv(self.norm_in(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.pos[:, : x.size(1)].type_as(x)
        return self.norm(self.blocks(x)).mean(dim=1)


class TriModalEncoder(nn.Module):
    def __init__(self, dims, d_c, d_model=128):
        super().__init__()
        d_t, d_a, d_v = dims
        self.text = ModalitySequenceEncoder(d_t, d_model)
        self.audio = ModalitySequenceEncoder(d_a, d_model)
        self.vision = ModalitySequenceEncoder(d_v, d_model)
        self.proj = nn.Sequential(
            nn.Linear(3 * d_model, d_c), nn.GELU(), nn.Linear(d_c, d_c))

    def forward(self, t, a, v):
        return self.proj(torch.cat(
            [self.text(t), self.audio(a), self.vision(v)], dim=-1))


class RegressionHead(nn.Module):
    def __init__(self, d_c, hidden=None):
        super().__init__()
        hidden = hidden or max(64, min(512, d_c // 2))
        self.net = nn.Sequential(
            nn.Linear(d_c, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


class VQAEncoder(nn.Module):
    def __init__(self, vocab_size, d_c, level, d_text=256, max_len=16,
                 img_size=96):
        super().__init__()
        self.image = ResNetTrunk(**TRUNKS[level])

        if img_size > 32:
            w0 = self.image.stem[0].out_channels
            self.image.stem[0] = nn.Conv2d(3, w0, 3, 2, 1, bias=False)

        self.text = TransformerTextEncoder(vocab_size, d_text, d_model=d_text,
                                           depth=4, max_len=max_len)
        self.fuse = nn.Sequential(
            nn.Linear(self.image.out_dim + d_text, d_c), nn.GELU(),
            nn.Linear(d_c, d_c))

    def forward(self, img, q):
        return self.fuse(torch.cat([self.image(img), self.text(q)], dim=-1))


def build_nets(task, level="M", vocab_size=None, num_answers=None,
               mosei_dims=None, num_classes=NUM_CLASSES, max_len=32):
    """-> (encoder, head) of one task"""
    assert level == "M", "one receiver size only (the argument is kept for old checkpoints)"
    d = D_OUT
    if task in ("imgc", "imgr"):
        trunk = ResNetTrunk(**TRUNKS[level])
    elif task in ("textc", "textr"):
        trunk = TransformerTextEncoder(vocab_size, d, max_len=max_len)
    elif task == "msa":
        trunk = TriModalEncoder(mosei_dims, d)
    elif task == "vqa":
        trunk = VQAEncoder(vocab_size, d, level)
    else:
        raise AssertionError(task)

    if task == "imgr":
        head = ConvDecoder(d)
    elif task == "textr":
        head = TransformerTextDecoder(vocab_size, d, max_len=max_len)
    elif task == "msa":
        head = RegressionHead(d)
    else:
        head = ClassifierHead(d, {"imgc": num_classes, "textc": 2, "vqa": num_answers}[task])
    return trunk, head
