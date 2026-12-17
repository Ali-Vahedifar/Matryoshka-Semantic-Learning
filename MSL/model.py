"""The MSL model, for one task or several."""

import torch
import torch.nn as nn

from MSL.blocks import ConvDecoder, QueryDecoder, TransformerTextDecoder
from MSL.encoders import (LightImageEncoder, ResNetImageEncoder,
                          StagedSequenceEncoder, StagedTextEncoder, prep_image)
from MSL.nested import channel_uses, prefix_width, send_prefix
from MSL.restorer import SegmentRestorer, ZeroFill

TASK_MODS = {
    "imgc": (("img", "image", "img32"),),
    "imgr": (("img", "image", "img32"),),
    "textc": (("txt", "tokens", "sst2"),),
    "textr": (("txt", "tokens", "europarl"),),
    "msa": (("mosei_t", "frames", 0), ("mosei_a", "frames", 1),
            ("mosei_v", "frames", 2)),
    "vqa": (("img", "image", "img96"), ("txt", "tokens", "vqa")),
}

TASK_VOCAB = {"textc": "sst2", "textr": "europarl", "vqa": "vqa"}

DEFAULT_DIMS = {"img": 2048, "txt": 2048,
                "mosei_t": 512, "mosei_a": 512, "mosei_v": 512}


class LevelHeads(nn.Module):
    """One input map per level, shared body"""

    def __init__(self, in_dims, hidden, body):
        super().__init__()
        self.adapt = nn.ModuleList(
            [nn.Identity()] + [nn.Linear(d, hidden) for d in in_dims[1:]])
        self.prior = nn.Parameter(torch.zeros(hidden))
        self.body = body

    def features(self, x, m, batch):
        if m == 0:
            return self.prior.unsqueeze(0).repeat(batch, 1)
        return self.adapt[m](x)

    def forward(self, x, m, batch, *aux):
        return self.body(self.features(x, m, batch), *aux)


class Squeeze(nn.Module):
    def forward(self, x):
        return x.squeeze(-1)


class MSLModel(nn.Module):
    def __init__(self, tasks, G=7, dims=None, encoder="light", width_mult=1.5,
                 full_exit=False, restorer=True, masked_rec=True,
                 head_hidden=512, recon_hidden=None, rec_hidden=512,
                 vocab_sizes=None, max_lens=None, num_answers=None,
                 mosei_dims=None, num_classes=10):
        super().__init__()
        self.tasks, self.G = tuple(tasks), G
        mods = {k for t in tasks for k, _, _ in TASK_MODS[t]}
        self.dims = {k: (dims or {}).get(k, DEFAULT_DIMS[k]) for k in mods}
        vocab_sizes, max_lens = vocab_sizes or {}, max_lens or {}

        enc = {}
        if "img" in mods:
            enc["img"] = (ResNetImageEncoder(self.dims["img"], G)
                          if encoder == "resnet" else
                          LightImageEncoder(self.dims["img"], G, width_mult,
                                            first_exit=4 if full_exit else 3))
        if "txt" in mods:
            vocabs = {TASK_VOCAB[t]: vocab_sizes[TASK_VOCAB[t]]
                      for t in tasks if t in TASK_VOCAB}
            enc["txt"] = StagedTextEncoder(
                vocabs, self.dims["txt"], G, max_len=max(max_lens.values()),
                first_exit=4 if full_exit else 2)
        for idx, k in enumerate(("mosei_t", "mosei_a", "mosei_v")):
            if k in mods:
                enc[k] = StagedSequenceEncoder(mosei_dims[idx], self.dims[k], G,
                                               first_exit=2 if full_exit else 1)
        self.enc = nn.ModuleDict(enc)

        self.restorer = nn.ModuleDict(
            {k: SegmentRestorer(self.dims[k], G) if restorer else ZeroFill()
             for k in mods})

        heads = {}
        for t in tasks:
            keys = [k for k, _, _ in TASK_MODS[t]]
            in_dims = [sum(prefix_width(self.dims[k], G, m) for k in keys)
                       for m in range(G + 1)]
            full = in_dims[-1]
            if t == "imgc":
                body, h = self._cls(head_hidden, num_classes), head_hidden
            elif t == "textc":
                body, h = self._cls(head_hidden, 2), head_hidden
            elif t == "vqa":
                body, h = self._cls(head_hidden, num_answers), head_hidden
            elif t == "msa":
                body = nn.Sequential(nn.GELU(), nn.Linear(head_hidden, 1),
                                     Squeeze())
                h = head_hidden
            elif t == "imgr":
                h = recon_hidden or full
                body = ConvDecoder(h, 32)
            elif t == "textr":
                h = recon_hidden or full
                body = TransformerTextDecoder(vocab_sizes["europarl"], h,
                                              max_len=max_lens["europarl"])
            heads[t] = LevelHeads(in_dims, h, body)
        self.heads = nn.ModuleDict(heads)

        rec = {}
        if masked_rec:
            for t in tasks:
                for k, kind, var in TASK_MODS[t]:
                    name = self.rec_name(k, var)
                    if name in rec:
                        continue
                    in_dims = [prefix_width(self.dims[k], G, m)
                               for m in range(G + 1)]
                    if kind == "image":
                        body = ConvDecoder(rec_hidden, 48 if var == "img96" else 32)
                    elif kind == "tokens":
                        body = QueryDecoder(rec_hidden, max_lens[var],
                                            vocab_sizes[var], depth=2)
                    else:
                        body = QueryDecoder(rec_hidden, 50, mosei_dims[var],
                                            d_model=128, depth=1, heads=4)
                    rec[name] = LevelHeads(in_dims, rec_hidden, body)
        self.rec = nn.ModuleDict(rec)

    @staticmethod
    def _cls(hidden, n):
        return nn.Sequential(nn.GELU(), nn.Linear(hidden, n))

    @staticmethod
    def rec_name(key, var):
        return f"{key}_{var}"

    def keys(self, task):
        return [k for k, _, _ in TASK_MODS[task]]

    def dims_of(self, task):
        return [self.dims[k] for k in self.keys(task)]

    def channel_uses(self, task, m=None):
        return channel_uses(self.dims_of(task), self.G, self.G if m is None else m)

    @staticmethod
    def inputs(task, x):
        """Batch -> list of modality inputs"""
        if task in ("imgc", "imgr"):
            return [prep_image(x)]
        if task in ("textc", "textr"):
            return [x]
        if task == "msa":
            return list(x)
        if task == "vqa":
            return [prep_image(x[0]), x[1]]
        raise AssertionError(task)

    def encode(self, task, xs, drops=None, upto=None):
        zs = {}
        for i, (k, kind, var) in enumerate(TASK_MODS[task]):
            d = None if drops is None else drops[i]
            if kind == "tokens":
                zs[k] = self.enc[k](xs[i], var, drop=d, upto=upto)
            else:
                zs[k] = self.enc[k](xs[i], drop=d, upto=upto)
        return zs

    def restore(self, task, zs, m, snr_db, channel, keep):
        """-> (sent, restored) level-m prefixes per modality"""
        order = self.keys(task)
        sent, rx = send_prefix(zs, order, self.dims, self.G, m, snr_db, channel, keep)
        full = keep is None
        out = {}
        for k in order:
            kp = (torch.ones(rx[k].size(0), m, dtype=torch.bool,
                             device=rx[k].device) if full else keep[k][:, :m])
            out[k] = self.restorer[k](rx[k], kp)
        return sent, out

    def level_output(self, task, zs, m, snr_db, channel="awgn", keep=None,
                     aux=None, generate=False):
        b = next(iter(zs.values())).size(0)
        _, zhat = self.restore(task, zs, m, snr_db, channel, keep)
        h = torch.cat([zhat[k] for k in self.keys(task)], 1)
        head = self.heads[task]
        if task == "textr":
            if generate:
                return head.body.greedy(head.features(h, m, b))
            return head(h, m, b, aux)
        return head(h, m, b)

    def infer(self, task, xs, m, snr_db, channel="awgn", keep=None, aux=None):
        """Transmitter computes only the stages segments 1..m need"""
        zs = self.encode(task, xs, upto=m)
        return self.level_output(task, zs, m, snr_db, channel, keep, aux)
