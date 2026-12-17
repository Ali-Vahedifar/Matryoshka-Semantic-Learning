"""U-DeepSC with one model for six tasks, ported from the authors' code (github.com/zhang-guangyi/t-udeepsc)"""

import torch
import torch.nn as nn

from fiveg.models.udeepsc_blocks import (BERT, Block, Decoder, awgn, power_norm_batchwise,
                                         sinusoid_table)

TASKS = ("imgc", "imgr", "textc", "textr", "vqa", "msa")
SYMBOLS = {"imgc": {"img": 16}, "imgr": {"img": 16}, "textc": {"txt": 4}, "textr": {"txt": 24},
           "vqa": {"img": 16, "txt": 6}, "msa": {"img": 16, "txt": 6, "spe": 16}}
QUERIES = {"imgc": 25, "textc": 25, "vqa": 25, "msa": 25}


class SharedViT(nn.Module):
    """One ViT for all visual inputs, with its own tokens per task"""

    def __init__(self, dim=384, depth=6, heads=6):
        super().__init__()
        self.embed = nn.ModuleDict({
            "imgr": nn.Conv2d(3, dim, 4, 4),
            "imgc": nn.Conv2d(3, dim, 32, 32),
            "vqa": nn.Conv2d(3, dim, 16, 16),
            "msa": nn.Linear(35, dim),
        })
        self.register_buffer("pos_imgr", sinusoid_table(65, dim))
        self.register_buffer("pos_imgc", sinusoid_table(50, dim))
        self.register_buffer("pos_vqa", sinusoid_table(37, dim))
        self.cls = nn.ParameterDict({k: nn.Parameter(torch.zeros(1, 1, dim)) for k in self.embed})
        self.task = nn.ParameterDict({k: nn.Parameter(torch.zeros(1, 1, dim)) for k in self.embed})
        self.blocks = nn.ModuleList(Block(dim, heads, 4., True) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        for k in self.embed:
            nn.init.trunc_normal_(self.cls[k], std=.02)
            nn.init.trunc_normal_(self.task[k], std=.02)

    def forward(self, x, task):
        e = self.embed[task]
        x = e(x) if task == "msa" else e(x).flatten(2).transpose(1, 2)
        b = x.size(0)
        x = torch.cat((self.cls[task].expand(b, -1, -1), x), 1)
        if task != "msa":
            x = x + getattr(self, f"pos_{task}")
        x = torch.cat((x, self.task[task].expand(b, -1, -1)), 1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)  # [CLS, units..., TASK]


class SPT(nn.Module):
    """model_util.SPTEncoder: 74-d speech frames, CLS + frames + task token"""

    def __init__(self, dim=128, depth=4, heads=6):
        super().__init__()
        self.embed = nn.Linear(74, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.task = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, 4., True) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.trunc_normal_(self.cls, std=.02)
        nn.init.trunc_normal_(self.task, std=.02)

    def forward(self, x):
        x = self.embed(x)
        b = x.size(0)
        x = torch.cat((self.cls.expand(b, -1, -1), x, self.task.expand(b, -1, -1)), 1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class UDeepSC(nn.Module):
    def __init__(self, num_answers, text_vocab, dec_dim=128):
        super().__init__()
        from transformers import BertModel
        self.img = SharedViT()
        self.txt = BertModel.from_pretrained(BERT, add_pooling_layer=False)
        self.spe = SPT()
        width = {"img": 384, "txt": 512, "spe": 128}
        self.to_ch = nn.ModuleDict({f"{t}_{s}": nn.Linear(width[s], n)
                                    for t, d in SYMBOLS.items() for s, n in d.items()})
        self.from_ch = nn.ModuleDict({f"{t}_{s}": nn.Linear(n, dec_dim)
                                      for t, d in SYMBOLS.items() for s, n in d.items()})
        self.query = nn.ModuleDict({t: nn.Embedding(n, dec_dim) for t, n in QUERIES.items()})
        self.head = nn.ModuleDict({"imgc": nn.Linear(dec_dim, 10), "imgr": nn.Linear(dec_dim, 48),
                                   "textc": nn.Linear(dec_dim, 2), "textr": nn.Linear(dec_dim, text_vocab),
                                   "vqa": nn.Linear(dec_dim, num_answers), "msa": nn.Linear(dec_dim, 1)})
        self.decoder = Decoder(2, dec_dim, 4, 4 * dec_dim)

    def units(self, task, x):
        if task in ("imgc", "imgr"):
            f = self.img(x, task)
            return {"img": f[:, :1] if task == "imgc" else f[:, 1:-1]}
        if task in ("textc", "textr"):
            ids, mask = x
            f = self.txt(input_ids=ids, attention_mask=mask)[0]
            return {"txt": f[:, :1] if task == "textc" else f[:, 1:-1]}
        if task == "vqa":
            img, ids, mask = x
            if img.dtype == torch.uint8:
                img = img.float().div_(255.0)
            return {"img": self.img(img, "vqa")[:, 0:3],
                    "txt": self.txt(input_ids=ids, attention_mask=mask)[0][:, 0:2]}
        if task == "msa":
            ids, mask, aud, vis = x
            return {"img": self.img(vis, "msa")[:, :1],
                    "txt": self.txt(input_ids=ids, attention_mask=mask)[0][:, :1],
                    "spe": self.spe(aud)[:, :1]}
        raise AssertionError(task)

    def transmit(self, task, x):
        """-> {stream: power-normalised symbols [B, n, s]} (noise-free)"""
        return {s: power_norm_batchwise(self.to_ch[f"{task}_{s}"](f)) for s, f in self.units(task, x).items()}

    def receive(self, task, rx):
        """rx {stream: [B, n, s]} -> task output (logits / patches / score)"""
        order = {"vqa": ("img", "txt"), "msa": ("img", "txt", "spe")}.get(task, tuple(rx))
        m = torch.cat([self.from_ch[f"{task}_{s}"](rx[s]) for s in order], 1)
        if task in ("imgr", "textr"):
            return self.head[task](self.decoder(m, m))
        q = self.query[task].weight.unsqueeze(0).expand(m.size(0), -1, -1)
        out = self.head[task](self.decoder(q, m).mean(1))
        return out.squeeze(-1) if task == "msa" else out

    def forward(self, task, x, snr_db):
        n_std = 10 ** (-snr_db / 20)
        return self.receive(task, {s: awgn(v, n_std) for s, v in self.transmit(task, x).items()})

    @staticmethod
    def patches_to_image(p):
        b = p.size(0)
        return p.view(b, 8, 8, 4, 4, 3).permute(0, 5, 1, 3, 2, 4).reshape(b, 3, 32, 32)
