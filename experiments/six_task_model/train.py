"""Six-task MSL with a ViT and a pretrained BERT-small.

    python -m experiments.six_task_model.train --epochs-phase1 100 --epochs-phase2 100 --steps-per-epoch 3005
"""

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.metrics import corpus_bleu, psnr, vqa_accuracy, vqa_soft_targets
from common.text import Vocab, tokenize
from MSL import masking
from MSL.blocks import QueryDecoder
from MSL.encoders import masked_pool
from MSL.model import LevelHeads
from MSL.nested import channel_uses, erasure_pattern, prefix_width, send_prefix
from MSL.restorer import SegmentRestorer
from fiveg.models.train_msl_image import TransformerImageDecoder
from experiments.six_task_model.data import CLS, SEP, splits

TASKS = ("imgc", "imgr", "textc", "textr", "msa", "vqa")
MODS = {"imgc": ("img",), "imgr": ("img",), "textc": ("txt",), "textr": ("txt",),
        "msa": ("txt", "aud", "vis"), "vqa": ("img", "txt")}
KIND = {"img": "image", "txt": "tokens", "aud": "frames", "vis": "frames"}
DIMS = {"img": 2048, "txt": 1024, "aud": 1024, "vis": 1024}
FRAME_DIMS = {"aud": 74, "vis": 35}
BERT = "prajjwal1/bert-small"
VOCAB = 30522
TEXT_LEN = 66
SCALE = {"imgr": 1 / 40.0}
SNR_TEST = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]


class ViTEncoder(nn.Module):
    def __init__(self, D, patch=4, dim=384, depth=6, heads=6, grid=8):
        super().__init__()
        self.patch, self.grid = patch, grid
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, grid * grid + 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.layers = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, D)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def pos_for(self, g):
        if g == self.grid:
            return self.pos[:, 1:]
        p = self.pos[:, 1:].reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        p = F.interpolate(p, size=(g, g), mode="bicubic", align_corners=False)
        return p.permute(0, 2, 3, 1).reshape(1, g * g, -1)

    def forward(self, x, drop=None):
        b = x.size(0)
        t = self.embed(x)
        g = t.size(-1)
        t = t.flatten(2).transpose(1, 2) + self.pos_for(g)
        t = torch.cat([self.cls.expand(b, -1, -1) + self.pos[:, :1], t], 1)
        hide = None
        if drop is not None:
            hp = drop[:, 0, ::self.patch, ::self.patch].flatten(1) > 0.5
            hide = torch.cat([hp.new_zeros(b, 1), hp], 1)
        t = self.layers(t, src_key_padding_mask=hide)
        return self.proj(self.norm(t[:, 0]))


class BertEncoder(nn.Module):
    """[CLS] and the mean over visible tokens"""

    def __init__(self, D, layers=4):
        super().__init__()
        from transformers import BertModel
        bert = BertModel.from_pretrained(BERT, add_pooling_layer=False)
        bert.encoder.layer = bert.encoder.layer[:layers]
        bert.config.num_hidden_layers = layers
        self.bert = bert
        self.proj = nn.Linear(2 * bert.config.hidden_size, D)

    def forward(self, x, drop=None):
        ids, mask = x
        att = mask.bool()
        if drop is not None:
            att = att & ~drop
        h = self.bert(input_ids=ids, attention_mask=att.long()).last_hidden_state
        keep = att.unsqueeze(-1).to(h.dtype)
        mean = (h * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        return self.proj(torch.cat([h[:, 0], mean], -1))


class FrameEncoder(nn.Module):
    def __init__(self, d_in, D, dim=256, depth=4, heads=4, length=50):
        super().__init__()
        self.inp = nn.Linear(d_in, dim)
        self.pos = nn.Parameter(torch.zeros(1, length, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.1, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.layers = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(2 * dim, D)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x, drop=None):
        h = self.inp(F.layer_norm(x, x.shape[-1:])) + self.pos[:, :x.size(1)]
        hide = drop if drop is not None else torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.norm(self.layers(h, src_key_padding_mask=hide if drop is not None else None))
        return self.proj(masked_pool(h, hide))


class TextDecoder(nn.Module):
    def __init__(self, d_in, dim=384, depth=4, heads=6, mem=16, length=TEXT_LEN):
        super().__init__()
        self.dim, self.mem = dim, mem
        self.memory = nn.Linear(d_in, mem * dim)
        self.emb = nn.Embedding(VOCAB, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, length, dim))
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, 0.1, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.layers = nn.TransformerDecoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, VOCAB)
        self.out.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        nn.init.zeros_(self.out.bias)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, z, inp):
        b, t = inp.shape
        m = self.memory(z).view(b, self.mem, self.dim)
        x = self.emb(inp) + self.pos[:, :t]
        causal = nn.Transformer.generate_square_subsequent_mask(t, device=inp.device)
        return self.out(self.norm(self.layers(x, m, tgt_mask=causal, tgt_is_causal=True)))

    @torch.no_grad()
    def greedy(self, z, steps=TEXT_LEN - 1):
        b = z.size(0)
        ids = torch.full((b, 1), CLS, dtype=torch.long, device=z.device)
        done = torch.zeros(b, dtype=torch.bool, device=z.device)
        for _ in range(steps):
            nxt = self.forward(z, ids)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, 0)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt == SEP
            if bool(done.all()):
                break
        return ids[:, 1:]


def _cls_body(n, hidden=512):
    return nn.Sequential(nn.GELU(), nn.Linear(hidden, n))


class UnifiedMSL(nn.Module):
    def __init__(self, G=8, num_answers=3129, head_hidden=512, recon_hidden=512, rec_hidden=512,
                 masked_rec=True):
        super().__init__()
        self.G, self.dims, self.tasks = G, dict(DIMS), TASKS
        self.enc = nn.ModuleDict({"img": ViTEncoder(DIMS["img"]), "txt": BertEncoder(DIMS["txt"]),
                                  "aud": FrameEncoder(FRAME_DIMS["aud"], DIMS["aud"]),
                                  "vis": FrameEncoder(FRAME_DIMS["vis"], DIMS["vis"])})
        self.restorer = nn.ModuleDict({k: SegmentRestorer(DIMS[k], G) for k in DIMS})

        def in_dims(keys):
            return [sum(prefix_width(DIMS[k], G, m) for k in keys) for m in range(G + 1)]

        heads = {}
        for t in TASKS:
            d = in_dims(MODS[t])
            if t == "imgr":
                heads[t] = LevelHeads(d, recon_hidden, TransformerImageDecoder(recon_hidden))
            elif t == "textr":
                heads[t] = LevelHeads(d, recon_hidden, TextDecoder(recon_hidden))
            else:
                n = {"imgc": 10, "textc": 2, "msa": 2, "vqa": num_answers}[t]
                heads[t] = LevelHeads(d, head_hidden, _cls_body(n, head_hidden))
        self.heads = nn.ModuleDict(heads)

        rec = {}
        if masked_rec:
            r = rec_hidden
            rec["img32"] = LevelHeads(in_dims(["img"]), r, TransformerImageDecoder(r, img=32))
            rec["img48"] = LevelHeads(in_dims(["img"]), r, TransformerImageDecoder(r, img=48))
            rec["txt"] = LevelHeads(in_dims(["txt"]), r, QueryDecoder(r, TEXT_LEN, VOCAB, d_model=384,
                                                                     depth=4, heads=6))
            for k in ("aud", "vis"):
                rec[k] = LevelHeads(in_dims([k]), r, QueryDecoder(r, 50, FRAME_DIMS[k], d_model=256,
                                                                 depth=2, heads=4))
        self.rec = nn.ModuleDict(rec)

    def keys(self, task):
        return list(MODS[task])

    def channel_uses(self, task, m=None):
        return channel_uses([DIMS[k] for k in MODS[task]], self.G, self.G if m is None else m)

    @staticmethod
    def inputs(task, xs):
        if task == "vqa":
            img = F.avg_pool2d(xs[0].float().div(255.0), 2)
            return [img, xs[1]]
        return list(xs)

    def encode(self, task, xs, drops=None):
        return {k: self.enc[k](xs[i], drop=None if drops is None else drops[i]).float()
                for i, k in enumerate(MODS[task])}

    def restore(self, task, zs, m, snr_db, channel="awgn", keep=None):
        order = self.keys(task)
        sent, rx = send_prefix(zs, order, self.dims, self.G, m, snr_db, channel, keep)
        out = {}
        for k in order:
            kp = (torch.ones(rx[k].size(0), m, dtype=torch.bool, device=rx[k].device)
                  if keep is None else keep[k][:, :m])
            out[k] = self.restorer[k](rx[k], kp)
        return sent, out

    def level_output(self, task, zs, m, snr_db, channel="awgn", keep=None, aux=None, generate=False):
        b = next(iter(zs.values())).size(0)
        _, zhat = self.restore(task, zs, m, snr_db, channel, keep)
        h = torch.cat([zhat[k] for k in self.keys(task)], 1)
        head = self.heads[task]
        if task == "textr":
            if generate:
                return head.body.greedy(head.features(h, m, b))
            return head(h, m, b, aux)
        return head(h, m, b)


def mask_bert(ids, ratio, rows):
    valid = (ids != 0) & (ids != CLS) & (ids != SEP)
    return masking.unit_mask(valid, ratio, rows)


def draw_masks(task, xs, cfg):
    b = xs[0].size(0) if torch.is_tensor(xs[0]) else xs[0][0].size(0)
    dev = xs[0].device if torch.is_tensor(xs[0]) else xs[0][0].device
    rows = torch.rand(b, device=dev) < cfg.mask_frac
    out = []
    for x, k in zip(xs, MODS[task]):
        if KIND[k] == "image":
            out.append(masking.mask_image(x, cfg.mask_img, rows))
        elif KIND[k] == "tokens":
            out.append(mask_bert(x[0], cfg.mask_txt, rows))
        else:
            out.append(masking.mask_frames(x, cfg.mask_seq, rows))
    return out


def task_loss(task, out, target, extra, num_answers):
    if task in ("imgc", "textc"):
        return F.cross_entropy(out.float(), target)
    if task == "msa":
        nz = target != 0
        if not bool(nz.any()):
            return out.sum() * 0.0
        return F.cross_entropy(out[nz].float(), (target[nz] > 0).long())
    if task == "imgr":
        return F.mse_loss(out.float(), target)
    if task == "textr":
        return F.cross_entropy(out.float().reshape(-1, VOCAB), target[:, 1:].reshape(-1), ignore_index=0)
    if task == "vqa":
        soft = vqa_soft_targets(extra[0], extra[1], num_answers)
        return F.binary_cross_entropy_with_logits(out.float(), soft, reduction="sum") / out.size(0)
    raise AssertionError(task)


def rec_key(k, x):
    if k == "img":
        return "img48" if x.size(-1) == 48 else "img32"
    return k


def unified_loss(model, task, xs, target, extra, cfg, snr_db, phase, num_answers):
    use_rec = phase == 2 and cfg.lambda_rec > 0
    drops = draw_masks(task, xs, cfg) if use_rec else None
    zs = model.encode(task, xs, drops)
    b, G = next(iter(zs.values())).size(0), model.G
    dev = next(iter(zs.values())).device
    keys = model.keys(task)
    aux = target[:, :-1] if task == "textr" else None

    keep = {k: erasure_pattern(b, G, cfg.erase_p, dev) for k in keys}
    risk = 0.0
    for m in range(G + 1):
        out = model.level_output(task, zs, m, snr_db, "awgn", keep, aux)
        risk = risk + task_loss(task, out, target, extra, num_answers)
    total, logs = risk, {"risk": float(risk.detach())}

    if cfg.lambda_ers > 0:
        m = random.randint(1, G)
        keep2 = {k: erasure_pattern(b, G, cfg.erase_p_ers, dev) for k in keys}
        sent, zhat = model.restore(task, zs, m, snr_db, "awgn", keep2)
        l_ers = sum(F.mse_loss(zhat[k].float(), sent[k].detach()) for k in keys)
        total = total + cfg.lambda_ers * l_ers
        logs["ers"] = float(l_ers.detach())

    if use_rec:
        rows = torch.zeros(b, dtype=torch.bool, device=dev)
        for d in drops:
            rows = rows | d.flatten(1).any(1)
        if bool(rows.any()):
            m = random.randint(1, G)
            sub = {k: z[rows] for k, z in zs.items()}
            _, zhat = model.restore(task, sub, m, None, "awgn", None)
            n, l_rec = int(rows.sum()), 0.0
            for i, k in enumerate(keys):
                src = xs[i][0] if KIND[k] == "tokens" else xs[i]
                pred = model.rec[rec_key(k, xs[i] if KIND[k] == "image" else src)](zhat[k], m, n)
                if KIND[k] == "tokens":
                    pred = pred[:, :src.size(1)]
                l_rec = l_rec + masking.rec_loss(KIND[k], pred.float(), src[rows], drops[i][rows])
            total = total + cfg.lambda_rec * l_rec
            logs["rec"] = float(l_rec.detach())
    return total, logs


class TextrBLEU:
    """Compare words, not BERT pieces"""

    def __init__(self, data="sst2s"):
        from transformers import BertTokenizerFast
        self.tok = BertTokenizerFast.from_pretrained(BERT)
        voc = {"europarl": ("europarl", "vocab_min5.txt"), "sst2s": ("sst2", "vocab_min2.txt")}[data]
        self.known = set(Vocab.load(os.path.join("data", *voc)).itos)

    def words(self, ids):
        toks = tokenize(self.tok.decode([i for i in ids if i > 0], skip_special_tokens=True))
        return [t if t in self.known else "<unk>" for t in toks]

    def __call__(self, hyps, refs):
        return corpus_bleu([self.words(h) for h in hyps], [self.words(r) for r in refs])


def half_erasure(b, G, device, generator):
    """floor(G/2) of segments 1..G-1 erased per sample, the last never"""
    keep = torch.ones(b, G, dtype=torch.bool)
    for i in range(b):
        idx = torch.randperm(G - 1, generator=generator)[:G // 2]
        keep[i, idx] = False
    return keep.to(device)


def to_dev(v, device):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return type(v)(to_dev(u, device) for u in v)
    return v.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, task, loader, device, snrs, levels, max_batches=None, erasure=None,
             num_answers=None, bleu=None):
    """-> {snr: {m: score}}. erasure: None, or "half" (half_erasure, seeded)."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    res = {}
    for snr in snrs:
        res[snr] = {}
        for m in levels:
            tot = n = 0.0
            hyps, refs = [], []
            for bi, (x, y, e) in enumerate(loader):
                if max_batches and bi >= max_batches:
                    break
                x, y, e = to_dev(x, device), to_dev(y, device), to_dev(e, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    xs = model.inputs(task, x)
                    zs = model.encode(task, xs)
                    b = next(iter(zs.values())).size(0)
                    keep = None
                    if erasure == "half":
                        keep = {k: half_erasure(b, model.G, device, gen) for k in model.keys(task)}
                    out = model.level_output(task, zs, m, snr, "awgn", keep, generate=task == "textr")
                if task == "textr":
                    hyps += out.cpu().tolist()
                    refs += y[:, 1:].cpu().tolist()
                    continue
                if task in ("imgc", "textc"):
                    v, w = (out.argmax(-1) == y).float().mean().item(), b
                elif task == "imgr":
                    v, w = psnr(out.float().clamp(0, 1), y).item(), b
                elif task == "vqa":
                    v, w = vqa_accuracy(out.argmax(-1), *e).item(), b
                else:
                    nz = y != 0
                    w = int(nz.sum())
                    v = ((out.argmax(-1)[nz] == 1) == (y[nz] > 0)).float().mean().item() if w else 0.0
                tot += v * w
                n += w
            res[snr][m] = bleu(hyps, refs) if task == "textr" else tot / max(n, 1)
    model.train()
    return res


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--G", type=int, default=8)
    p.add_argument("--epochs-phase1", type=int, default=50)
    p.add_argument("--epochs-phase2", type=int, default=50)
    p.add_argument("--steps-per-epoch", type=int, default=None, help="default: mean train-loader length")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4, help="phase-1 peak, new weights")
    p.add_argument("--bert-lr", type=float, default=3e-5, help="phase-1 peak, pretrained BERT layers")
    p.add_argument("--phase2-scale", type=float, default=1 / 3, help="phase-2 peak = scale x phase-1 peak")
    p.add_argument("--warmup-frac", type=float, default=0.05, help="of phase 1")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--snr-lo", type=float, default=-6.0, help="phase-2 training SNR range")
    p.add_argument("--snr-hi", type=float, default=12.0)
    p.add_argument("--erase-p", type=float, default=0.2)
    p.add_argument("--erase-p-ers", type=float, default=0.5)
    p.add_argument("--lambda-ers", type=float, default=1.0)
    p.add_argument("--lambda-rec", type=float, default=0.5)
    p.add_argument("--mask-frac", type=float, default=0.5)
    p.add_argument("--mask-img", type=float, default=0.5)
    p.add_argument("--mask-txt", type=float, default=0.25)
    p.add_argument("--mask-seq", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--val-batches", type=int, default=20, help="per task and SNR (x batch size items)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--textr-data", default="sst2s", choices=["sst2s", "europarl"],
                   help="text reconstruction corpus: SST-2 rows of >= 10 words (default) or Europarl")
    p.add_argument("--out", default="runs/msl")
    p.add_argument("--tag", default="msl_unified_paper")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--benchmark", type=int, default=0,
                   help="time N steps per task and phase, a short validation and a save/load; no training")
    return p


def phase_scale(args, step, s1, s2):
    """Learning-rate multiplier: phase 1 warmup + cosine, phase 2 cosine from phase2_scale"""
    if step < s1:
        w = max(1, int(args.warmup_frac * s1))
        if step < w:
            return (step + 1) / w
        return 0.5 * (1 + math.cos(math.pi * (step - w) / max(s1 - w, 1)))
    return args.phase2_scale * 0.5 * (1 + math.cos(math.pi * (step - s1) / max(s2, 1)))


def make_optimizer(model, args):
    bert = [p for n, p in model.named_parameters() if n.startswith("enc.txt.bert.")]
    ids = {id(p) for p in bert}
    rest = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": rest, "peak": args.lr}, {"params": bert, "peak": args.bert_lr}],
                            lr=args.lr, weight_decay=args.weight_decay)
    return opt


def val_score(res, tasks, G):
    s = []
    for t in tasks:
        for snr in (-6.0, 12.0):
            s.append(SCALE.get(t, 1.0) * res[t][snr][G])
    return sum(s) / len(s)


def main():
    args = build_args().parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = os.path.join(args.out, args.tag)
    os.makedirs(run, exist_ok=True)

    t0 = time.time()
    data, num_answers = {}, 3129
    for t in TASKS:
        data[t], meta = splits(t, args.batch_size, args.workers, args.textr_data)
        num_answers = meta.get("num_answers", num_answers)
    print(f"[{args.tag}] data loaded in {time.time() - t0:.0f}s: " + "  ".join(
        f"{t} {len(data[t]['train'].dataset)}/{len(data[t]['val'].dataset)}/{len(data[t]['test'].dataset)}"
        for t in TASKS), flush=True)

    model = UnifiedMSL(G=args.G, num_answers=num_answers).to(device)
    n_all = sum(p.numel() for p in model.parameters())
    n_rec = sum(p.numel() for p in model.rec.parameters())
    print(f"[{args.tag}] {n_all / 1e6:.1f}M params ({(n_all - n_rec) / 1e6:.1f}M deployed, "
          f"rec decoders {n_rec / 1e6:.1f}M); channel uses at full level: " + ", ".join(
              f"{t} {model.channel_uses(t)}" for t in TASKS), flush=True)
    opt = make_optimizer(model, args)
    spe = args.steps_per_epoch or int(round(sum(len(data[t]["train"]) for t in TASKS) / len(TASKS)))
    s1, s2 = spe * args.epochs_phase1, spe * args.epochs_phase2
    iters = {t: iter(data[t]["train"]) for t in TASKS}
    bleu = TextrBLEU(args.textr_data)

    def next_batch(t):
        try:
            return next(iters[t])
        except StopIteration:
            iters[t] = iter(data[t]["train"])
            return next(iters[t])

    def train_step(t, phase, step):
        for g in opt.param_groups:
            g["lr"] = g["peak"] * phase_scale(args, step, s1, s2)
        x, y, e = (to_dev(v, device) for v in next_batch(t))
        snr = None if phase == 1 else random.uniform(args.snr_lo, args.snr_hi)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            xs = model.inputs(t, x)
            loss, logs = unified_loss(model, t, xs, y, e, args, snr, phase, num_answers)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        return float(loss), logs

    if args.benchmark:
        bench = {}
        for phase in (1, 2):
            for t in TASKS:
                for _ in range(3):
                    train_step(t, phase, 0 if phase == 1 else s1)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                a = time.time()
                for _ in range(args.benchmark):
                    loss, logs = train_step(t, phase, 0 if phase == 1 else s1)
                torch.cuda.synchronize()
                sec = (time.time() - a) / args.benchmark
                mem = torch.cuda.max_memory_allocated() / 2 ** 30
                bench[(phase, t)] = sec
                print(f"  phase {phase} {t:5s}: {sec * 1000:6.0f} ms/step  peak {mem:5.1f} GB  "
                      f"loss {loss:.3f}  " + " ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
        a = time.time()
        res = {t: evaluate(model, t, data[t]["val"], device, [-6.0, 12.0], [1, args.G], max_batches=2,
                           num_answers=num_answers, bleu=bleu) for t in TASKS}
        ev = time.time() - a
        print("  validation (2 batches): " + "  ".join(
            f"{t} {res[t][12.0][args.G]:.3f}" for t in TASKS) + f"   [{ev:.0f}s]", flush=True)
        er = evaluate(model, "imgc", data["imgc"]["val"], device, [6.0], [args.G], max_batches=1,
                      erasure="half", num_answers=num_answers, bleu=bleu)
        print(f"  half-erasure protocol runs: imgc {er[6.0][args.G]:.3f}", flush=True)
        path = os.path.join(run, "bench.pt")
        torch.save({"model": model.state_dict(), "args": vars(args), "trainer": "msl_unified",
                    "num_answers": num_answers}, path)
        m2 = UnifiedMSL(G=args.G, num_answers=num_answers).to(device)
        m2.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        os.remove(path)
        per_step = {ph: sum(bench[(ph, t)] for t in TASKS) / len(TASKS) for ph in (1, 2)}
        epoch_h = {ph: per_step[ph] * spe / 3600 for ph in (1, 2)}
        print(f"  steps/epoch {spe}; one epoch = {epoch_h[1]:.2f} h (phase 1), {epoch_h[2]:.2f} h (phase 2); "
              f"a validation round ~ {ev * 5 / 60:.0f} min (20 batches)", flush=True)
        for e1, e2 in ((10, 10), (25, 25), (50, 50), (100, 100)):
            print(f"  {e1}+{e2} epochs: {e1 * epoch_h[1] + e2 * epoch_h[2]:.0f} GPU-h", flush=True)
        json.dump({"ms_per_step": {f"{p}_{t}": v * 1000 for (p, t), v in bench.items()},
                   "steps_per_epoch": spe, "epoch_hours": epoch_h},
                  open(os.path.join(run, "benchmark.json"), "w"), indent=1)
        return

    history, best, t_start = [], -1e9, time.time()
    step = 0
    for epoch in range(args.epochs_phase1 + args.epochs_phase2):
        phase = 1 if epoch < args.epochs_phase1 else 2
        a, sums = time.time(), {}
        for _ in range(spe):
            t = random.choice(TASKS)
            loss, logs = train_step(t, phase, step)
            step += 1
            for k, v in {"loss": loss, **logs}.items():
                sums.setdefault(t, {}).setdefault(k, []).append(v)
        line = {"epoch": epoch, "phase": phase, "sec": time.time() - a,
                "train": {t: {k: sum(v) / len(v) for k, v in d.items()} for t, d in sums.items()}}
        last_of_phase = epoch in (args.epochs_phase1 - 1, args.epochs_phase1 + args.epochs_phase2 - 1)
        if (epoch + 1) % args.eval_every == 0 or last_of_phase:
            res = {t: evaluate(model, t, data[t]["val"], device, [-6.0, 12.0], [1, args.G],
                               max_batches=args.val_batches, num_answers=num_answers, bleu=bleu)
                   for t in TASKS}
            line["val"] = {t: {str(s): {str(m): v for m, v in r.items()} for s, r in res[t].items()}
                           for t in TASKS}
            line["score"] = val_score(res, TASKS, args.G)
            if line["score"] > best:
                best = line["score"]
                torch.save({"model": model.state_dict(), "args": vars(args), "trainer": "msl_unified",
                            "epoch": epoch, "best": best, "num_answers": num_answers},
                           os.path.join(run, "best.pt"))
            print(f"[{args.tag}] epoch {epoch + 1} (phase {phase}) val score {line['score']:.4f}  " + "  ".join(
                f"{t} {res[t][-6.0][args.G]:.3f}/{res[t][12.0][args.G]:.3f}" for t in TASKS)
                + f"  ({line['sec']:.0f}s)", flush=True)
        else:
            print(f"[{args.tag}] epoch {epoch + 1} (phase {phase})  ({line['sec']:.0f}s)", flush=True)
        history.append(line)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(args), "history": history}, f)
    torch.save({"model": model.state_dict(), "args": vars(args), "trainer": "msl_unified",
                "epoch": len(history) - 1, "best": best, "num_answers": num_answers},
               os.path.join(run, "last.pt"))
    with open(os.path.join(run, "metrics.json"), "w") as f:
        json.dump({"best_val_score": best, "gpu_hours": (time.time() - t_start) / 3600,
                   "params_total": n_all, "params_deployed": n_all - n_rec}, f, indent=1)
    print(f"[{args.tag}] done. best val score {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
