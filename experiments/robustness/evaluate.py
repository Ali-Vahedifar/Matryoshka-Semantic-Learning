"""Evaluate one method on one task: SNR sweep, fading, erasures.

    python -m experiments.robustness.evaluate --method MSL --task imgc
"""

import argparse
import os
import time

import torch

from common.tasks import score_batch, split_batch
from common.text import END, PAD
from experiments.robustness import lib

EXTRA = [("awgn", -4.0, None), ("awgn", 6.0, None), ("awgn", 12.0, None), ("erase", 6.0, 0.5)]


def conditions(levels_awgn, full):
    c = []
    for ch in ("awgn", "rayleigh"):
        for s in lib.SNRS:
            c.append({"kind": ch, "snr": s, "channel": ch, "pattern": None, "p": 0.0, "levels": levels_awgn})
    for e in lib.EPS:
        c.append({"kind": "erase", "snr": 6.0, "channel": "awgn", "pattern": "iid", "p": e, "levels": [full]})
    for pat in ("burst", "tail", "first"):
        c.append({"kind": "pattern", "snr": 6.0, "channel": "awgn", "pattern": pat, "p": 0.5, "levels": [full]})
    return c


def cid(c):
    if c["kind"] in ("awgn", "rayleigh"):
        return f"{c['kind']}|{c['snr']:g}"
    if c["kind"] == "erase":
        return f"erase|{c['p']:g}"
    return f"pattern|{c['pattern']}"


def extra_wanted(c, m, full):
    if m != full:
        return False
    for kind, snr, p in EXTRA:
        if kind == "awgn" and c["kind"] == "awgn" and c["snr"] == snr:
            return True
        if kind == "erase" and c["kind"] == "erase" and c["p"] == p:
            return True
    return False


class MSLAdapter:
    def __init__(self, key, dev):
        self.model, self.args, self.test, self.meta, self.task = lib.load_msl(key, dev)
        self.G, self.dev = self.model.G, dev
        self.na = self.meta.get("num_answers")
        self.full = self.G
        self.levels = list(range(self.G + 1))
        self.ckpt = lib.MSL_CKPT[key]
        self.epoch = torch.load(self.ckpt, map_location="cpu", weights_only=False)["epoch"] + 1

    def cu(self, m=None):
        return self.model.channel_uses(self.task, m)

    def begin(self, batch):
        x, target, aux, extra = split_batch(self.task, batch, self.dev, self.na)
        xs = self.model.inputs(self.task, x)
        self.b = xs[0].size(0)
        self.zs = self.model.encode(self.task, xs)
        self.aux = aux
        return x, target, extra

    def run(self, c, m, gen):
        keep, lost = None, torch.zeros(self.b)
        if c["pattern"] is not None:
            keep, lost = lib.msl_keep(self.model, self.task, self.b, c["p"], gen, c["pattern"])
            keep = {k: v.to(self.dev) for k, v in keep.items()}
            lost = lost if m == self.G else lost
        out = self.model.level_output(self.task, self.zs, m, c["snr"], c["channel"], keep, self.aux,
                                      generate=(self.task == "textr"))
        return out, lost


class BaselineAdapter:
    def __init__(self, method, key, dev):
        self.method = method
        self.model, self.blob, self.test, self.kw, self.task = lib.load_baseline(method, key, dev)
        self.dev = dev
        self.na = self.kw.get("num_answers")
        self.full = 1
        self.levels = [1]
        self.ckpt = lib.BASE_CKPT[method][key]
        self.epoch = self.blob["epoch"] + 1

    def cu(self, m=None):
        return self.model.channel_uses()

    def begin(self, batch):
        x, target, aux, extra = split_batch(self.task, batch, self.dev, self.na)
        mdl, self.b = self.model, target.size(0)
        if self.method == "U-DeepSC":
            from baselines.udeepsc.blocks import power_norm_batchwise
            self.tx = power_norm_batchwise(mdl.to_channel(mdl.encode(x)))
        elif self.method == "MU-SC":
            img, q = x
            self.tx = (norm(mdl.img_chan_enc(mdl.img_enc(img))), norm(mdl.txt_chan_enc(mdl.txt_enc(q))))
        elif self.method == "VQ-VAE-SC":
            inner = mdl.inner
            z_q, idx, _ = inner.vq(inner.encode(x))
            self.emb = inner.from_code(z_q)
            self.nidx = idx.size(1)
        if self.method == "U-DeepSC" and self.task == "textr":
            raise NotImplementedError
        return x, target, extra

    def run(self, c, m, gen):
        mdl, b = self.model, self.b
        keep = None
        if c["pattern"] is not None:
            keep = lib.block_keep(b, c["p"], gen, c["pattern"])
        lost = torch.zeros(b) if keep is None else (~keep).float().mean(1)
        if self.method == "U-DeepSC":
            y = lib.analog(self.tx, c["snr"], c["channel"], None)
            if keep is not None:
                y = lib.apply_blocks(y, keep)
            return mdl.decode(mdl.from_channel(y)), lost
        if self.method == "MU-SC":
            yi = lib.analog(self.tx[0], c["snr"], c["channel"], None)
            yt = lib.analog(self.tx[1], c["snr"], c["channel"], None)
            if keep is not None:
                y = lib.apply_blocks(torch.cat([yi.flatten(1), yt.flatten(1)], 1), keep)
                yi, yt = y[:, :yi[0].numel()].view_as(yi), y[:, yi[0].numel():].view_as(yt)
            return mdl.classifier(mdl.img_chan_dec(yi) * mdl.txt_chan_dec(yt)), lost
        if self.method == "VQ-VAE-SC":
            return self.vq_decode(c, keep), lost
        raise KeyError(self.method)

    def vq_decode(self, c, keep):
        """A lost block becomes the outage feature"""
        from einops import rearrange
        from baselines.sscc.link import link_delivers
        import baselines.sscc.link as sl
        inner, b = self.model.inner, self.b
        link_delivers(0.0)
        thr = sl.THRESHOLD_DB
        if c["channel"] == "rayleigh":
            g = lib.fade(b, self.dev)
            ok = (c["snr"] + 20 * torch.log10(g.clamp_min(1e-12))) >= thr
        else:
            ok = torch.full((b,), c["snr"] >= thr, device=self.dev)
        kidx = ok[:, None].expand(b, self.nidx).clone()
        if keep is not None:
            kidx &= keep.to(self.dev).repeat_interleave(self.nidx // keep.size(1), dim=1)
        e = torch.where(kidx.unsqueeze(-1), self.emb, inner.mask_token.type_as(self.emb))
        h = e + inner.pos.type_as(e)
        for blk in inner.dec:
            h = blk(h)
        h = inner.dec_norm(h)
        if self.task == "imgc":
            return self.model.cls(h.mean(dim=1))
        return torch.sigmoid(rearrange(inner.head(h), "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
                                       h=inner.grid, w=inner.grid, p1=inner.patch, p2=inner.patch, c=3))


def norm(x):
    """common.protocol.transmit's normalisation: unit power per complex symbol, per sample"""
    flat = x.flatten(1)
    p = flat.pow(2).mean(1).clamp_min(1e-8)
    return x / torch.sqrt(2.0 * p).view([-1] + [1] * (x.dim() - 1))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--max-batches", type=int, default=None, help="smoke test only")
    ap.add_argument("--draws", type=int, default=lib.DRAWS)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    name = f"{a.method}_{a.task}" + ("_smoke" if a.max_batches else "")
    out = os.path.join(lib.RES, "raw", name)
    os.makedirs(out, exist_ok=True)
    log = lib.Log(os.path.join(out, "run.log"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    A = MSLAdapter(a.task, dev) if a.method == "MSL" else BaselineAdapter(a.method, a.task, dev)
    task = A.task
    A.model.eval()
    conds = conditions(A.levels, A.full)
    gens = {(cid(c), d): torch.Generator().manual_seed(a.seed + 1000 * d + i)
            for i, c in enumerate(conds) for d in range(a.draws)}
    bleu_cap = 7 if task == "textr" else None
    clf = lib.load_classifier(dev) if task == "imgr" else None

    acc = {}  # (cid, m, d) -> [sum, n]
    lost = {}  # (cid, d) -> [sum, n]
    ext = {}  # (cid, d) -> {metric: [sum, n]}
    hyps, refs = {}, []
    cfg = {"experiment": "raw", "method": a.method, "task": task, "checkpoint": A.ckpt,
           "checkpoint_epoch": A.epoch, "selection": "best 12 dB epoch on the TEST split (existing checkpoint)",
           "draws": a.draws, "seed": a.seed, "snrs": lib.SNRS, "eps": lib.EPS, "blocks_baselines": lib.BLOCKS,
           "bleu_batches": bleu_cap, "max_batches": a.max_batches, "conditions": [cid(c) for c in conds],
           "env": lib.environment()}
    lib.dump_yaml(cfg, os.path.join(out, "config.yaml"))
    log(f"{name}: ckpt {A.ckpt} (epoch {A.epoch}), {len(conds)} conditions x {a.draws} draws")

    t0, n_items = time.time(), 0
    for bi, batch in enumerate(A.test):
        if a.max_batches is not None and bi >= a.max_batches:
            break
        if bleu_cap is not None and bi >= bleu_cap:
            break
        x, target, extra = A.begin(batch)
        b = A.b
        n_items += b
        if task == "textr":
            refs.extend(extra[:, 1:].cpu())
        for c in conds:
            k = cid(c)
            for d in range(a.draws):
                g = gens[(k, d)]
                for m in c["levels"]:
                    o, lf = A.run(c, m, g)
                    if m == A.full:
                        s = lost.setdefault((k, d), [0.0, 0])
                        s[0] += float(lf.sum())
                        s[1] += b
                    if task == "textr":
                        if a.method == "MSL":
                            hy = [h.cpu() for h in o]
                        else:
                            hy = list(o.argmax(-1)[:, 1:].cpu())
                        hyps.setdefault((k, m, d), []).extend(hy)
                        continue
                    sc = score_batch(o, target, task, extra)
                    s = acc.setdefault((k, m, d), [0.0, 0])
                    s[0] += sc * b
                    s[1] += b
                    if task == "imgr" and extra_wanted(c, m, A.full):
                        e = ext.setdefault((k, d), {})
                        rec = o.clamp(0, 1)
                        for mn, v in (("psnr", lib.psnr_per_image(o, target)), ("ssim", lib.ssim(rec, target)),
                                      ("ms_ssim", lib.ms_ssim(rec, target)),
                                      ("cls_acc", (clf(rec).argmax(-1) == batch[1].to(dev)).float())):
                            t = e.setdefault(mn, [0.0, 0])
                            t[0] += float(v.sum())
                            t[1] += v.numel()
        if bi % 10 == 0:
            log(f"  batch {bi}  items {n_items}  {time.time() - t0:.0f}s")

    res = {"method": a.method, "task": task, "n_test": n_items, "checkpoint": A.ckpt, "epoch": A.epoch,
           "G": getattr(A, "G", 1), "channel_uses": {str(m): A.cu(m) for m in A.levels if m > 0},
           "full_level": A.full, "conditions": {}}
    if a.method == "MSL":
        res["channel_uses"] = {str(m): A.cu(m) for m in range(1, A.G + 1)}
    if task == "imgr":
        clean = []
        for bi, (xb, yb) in enumerate(A.test):
            if a.max_batches is not None and bi >= a.max_batches:
                break
            clean.append((clf(xb.to(dev)).argmax(-1) == yb.to(dev)).float().cpu())
        res["classifier_clean_accuracy"] = float(torch.cat(clean).mean())
    if task == "textr":
        from common.tasks import bleu_from_ids
        em_store = {}
        for (k, m, d), hy in hyps.items():
            acc[(k, m, d)] = [bleu_from_ids(hy, refs), 1]
            if m == A.full:
                ht = [lib.tokens(h, END, PAD) for h in hy]
                rt = [lib.tokens(r, END, PAD) for r in refs]
                em_store[(k, d)] = sum(h == r for h, r in zip(ht, rt)) / len(rt)
        sel = {}
        for (k, m, d), hy in hyps.items():
            c = next(cc for cc in conds if cid(cc) == k)
            if extra_wanted(c, m, A.full):
                ext.setdefault((k, d), {})["exact_match"] = [em_store[(k, d)], 1]
                sel[f"{k}|d{d}"] = [lib.tokens(h, END, PAD) for h in hy]
        sel["_refs"] = [lib.tokens(r, END, PAD) for r in refs]
        lib.dump_json(sel, os.path.join(out, "hyps.json"))
    for c in conds:
        k = cid(c)
        r = res["conditions"][k] = {"kind": c["kind"], "snr": c["snr"], "channel": c["channel"],
                                    "pattern": c["pattern"], "p": c["p"], "levels": {}}
        for m in c["levels"]:
            v = [acc[(k, m, d)][0] / max(acc[(k, m, d)][1], 1) for d in range(a.draws)]
            mean, sd = lib.mean_sd(v)
            r["levels"][str(m)] = {"mean": mean, "sd": sd, "draws": v}
        lf = [lost[(k, d)][0] / max(lost[(k, d)][1], 1) for d in range(a.draws)]
        r["lost_fraction_mean"] = lib.mean_sd(lf)[0]
        if any((k, d) in ext for d in range(a.draws)):
            r["extra"] = {}
            for mn in ext[(k, 0)]:
                v = [ext[(k, d)][mn][0] / max(ext[(k, d)][mn][1], 1) for d in range(a.draws)]
                mean, sd = lib.mean_sd(v)
                r["extra"][mn] = {"mean": mean, "sd": sd, "draws": v}
    res["gpu_hours"] = log.hours()
    res["gpu"] = lib.gpu_name()
    lib.dump_json(res, os.path.join(out, "metrics.json"))
    log(f"done {name}: {n_items} items, {res['gpu_hours']:.3f} GPU-h (wall clock on a shared GPU)")


if __name__ == "__main__":
    main()
