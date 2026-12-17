"""MSL for image reconstruction, with a ViT encoder.

    python -m fiveg.models.train_msl_image --no-rec --level-weights full:3 --dec-depth 11
"""

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn

from common import protocol
from common.resources import count_params, peak_gpu_mb
from common.tasks import build_data, split_batch
from MSL.evaluate import evaluate
from MSL.masking import PATCH
from MSL.model import MSLModel
from MSL.nested import prefix_width
from MSL.objective import msl_loss

TASK = "imgr"


class ViTImageEncoder(nn.Module):
    def __init__(self, D, G, img=32, patch=4, dim=384, depth=6, heads=6, mlp=4):
        super().__init__()
        assert patch == PATCH, "input masks are drawn on MSL.masking.PATCH patches"
        self.D, self.G, self.patch = D, G, patch
        n = (img // patch) ** 2
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, mlp * dim, 0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.layers = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, D)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x, drop=None, upto=None):
        upto = self.G if upto is None else upto
        b = x.size(0)
        if upto == 0:
            return x.new_zeros(b, 0)
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos[:, 1:]
        t = torch.cat([self.cls.expand(b, -1, -1) + self.pos[:, :1], t], 1)
        hide = None
        if drop is not None:
            hp = drop[:, 0, ::self.patch, ::self.patch].flatten(1) > 0.5
            hide = torch.cat([hp.new_zeros(b, 1), hp], 1)
        t = self.layers(t, src_key_padding_mask=hide)
        z = self.proj(self.norm(t[:, 0]))
        return z[:, :prefix_width(self.D, self.G, upto)]


class TransformerImageDecoder(nn.Module):
    def __init__(self, d_in, img=32, patch=4, dim=256, depth=4, heads=8, mem=16):
        super().__init__()
        self.g, self.patch, self.dim, self.mem = img // patch, patch, dim, mem
        self.memory = nn.Linear(d_in, mem * dim)
        self.query = nn.Parameter(torch.zeros(1, self.g * self.g, dim))
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, 0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.layers = nn.TransformerDecoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 3 * patch * patch)
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, z):
        b, g, p = z.size(0), self.g, self.patch
        m = self.memory(z).view(b, self.mem, self.dim)
        h = self.layers(self.query.expand(b, -1, -1), m)
        x = self.out(self.norm(h)).view(b, g, g, p, p, 3)
        return torch.sigmoid(x.permute(0, 5, 1, 3, 2, 4).reshape(b, 3, g * p, g * p))


def build_model(args):
    """MSL's model with the ViT image encoder and reconstruction decoder"""
    model = MSLModel([TASK], G=args.G, dims={"img": args.D}, encoder="light",
                     restorer=True, masked_rec=not args.no_rec)
    model.enc["img"] = ViTImageEncoder(args.D, args.G)
    model.heads[TASK].body = TransformerImageDecoder(args.D, dim=getattr(args, "dec_dim", 256),
                                                     depth=getattr(args, "dec_depth", 4))
    return model


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--G", type=int, default=8, help="levels; d_1 = 16 of D = 2048")
    p.add_argument("--D", type=int, default=2048)
    p.add_argument("--epochs-phase1", type=int, default=100)
    p.add_argument("--epochs-phase2", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4, help="phase 1 peak (1e-3 diverges)")
    p.add_argument("--lr-phase2", type=float, default=1e-4, help="phase 2 peak")
    p.add_argument("--warmup-epochs", type=float, default=5)
    p.add_argument("--weight-decay", type=float, default=5e-2)
    p.add_argument("--snr-lo", type=float, default=-4.0, help="phase-2 training SNR range")
    p.add_argument("--snr-hi", type=float, default=12.0)
    p.add_argument("--no-rec", action="store_true", help="no L_rec / input masking at all")
    p.add_argument("--level-weights", default="uniform", help='uniform, no-prior, or "full:K"')
    p.add_argument("--dec-dim", type=int, default=256, help="Transformer decoder width")
    p.add_argument("--dec-depth", type=int, default=4, help="Transformer decoder layers")
    p.add_argument("--erase-p", type=float, default=0.2)
    p.add_argument("--erase-p-ers", type=float, default=0.5)
    p.add_argument("--lambda-ers", type=float, default=1.0)
    p.add_argument("--lambda-rec", type=float, default=0.5)
    p.add_argument("--mask-frac", type=float, default=0.5)
    p.add_argument("--mask-img", type=float, default=0.5)
    p.add_argument("--data", default="data")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-erase", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=None, help="debug: steps per epoch cap")
    p.add_argument("--out", default="runs/msl")
    p.add_argument("--tag", default="msl_imgr_paper")
    p.add_argument("--seed", type=int, default=0)
    return p


def phase_cfg(args, phase):
    """The msl_loss config of one phase (L(Theta) alone, then + L_rec)"""
    cfg = argparse.Namespace(**vars(args))
    cfg.restorer = True
    cfg.mask_txt = cfg.mask_seq = 0.0
    if phase == 1 or args.no_rec:
        cfg.lambda_rec = 0.0
    return cfg


def lr_at(args, epoch_f):
    """Per-phase schedule: phase 1 warmup + cosine from lr, phase 2 cosine from lr_phase2"""
    e1 = args.epochs_phase1
    if epoch_f < e1:
        if epoch_f < args.warmup_epochs:
            return args.lr * (epoch_f + 1e-3) / args.warmup_epochs
        t = (epoch_f - args.warmup_epochs) / max(e1 - args.warmup_epochs, 1e-9)
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))
    t = (epoch_f - e1) / max(args.epochs_phase2, 1e-9)
    return args.lr_phase2 * 0.5 * (1 + math.cos(math.pi * t))


def main():
    args = build_args().parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = os.path.join(args.out, args.tag)
    os.makedirs(run, exist_ok=True)

    train_loader, test_loader, _ = build_data(TASK, args)
    model = build_model(args).to(device)
    stats = count_params(model, {"encoders": "enc", "restorers": "restorer",
                                 "heads": "heads", "masked_rec": "rec"})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    epochs = args.epochs_phase1 + args.epochs_phase2
    steps = args.max_steps or len(train_loader)
    print(f"[{args.tag}] imgr, G={args.G}, D={args.D}, {stats['params_millions']}M params, "
          f"{steps} steps/epoch, phases {args.epochs_phase1}+{args.epochs_phase2} epochs, "
          f"L_rec in phase 2: {not args.no_rec}", flush=True)

    history, best, t_start = [], -1e9, time.time()
    for epoch in range(epochs):
        phase = 1 if epoch < args.epochs_phase1 else 2
        cfg = phase_cfg(args, phase)
        model.train()
        t0, sums, seen = time.time(), {}, 0
        for step, batch in enumerate(train_loader):
            if step >= steps:
                break
            for gr in opt.param_groups:
                gr["lr"] = lr_at(args, epoch + step / steps)
            x, target, aux, _ = split_batch(TASK, batch, device)
            snr = None if phase == 1 else random.uniform(args.snr_lo, args.snr_hi)
            loss, _, logs = msl_loss(model, TASK, x, target, aux, cfg, snr, "awgn")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            logs["loss"] = float(loss)
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
            seen += 1
        sec = time.time() - t0
        line = {"epoch": epoch, "phase": phase, "sec": sec, "lr": opt.param_groups[0]["lr"],
                **{k: v / max(seen, 1) for k, v in sums.items()}}
        msg = "  ".join(f"{k} {line[k]:.4f}" for k in ("loss", "risk", "ers", "rec") if k in line)

        last_of_phase = epoch in (args.epochs_phase1 - 1, epochs - 1)
        if (epoch + 1) % args.eval_every == 0 or last_of_phase:
            kw = dict(num_answers=None, bleu_batches=0, eval_batches=None, cfg=cfg)
            res = evaluate(model, TASK, test_loader, device, protocol.SNR_TEST, "awgn", **kw)
            ers = evaluate(model, TASK, test_loader, device, [protocol.SNR_HIGH], "awgn",
                           erase_p=args.eval_erase, **kw)
            line["eval"] = {TASK: {str(s): {str(m): v for m, v in r.items()} for s, r in res.items()}}
            line["eval_erase"] = {TASK: {str(m): v for m, v in ers[protocol.SNR_HIGH].items()}}
            hi = res[protocol.SNR_HIGH][args.G]
            line["score"] = hi
            msg += (f"\n    full-level low {res[protocol.SNR_LOW][args.G]:.2f} high {hi:.2f} dB | "
                    f"eps={args.eval_erase:g} {ers[protocol.SNR_HIGH][args.G]:.2f} | per level @high "
                    + " ".join(f"{m}:{v:.2f}" for m, v in res[protocol.SNR_HIGH].items()))
            if hi > best:
                best = hi
                torch.save({"model": model.state_dict(), "best": hi, "epoch": epoch,
                            "args": vars(args), "trainer": "fiveg.models.train_msl_image"},
                           os.path.join(run, "best.pt"))
        print(f"[{args.tag}] epoch {epoch + 1} (phase {phase})  {msg}  ({sec:.0f}s)", flush=True)

        history.append(line)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(args), "history": history}, f)
        with open(os.path.join(run, "metrics.json"), "w") as f:
            json.dump({**stats, **peak_gpu_mb(device), "tag": args.tag, "G": args.G,
                       "epochs_completed": len(history), "epochs_target": epochs,
                       "batch_size": args.batch_size, "best_psnr_high": best,
                       "gpu_hours": round((time.time() - t_start) / 3600, 5)}, f, indent=2)

    torch.save({"model": model.state_dict(), "args": vars(args), "best": best,
                "trainer": "fiveg.models.train_msl_image"}, os.path.join(run, "last.pt"))
    print(f"[{args.tag}] done. best PSNR @12 dB {best:.2f} "
          f"({(time.time() - t_start) / 3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
