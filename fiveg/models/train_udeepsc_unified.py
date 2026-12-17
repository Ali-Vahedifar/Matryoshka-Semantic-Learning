"""Train the unified U-DeepSC.

    python -m fiveg.models.train_udeepsc_unified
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

from fiveg.models.bert_data import loaders, tokenizer
from common import protocol
from common.metrics import (corpus_bleu, mosei_binary_accuracy, psnr,
                            vqa_accuracy, vqa_soft_targets)
from common.text import Vocab, tokenize
from fiveg.models.udeepsc_unified import TASKS, UDeepSC

SCORE_SCALE = {"imgr": 1 / 40.0}  # as MSL/train_msl.py: PSNR on a [0, 1]-like scale


def dev(v, device):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return tuple(z.to(device, non_blocking=True) for z in v)
    return v.to(device, non_blocking=True)


def loss_of(task, out, target, extra, model, x, num_answers):
    if task in ("imgc", "textc"):
        return F.cross_entropy(out, target)
    if task == "imgr":
        return F.mse_loss(model.patches_to_image(out), target)
    if task == "textr":
        return F.cross_entropy(out.reshape(-1, out.size(-1)), target.reshape(-1), ignore_index=0)
    if task == "vqa":
        soft = vqa_soft_targets(extra[0], extra[1], num_answers)
        return F.binary_cross_entropy_with_logits(out, soft, reduction="sum") / out.size(0)
    if task == "msa":
        return F.l1_loss(out, target)
    raise AssertionError(task)


class TextrBLEU:
    """BERT ids -> words -> the corpus' repo vocabulary (unknown -> <unk>) -> corpus BLEU"""

    def __init__(self, data="europarl"):
        self.tok = tokenizer()
        voc = {"europarl": ("europarl", "vocab_min5.txt"), "sst2s": ("sst2", "vocab_min2.txt")}[data]
        self.vocab = Vocab.load(os.path.join("data", *voc))
        self.known = set(self.vocab.itos)

    def words(self, ids):
        toks = tokenize(self.tok.decode(ids, skip_special_tokens=True))
        return [t if t in self.known else "<unk>" for t in toks]

    def __call__(self, hyp_rows, ref_rows):
        return corpus_bleu([self.words(h) for h in hyp_rows], [self.words(r) for r in ref_rows])


@torch.no_grad()
def evaluate(model, task, loader, device, snrs, num_answers, bleu, max_batches=None):
    model.eval()
    res = {}
    for snr in snrs:
        tot = n = 0.0
        hyps, refs = [], []
        for bi, (x, y, e) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            x, y, e = dev(x, device), dev(y, device), dev(e, device)
            out = model(task, x, snr)
            b = (x[0] if isinstance(x, tuple) else x).size(0)
            if task == "textr":
                pred = out.argmax(-1)
                hyps += [r[r > 0].tolist() for r in pred.cpu()]
                refs += [r[r > 0].tolist() for r in y.cpu()]
                n += b
                continue
            if task in ("imgc", "textc"):
                v = (out.argmax(-1) == y).float().mean().item()
            elif task == "imgr":
                v = psnr(model.patches_to_image(out).clamp(0, 1), y).item()
            elif task == "vqa":
                v = vqa_accuracy(out.argmax(-1), *e).item()
            else:
                keep = y != 0
                v = mosei_binary_accuracy(out, y).item()
                b = int(keep.sum())
            tot += v * b
            n += b
        res[snr] = bleu(hyps, refs) if task == "textr" else tot / max(n, 1)
    model.train()
    return res


def lr_at(a, ep):
    if ep < a.warmup_epochs:
        return a.lr * max(ep / a.warmup_epochs, 1e-3)
    t = (ep - a.warmup_epochs) / max(a.epochs - a.warmup_epochs, 1e-9)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--steps-per-epoch", type=int, default=None, help="default: mean loader length")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--train-snr", type=float, default=12.0, help="authors' noise_gen: fixed 12 dB, AWGN")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-batches", type=int, default=40, help="per task and SNR during training")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/udeepsc")
    p.add_argument("--tag", default="udeepsc_unified")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--textr-data", default="europarl", choices=["europarl", "sst2s"],
                   help="text reconstruction corpus; sst2s = SST-2 rows of >= 10 words")
    a = p.parse_args()
    tasks = a.tasks.split(",")
    if a.smoke:
        a.epochs, a.eval_every, a.eval_batches, a.warmup_epochs = 2, 1, 2, 0.5
        a.steps_per_epoch = 10 * len(tasks)
        a.tag += "_smoke"

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = os.path.join(a.out, a.tag)
    os.makedirs(run, exist_ok=True)

    L, meta, iters = {}, {}, {}
    for t in tasks:
        tr, te, m = loaders(t, a.batch_size, a.workers, textr_data=a.textr_data)
        L[t] = (tr, te)
        meta.update(m)
        # fork the image workers before any tokenizer exists
        iters[t] = iter(tr)
    num_answers = meta.get("num_answers", 3129)
    model = UDeepSC(num_answers, meta.get("vocab_size", 30522)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.95, 0.99), weight_decay=a.weight_decay)
    steps = a.steps_per_epoch or int(round(sum(len(L[t][0]) for t in tasks) / len(tasks)))
    bleu = TextrBLEU(a.textr_data) if "textr" in tasks else None
    print(f"[{a.tag}] tasks {tasks}  {n_params / 1e6:.1f}M params  {steps} steps/epoch x {a.epochs} epochs  "
          f"train AWGN @ {a.train_snr:g} dB", flush=True)

    def next_batch(t):
        try:
            return next(iters[t])
        except StopIteration:
            iters[t] = iter(L[t][0])
            return next(iters[t])

    history, best, t0 = [], -1e9, time.time()
    for epoch in range(a.epochs):
        te0, sums, cnt = time.time(), {t: 0.0 for t in tasks}, {t: 0 for t in tasks}
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr_at(a, epoch + step / steps)
            t = random.choice(tasks)
            x, y, e = next_batch(t)
            x, y, e = dev(x, device), dev(y, device), dev(e, device)
            out = model(t, x, a.train_snr)
            loss = loss_of(t, out, y, e, model, x, num_answers)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sums[t] += float(loss)
            cnt[t] += 1
        line = {"epoch": epoch, "sec": time.time() - te0,
                "loss": {t: sums[t] / max(cnt[t], 1) for t in tasks}}
        msg = " ".join(f"{t}:{line['loss'][t]:.3f}" for t in tasks)
        if (epoch + 1) % a.eval_every == 0 or epoch == a.epochs - 1:
            line["eval"], score = {}, 0.0
            for t in tasks:
                r = evaluate(model, t, L[t][1], device, [protocol.SNR_LOW, protocol.SNR_HIGH], num_answers,
                             bleu, a.eval_batches)
                line["eval"][t] = {f"{s:g}": v for s, v in r.items()}
                score += SCORE_SCALE.get(t, 1.0) * r[protocol.SNR_HIGH] / len(tasks)
            line["score"] = score
            msg += "\n    eval @12/-4 dB: " + "  ".join(
                f"{t} {line['eval'][t]['12']:.3f}/{line['eval'][t]['-4']:.3f}" for t in tasks)
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(a), "score": score,
                            "num_answers": num_answers}, os.path.join(run, "best.pt"))
        print(f"[{a.tag}] epoch {epoch + 1}  loss {msg}  ({line['sec']:.0f}s)", flush=True)
        history.append(line)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(a), "history": history}, f)
    torch.save({"model": model.state_dict(), "args": vars(a), "score": best, "num_answers": num_answers},
               os.path.join(run, "last.pt"))
    print(f"[{a.tag}] done. best score {best:.4f} ({(time.time() - t0) / 3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
