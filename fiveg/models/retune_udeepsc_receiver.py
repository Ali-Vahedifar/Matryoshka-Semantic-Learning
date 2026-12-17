"""Retrain U-DeepSC's receiver on quantised symbols, encoder frozen.

    python -m fiveg.models.retune_udeepsc_receiver --ckpt runs/analog/udeepsc_imgr/last.pt --task imgr
    python -m fiveg.models.retune_udeepsc_receiver --ckpt runs/analog/udeepsc_unified/last.pt --unified
"""

import argparse
import json
import math
import os
import random
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

from fiveg.link import quantise

QS = (1, 2, 3, 4, 6, 8)
TASKS = ("imgc", "imgr", "textc", "msa", "vqa")


def quantised(s, q, zero):
    b = s.size(0)
    return torch.zeros_like(s) if zero else quantise(s.reshape(b, -1), q).reshape(s.shape)


def per_task(a, device, blob):
    from common.tasks import build_data, score_batch, split_batch, task_loss
    from baselines.udeepsc.blocks import power_norm_batchwise
    from baselines.udeepsc.model import UDeepSCTask

    task = a.task
    batch = blob["args"]["batch_size"]
    tr, _, kw = build_data(task, SimpleNamespace(data="./data", batch_size=batch, workers=a.workers))
    num_answers = kw.get("num_answers")
    net = UDeepSCTask(task, **{k: v for k, v in kw.items() if not k.startswith("_")}).to(device)
    net.load_state_dict(blob["model"])
    live = [net.from_channel, net.dec_blocks, net.dec_norm, net.head]
    steps = a.max_steps or len(tr)

    def batches():
        while True:
            yield from tr

    src = batches()

    def step_loss(step):
        x, target, _, _ = split_batch(task, next(src), device, num_answers)
        with torch.no_grad():
            s = power_norm_batchwise(net.to_channel(net.encode(x)))
        rx = quantised(s, random.choice(QS), step % 10 == 0)
        return task_loss(net.decode(net.from_channel(rx)), target, task)

    @torch.no_grad()
    def val_score(loader):
        net.eval()
        total, seen = 0.0, 0
        for batch in loader:
            x, target, _, extra = split_batch(task, batch, device, num_answers)
            b = target.size(0)
            s = power_norm_batchwise(net.to_channel(net.encode(x)))
            for q in QS:
                out = net.decode(net.from_channel(quantised(s, q, False)))
                total += score_batch(out, target, task, extra) * b
                seen += b
        return total / seen

    net.val_score = val_score
    frozen = [m for n, m in net.named_children() if m not in live]
    return net, live, frozen, steps, step_loss, f"udeepsc_{task}", "runs/udeepsc"


def unified(a, device, blob):
    from fiveg.models.bert_data import loaders
    from fiveg.models.udeepsc_unified import UDeepSC
    from fiveg.models.train_udeepsc_unified import dev, loss_of

    tasks = list(TASKS)
    batch = blob["args"]["batch_size"]
    L, iters, meta = {}, {}, {}
    for t in tasks:
        tr, te, m = loaders(t, batch, a.workers)
        L[t] = tr
        meta.update(m)
        iters[t] = iter(tr)
    num_answers = blob["num_answers"]
    net = UDeepSC(num_answers, 30522).to(device)
    net.load_state_dict(blob["model"])
    live = [net.from_ch, net.query, net.head, net.decoder]
    steps = a.max_steps or int(round(sum(len(v) for v in L.values()) / len(L)))

    def next_batch(t):
        try:
            return next(iters[t])
        except StopIteration:
            iters[t] = iter(L[t])
            return next(iters[t])

    def step_loss(step):
        t = random.choice(tasks)
        x, y, e = next_batch(t)
        x, y, e = dev(x, device), dev(y, device), dev(e, device)
        with torch.no_grad():
            sym = net.transmit(t, x)
        q = random.choice(QS)
        rx = {k: quantised(v, q, step % 10 == 0) for k, v in sym.items()}
        return loss_of(t, net.receive(t, rx), y, e, net, x, num_answers)

    frozen = [m for n, m in net.named_children() if m not in live]
    return net, live, frozen, steps, step_loss, "udeepsc_unified", "runs/udeepsc"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", choices=TASKS, default=None)
    p.add_argument("--unified", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=5e-2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=None, help="debug: steps per epoch cap")
    p.add_argument("--val-pick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net, live, frozen, steps, step_loss, tag, out = (unified if a.unified else per_task)(a, device, blob)

    for w in net.parameters():
        w.requires_grad_(False)
    for mod in live:
        for w in mod.parameters():
            w.requires_grad_(True)
    params = [w for w in net.parameters() if w.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    run = os.path.join(out, tag)
    os.makedirs(run, exist_ok=True)
    print(f"[{tag}] retuning {sum(w.numel() for w in params) / 1e6:.1f}M params, encoder frozen, "
          f"{steps} steps/epoch x {a.epochs}", flush=True)

    val_loader, best = None, -1e9
    keep = {k: v for k, v in blob.items() if k != "model"}

    def pick(epoch):
        nonlocal best
        score = net.val_score(val_loader)
        print(f"[{tag}] validation after epoch {epoch}: {score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save({**keep, "model": net.state_dict(), "finetune": vars(a),
                        "val": score, "val_epoch": epoch}, os.path.join(run, "best.pt"))
        return score

    if a.val_pick:
        from fiveg.models.val_data import val_data
        va = SimpleNamespace(data="./data", batch_size=blob["args"]["batch_size"], workers=0)
        val_loader = val_data(a.task, va)[1]
        pick(0)

    history, t_start = [], time.time()
    for epoch in range(a.epochs):
        net.train()
        for mod in frozen:
            mod.eval()
        t0, total, seen = time.time(), 0.0, 0
        for step in range(steps):
            for gr in opt.param_groups:
                gr["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * (epoch + step / steps) / a.epochs))
            loss = step_loss(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += loss.item()
            seen += 1
        line = {"epoch": epoch, "loss": total / max(seen, 1), "sec": time.time() - t0}
        if a.val_pick:
            line["val"] = pick(epoch + 1)
        history.append(line)
        print(f"[{tag}] epoch {epoch + 1}/{a.epochs}  loss {line['loss']:.5f}  ({line['sec']:.0f}s)", flush=True)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(a), "history": history}, f)
        torch.save({**keep, "model": net.state_dict(), "finetune": vars(a)}, os.path.join(run, "last.pt"))
    print(f"[{tag}] done ({(time.time() - t_start) / 3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
