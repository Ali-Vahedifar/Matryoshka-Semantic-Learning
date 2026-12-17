"""Retrain MSL's receiver on quantised symbols, encoder frozen.

    python -m fiveg.models.retune_msl_receiver --ckpt runs/analog/msl_unified_G10/last.pt \\
        --tasks imgc,imgr,textc,msa,vqa --tag msl_unified_G10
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

from common.tasks import score_batch, split_batch, task_loss
from MSL.eval_msl import load
from MSL.nested import erasure_pattern, expand_keep, segment_widths, send_prefix
from fiveg.link import quantise

QS = (1, 2, 3, 4, 6, 8)


def level_output(model, task, zs, b, m, q, keep):
    """Quantise, erase, restore, predict"""
    keys = model.keys(task)
    sent, _ = send_prefix(zs, keys, model.dims, model.G, m, None, "awgn")
    kp = keep[:, :m]
    parts = []
    for k in keys:
        mask = expand_keep(kp, segment_widths(model.dims[k], model.G)).to(sent[k].dtype)
        parts.append(model.restorer[k](quantise(sent[k], q) * mask, kp))
    return model.heads[task](torch.cat(parts, 1), m, b)


def level_risk(model, task, zs, target, m, q, keep):
    return task_loss(level_output(model, task, zs, target.size(0), m, q, keep), target, task)


@torch.no_grad()
def val_score(model, task, loader, device, num_answers):
    model.eval()
    total, seen = 0.0, 0
    for batch in loader:
        x, target, _, extra = split_batch(task, batch, device, num_answers)
        b = target.size(0)
        zs = model.encode(task, model.inputs(task, x))
        keep = erasure_pattern(b, model.G, 0.0, device)
        for q in QS:
            out = level_output(model, task, zs, b, model.G, q, keep)
            total += score_batch(out, target, task, extra) * b
            seen += b
    return total / seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tasks", required=True, help="comma list; textr is not supported")
    p.add_argument("--tag", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=5e-2)
    p.add_argument("--erase-p", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=None, help="debug: steps per epoch cap")
    p.add_argument("--val-pick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--full-weight", type=float, default=1.0,
                   help="loss weight of the full level G (1 = all levels equal)")
    p.add_argument("--full-qs", default=None,
                   help="comma list: bit depths drawn for the full level (default: all of QS)")
    a = p.parse_args()

    global FULL_QS
    FULL_QS = tuple(int(x) for x in a.full_qs.split(",")) if a.full_qs else QS
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = a.tasks.split(",")
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if "trainer" in blob:
        from common.tasks import build_data
        from fiveg.build_table import load_any
        model, _, _, meta = load_any(a.ckpt, device)
        tr, te, _ = build_data("imgr", SimpleNamespace(data="./data", batch_size=blob["args"]["batch_size"],
                                                       workers=a.workers))
        loaders = {"imgr": (tr, te)}
    else:
        model, _, loaders, meta = load(a.ckpt, device, workers=a.workers)
    num_answers = meta.get("num_answers")

    for w in model.parameters():
        w.requires_grad_(False)
    live = [model.restorer[k] for t in tasks for k in model.keys(t)] + [model.heads[t] for t in tasks]
    for mod in live:
        for w in mod.parameters():
            w.requires_grad_(True)
    params = [w for w in model.parameters() if w.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    steps = a.max_steps or int(round(sum(len(loaders[t][0]) for t in tasks) / len(tasks)))
    run = os.path.join("runs/msl", a.tag)
    os.makedirs(run, exist_ok=True)
    print(f"[{a.tag}] retuning {sum(w.numel() for w in params) / 1e6:.1f}M params for {tasks}, "
          f"encoder frozen, {steps} steps/epoch x {a.epochs}", flush=True)

    iters = {t: iter(loaders[t][0]) for t in tasks}

    def next_batch(t):
        try:
            return next(iters[t])
        except StopIteration:
            iters[t] = iter(loaders[t][0])
            return next(iters[t])

    val_loader, best = None, -1e9
    keep_keys = {k: v for k, v in blob.items() if k != "model"}

    def pick(epoch):
        nonlocal best
        score = val_score(model, tasks[0], val_loader, device, num_answers)
        print(f"[{a.tag}] validation after epoch {epoch}: {score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save({**keep_keys, "model": model.state_dict(), "finetune": vars(a),
                        "val": score, "val_epoch": epoch}, os.path.join(run, "best.pt"))
        return score

    if a.val_pick:
        from fiveg.models.val_data import val_data
        va = SimpleNamespace(data="./data", batch_size=blob["args"]["batch_size"], workers=0)
        if tasks[0] == "imgr":
            va.workers = a.workers
            tr_loader, val_loader, _ = val_data(tasks[0], va)
            loaders[tasks[0]] = (tr_loader,) + tuple(loaders[tasks[0]][1:])
            iters[tasks[0]] = iter(tr_loader)
        else:
            val_loader = val_data(tasks[0], va)[1]
        pick(0)

    history, t_start = [], time.time()
    for epoch in range(a.epochs):
        model.train()
        model.enc.eval()
        t0, total, seen = time.time(), 0.0, 0
        for step in range(steps):
            for gr in opt.param_groups:
                gr["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * (epoch + step / steps) / a.epochs))
            t = random.choice(tasks)
            x, target, _, _ = split_batch(t, next_batch(t), device, num_answers)
            with torch.no_grad():
                zs = model.encode(t, model.inputs(t, x))
            keep = erasure_pattern(target.size(0), model.G, a.erase_p if step % 2 else 0.0, device)
            loss = sum((a.full_weight if m == model.G else 1.0)
                       * level_risk(model, t, zs, target, m,
                                    random.choice(FULL_QS if m == model.G else QS), keep)
                       for m in range(1, model.G + 1))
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
        print(f"[{a.tag}] epoch {epoch + 1}/{a.epochs}  loss {line['loss']:.5f}  ({line['sec']:.0f}s)", flush=True)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(a), "history": history}, f)
        torch.save({**keep_keys, "model": model.state_dict(), "finetune": vars(a)}, os.path.join(run, "last.pt"))
    print(f"[{a.tag}] done ({(time.time() - t_start) / 3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
