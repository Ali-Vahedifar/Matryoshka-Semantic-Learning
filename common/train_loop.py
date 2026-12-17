"""Training loop of the baselines."""

import json
import os
import platform
import time

import torch
import torch.nn as nn

from common import protocol
from common.resources import (count_gflops, count_params, peak_gpu_mb,
                              peak_host_rss_mb)
from common.tasks import bleu_from_ids, score_batch, split_batch, task_loss


def is_autoregressive(model):
    return getattr(model, "AUTOREGRESSIVE", False)


def call(model, x, snr, aux=None):
    if is_autoregressive(model):
        return model(x, snr, aux)
    return model(x, snr)


def resolve_target(model, task, target, extra):
    """Drop <start> for models that do not decode word by word"""
    if task == "textr" and not is_autoregressive(model):
        return extra
    return target


@torch.no_grad()
def evaluate(model, loader, task, device, snr_list=None, num_answers=None,
             bleu_batches=None, channel=None, eval_batches=None):
    snr_list = snr_list or protocol.SNR_TEST
    model.eval()
    out = {}

    for snr in snr_list:
        total, n = 0.0, 0
        hyp_rows, ref_rows = [], []

        for bi, batch in enumerate(loader):
            x, target, aux, extra = split_batch(task, batch, device, num_answers)
            bs = target.size(0)

            if eval_batches is not None and bi >= eval_batches:
                break

            if task == "textr":
                if bleu_batches is not None and bi >= bleu_batches:
                    break
                if is_autoregressive(model):
                    gen = model.generate(x, snr)
                else:
                    gen = call(model, x, snr, aux).argmax(-1)[:, 1:]
                hyp_rows.extend(gen)
                ref_rows.extend(extra[:, 1:])
                n += bs
                continue

            total += score_batch(call(model, x, snr, aux),
                                 resolve_target(model, task, target, extra),
                                 task, extra) * bs
            n += bs

        out[snr] = (bleu_from_ids(hyp_rows, ref_rows) if task == "textr"
                    else total / max(n, 1))

    model.train()
    return out


def measure_gflops(model, task, loader, device, num_answers):
    batch = next(iter(loader))
    x, _, aux, _ = split_batch(task, batch, device, num_answers)
    one = lambda t: t[:1] if torch.is_tensor(t) else tuple(u[:1] for u in t)
    x1 = one(x)
    aux1 = aux[:1] if aux is not None else None
    model.eval()
    val = count_gflops(lambda: call(model, x1, 0.0, aux1), device)
    model.train()
    return val


def train(model, task, train_loader, test_loader, args, tag, extra_meta=None,
          num_answers=None, param_breakdown=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    run = os.path.join(args.out, tag)
    os.makedirs(run, exist_ok=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    stats = count_params(model, param_breakdown)
    stats["gflops_per_sample"] = measure_gflops(model, task, train_loader,
                                                device, num_answers)
    stats["channel_uses"] = model.channel_uses()
    device_name = (torch.cuda.get_device_name(0) if device == "cuda"
                   else platform.processor())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    print(f"[{tag}] {stats['params_millions']}M params  "
          f"{stats['gflops_per_sample']} GFLOPs/sample  "
          f"{stats['channel_uses']} channel uses", flush=True)

    best = -1e9
    history = []
    t_start = time.time()
    peak_epoch_sec, peak_epoch_idx = 0.0, -1

    def snapshot():
        wall = time.time() - t_start
        m = {
            "task": task, "tag": tag, "device": device_name,
            "epochs_completed": len(history), "epochs_target": args.epochs,
            "batch_size": args.batch_size,
            "snr_train": [protocol.SNR_TRAIN_LO, protocol.SNR_TRAIN_HI],
            "snr_test": protocol.SNR_TEST,
            "total_train_seconds": round(wall, 2),
            "gpu_hours": round(wall / 3600, 5),
            "avg_epoch_seconds": round(wall / max(len(history), 1), 3),
            "peak_epoch_seconds": round(peak_epoch_sec, 3),
            "peak_epoch_index": peak_epoch_idx,
            "peak_host_rss_mb": peak_host_rss_mb(),
        }
        m.update(stats)
        m.update(peak_gpu_mb(device))
        m.update(extra_meta or {})
        return m

    for epoch in range(args.epochs):
        t0 = time.time()
        running, seen = 0.0, 0

        for batch in train_loader:
            x, target, aux, extra = split_batch(task, batch, device, num_answers)
            snr = protocol.sample_snr()

            target = resolve_target(model, task, target, extra)
            out = call(model, x, snr, aux)
            loss = task_loss(out, target, task)
            if hasattr(model, "aux_loss"):
                loss = loss + model.aux_loss()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            running += loss.item() * target.size(0)
            seen += target.size(0)

        sched.step()
        epoch_sec = time.time() - t0
        if epoch_sec > peak_epoch_sec:
            peak_epoch_sec, peak_epoch_idx = epoch_sec, epoch

        line = {"epoch": epoch, "loss": running / max(seen, 1), "sec": epoch_sec}

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            res = evaluate(model, test_loader, task, device,
                           num_answers=num_answers,
                           bleu_batches=getattr(args, "bleu_batches", None),
                           eval_batches=getattr(args, "eval_batches", None))
            line["eval"] = {str(k): v for k, v in res.items()}
            score = res[protocol.SNR_HIGH]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "meta": snapshot(),
                            "best": score, "epoch": epoch, "args": vars(args)},
                           os.path.join(run, "best.pt"))
            print(f"[{tag}] epoch {epoch+1}  loss {line['loss']:.4f}  "
                  f"low({protocol.SNR_LOW:g}dB) {res[protocol.SNR_LOW]:.4f}  "
                  f"high({protocol.SNR_HIGH:g}dB) {score:.4f}", flush=True)
        else:
            print(f"[{tag}] epoch {epoch+1}  loss {line['loss']:.4f}  "
                  f"({epoch_sec:.0f}s)", flush=True)

        history.append(line)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(args), "history": history}, f)
        with open(os.path.join(run, "metrics.json"), "w") as f:
            json.dump(snapshot(), f, indent=2)

    final = snapshot()
    final["best_high"] = best
    torch.save({"model": model.state_dict(), "meta": final, "args": vars(args)},
               os.path.join(run, "last.pt"))
    with open(os.path.join(run, "metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{tag}] done. best @{protocol.SNR_HIGH:g}dB = {best:.4f}  "
          f"({final['gpu_hours']:.3f} GPU-h)", flush=True)
    return final


def standard_args(parser, out_default, epochs_default=100):
    parser.add_argument("--data", default="./data")
    parser.add_argument("--out", default=out_default)
    parser.add_argument("--epochs", type=int, default=epochs_default)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--bleu-batches", type=int, default=7)
    parser.add_argument("--eval-batches", type=int, default=None,
                        help="cap the test batches per SNR point. VQAv2's test "
                             "split is 214k questions and the sweep visits 9 "
                             "SNRs, so an uncapped eval costs several times a "
                             "training epoch; 160 batches is ~20k questions, "
                             "enough for a +/-0.35%% accuracy estimate.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None)
    return parser
