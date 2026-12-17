"""Train MSL on one task, or on several at once.

    python -m MSL.train_msl --tasks imgc --epochs 200
    python -m MSL.train_msl --tasks imgc,imgr,textc --pi 1,1,1
"""

import argparse
import json
import os
import platform
import random
import time

import torch
import torch.nn as nn

from common import protocol
from common.resources import (count_gflops, count_params, peak_gpu_mb,
                              peak_host_rss_mb)
from common.tasks import TASKS, build_data, split_batch
from MSL.evaluate import evaluate
from MSL.model import DEFAULT_DIMS, MSLModel, TASK_VOCAB
from MSL.objective import msl_loss

SCORE_SCALE = {"imgr": 1 / 40.0}


def parse_dims(s):
    dims = dict(DEFAULT_DIMS)
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=")
        dims[k] = int(v)
    return dims


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True, help="comma list of " + ",".join(TASKS))
    p.add_argument("--pi", default=None, help="task priorities pi_k, comma list")
    p.add_argument("--G", type=int, default=7, help="number of nested levels")
    p.add_argument("--dims", default="",
                   help="per-modality D_i, e.g. img=2048,txt=1024")
    p.add_argument("--encoder", choices=["light", "resnet"], default="light")
    p.add_argument("--width-mult", type=float, default=1.5)
    p.add_argument("--full-exit", action="store_true")
    p.add_argument("--no-restorer", action="store_true")
    p.add_argument("--head-hidden", type=int, default=512)
    p.add_argument("--level-weights", choices=["uniform", "no-prior"],
                   default="uniform")
    p.add_argument("--erase-p", type=float, default=0.2,
                   help="eps: deployment segment-erasure rate in R^(m)")
    p.add_argument("--erase-p-ers", type=float, default=0.5,
                   help="eps_tilde > eps: erasure rate of the L_ers draw")
    p.add_argument("--lambda-ers", type=float, default=1.0)
    p.add_argument("--lambda-rec", type=float, default=0.5)
    p.add_argument("--mask-frac", type=float, default=0.5,
                   help="fraction of each batch whose input is masked")
    p.add_argument("--mask-img", type=float, default=0.5)
    p.add_argument("--mask-txt", type=float, default=0.25)
    p.add_argument("--mask-seq", type=float, default=0.25)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--steps-per-epoch", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--channel", default=protocol.CHANNEL, choices=["awgn", "rayleigh"])
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-erase", type=float, default=0.5,
                   help="extra evaluation at this erasure rate, SNR_HIGH")
    p.add_argument("--bleu-batches", type=int, default=7)
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="debug cap")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    return p


def make_model(args, meta):
    tasks = args.tasks.split(",")
    return MSLModel(
        tasks, G=args.G, dims=parse_dims(args.dims), encoder=args.encoder,
        width_mult=args.width_mult, full_exit=args.full_exit,
        restorer=not args.no_restorer, masked_rec=args.lambda_rec > 0,
        head_hidden=args.head_hidden, vocab_sizes=meta["vocab_sizes"],
        max_lens=meta["max_lens"], num_answers=meta.get("num_answers"),
        mosei_dims=meta.get("mosei_dims"))


def load_data(tasks, args):
    """-> ({task: (train, test)}, meta) with every size the model needs"""
    loaders, meta = {}, {"vocab_sizes": {}, "max_lens": {}}
    for t in tasks:
        tr, te, kw = build_data(t, args)
        loaders[t] = (tr, te)
        if t in TASK_VOCAB:
            meta["vocab_sizes"][TASK_VOCAB[t]] = kw["vocab_size"]
            meta["max_lens"][TASK_VOCAB[t]] = kw["max_len"]
        if "num_answers" in kw:
            meta["num_answers"] = kw["num_answers"]
        if "mosei_dims" in kw:
            meta["mosei_dims"] = list(kw["mosei_dims"])
    return loaders, meta


def one_sample(task, loader, device, num_answers):
    x, _, aux, _ = split_batch(task, next(iter(loader)), device, num_answers)
    one = lambda t: t[:1] if torch.is_tensor(t) else tuple(u[:1] for u in t)
    return one(x), (aux[:1] if aux is not None else None)


def cost_per_level(model, task, loader, device, num_answers):
    """GFLOPs and channel uses at every level"""
    x1, aux1 = one_sample(task, loader, device, num_answers)
    model.eval()
    xs = model.inputs(task, x1)
    out = {}
    for m in range(model.G + 1):
        g = count_gflops(lambda: model.infer(task, xs, m, 0.0, "awgn", None, aux1),
                         device)
        out[m] = {"gflops": g, "channel_uses": model.channel_uses(task, m)}
    model.train()
    return out


def main():
    args = build_args().parse_args()
    tasks = args.tasks.split(",")
    for t in tasks:
        assert t in TASKS, t
    pi = ([float(v) for v in args.pi.split(",")] if args.pi
          else [1.0] * len(tasks))
    pi = [v / sum(pi) for v in pi]
    args.restorer = not args.no_restorer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = args.tag or ("msl_" + "+".join(tasks))
    run = os.path.join(args.out, tag)
    os.makedirs(run, exist_ok=True)

    loaders, meta = load_data(tasks, args)
    num_answers = meta.get("num_answers")
    model = make_model(args, meta).to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    stats = count_params(model, {"encoders": "enc", "restorers": "restorer",
                                 "heads": "heads", "masked_rec": "rec"})
    stats["params_deployed"] = stats["params_total"] - stats.get("params_masked_rec", 0)
    stats["cost_per_level"] = {t: cost_per_level(model, t, loaders[t][0], device,
                                                 num_answers) for t in tasks}
    device_name = (torch.cuda.get_device_name(0) if device == "cuda"
                   else platform.processor())

    steps = args.steps_per_epoch or int(round(
        sum(p * len(loaders[t][0]) for p, t in zip(pi, tasks))))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    print(f"[{tag}] tasks {tasks} pi {pi}  G={args.G} dims {model.dims}  "
          f"{stats['params_millions']}M params "
          f"({stats['params_deployed'] / 1e6:.2f}M deployed)  {steps} steps/epoch",
          flush=True)
    for t in tasks:
        c = stats["cost_per_level"][t]
        print(f"[{tag}] {t} per level: " + "  ".join(
            f"m={m}:{v['channel_uses']}cu/{v['gflops']}GF" for m, v in c.items()),
            flush=True)

    iters = {t: iter(loaders[t][0]) for t in tasks}

    def next_batch(t):
        try:
            return next(iters[t])
        except StopIteration:
            iters[t] = iter(loaders[t][0])
            return next(iters[t])

    history, best = [], -1e9
    t_start = time.time()
    peak_epoch_sec, peak_epoch_idx = 0.0, -1
    total_steps = 0

    def snapshot():
        wall = time.time() - t_start
        m = {"tasks": tasks, "pi": pi, "tag": tag, "G": args.G,
             "dims": model.dims, "device": device_name,
             "epochs_completed": len(history), "epochs_target": args.epochs,
             "batch_size": args.batch_size,
             "snr_train": [protocol.SNR_TRAIN_LO, protocol.SNR_TRAIN_HI],
             "snr_test": protocol.SNR_TEST, "channel": args.channel,
             "erase_p": args.erase_p, "erase_p_ers": args.erase_p_ers,
             "total_train_seconds": round(wall, 2),
             "gpu_hours": round(wall / 3600, 5),
             "avg_epoch_seconds": round(wall / max(len(history), 1), 3),
             "peak_epoch_seconds": round(peak_epoch_sec, 3),
             "peak_epoch_index": peak_epoch_idx,
             "peak_host_rss_mb": peak_host_rss_mb()}
        m.update(stats)
        m.update(peak_gpu_mb(device))
        return m

    for epoch in range(args.epochs):
        t0 = time.time()
        sums, seen = {}, 0
        for step in range(steps):
            t = random.choices(tasks, weights=pi)[0] if len(tasks) > 1 else tasks[0]
            x, target, aux, _ = split_batch(t, next_batch(t), device, num_answers)
            snr = protocol.sample_snr()
            loss, _, logs = msl_loss(model, t, x, target, aux, args, snr,
                                     args.channel)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            logs["loss"] = float(loss)
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
            seen += 1
            total_steps += 1
            if args.max_steps and step + 1 >= args.max_steps:
                break
        sched.step()
        epoch_sec = time.time() - t0
        if epoch_sec > peak_epoch_sec:
            peak_epoch_sec, peak_epoch_idx = epoch_sec, epoch
        line = {"epoch": epoch, "sec": epoch_sec,
                **{k: v / max(seen, 1) for k, v in sums.items()}}
        msg = "  ".join(f"{k} {line[k]:.4f}" for k in ("loss", "risk", "ers", "rec")
                        if k in line)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            line["eval"], line["eval_erase"], score = {}, {}, 0.0
            for t in tasks:
                kw = dict(num_answers=num_answers, bleu_batches=args.bleu_batches,
                          eval_batches=args.eval_batches, cfg=args)
                res = evaluate(model, t, loaders[t][1], device, protocol.SNR_TEST,
                               args.channel, **kw)
                ers = evaluate(model, t, loaders[t][1], device, [protocol.SNR_HIGH],
                               args.channel, erase_p=args.eval_erase, **kw)
                line["eval"][t] = {str(s): {str(m): v for m, v in r.items()}
                                   for s, r in res.items()}
                line["eval_erase"][t] = {str(m): v for m, v in
                                         ers[protocol.SNR_HIGH].items()}
                hi = res[protocol.SNR_HIGH][args.G]
                score += SCORE_SCALE.get(t, 1.0) * hi / len(tasks)
                msg += (f"\n    {t}: full-level low {res[protocol.SNR_LOW][args.G]:.4f}"
                        f" high {hi:.4f} | eps={args.eval_erase:g} "
                        f"{ers[protocol.SNR_HIGH][args.G]:.4f} | per level @high "
                        + " ".join(f"{m}:{v:.3f}" for m, v in
                                   res[protocol.SNR_HIGH].items()))
            line["score"] = score
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "meta": snapshot(),
                            "best": score, "epoch": epoch, "args": vars(args),
                            "data_meta": meta},
                           os.path.join(run, "best.pt"))
        print(f"[{tag}] epoch {epoch + 1}  {msg}  ({epoch_sec:.0f}s)", flush=True)

        history.append(line)
        with open(os.path.join(run, "history.json"), "w") as f:
            json.dump({"args": vars(args), "history": history}, f)
        with open(os.path.join(run, "metrics.json"), "w") as f:
            json.dump(snapshot(), f, indent=2)

    final = snapshot()
    final["best_score"] = best
    torch.save({"model": model.state_dict(), "meta": final, "args": vars(args),
                "data_meta": meta}, os.path.join(run, "last.pt"))
    with open(os.path.join(run, "metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{tag}] done. best score {best:.4f} ({final['gpu_hours']:.3f} GPU-h)",
          flush=True)


if __name__ == "__main__":
    main()
