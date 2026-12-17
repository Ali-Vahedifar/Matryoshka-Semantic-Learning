"""Evaluate SSCC: JPEG / UTF-8 / PCM with a rate-1/2 QPSK code.

    python -m baselines.sscc.evaluate --task imgr
"""

import argparse
import io
import json
import math
import os

import numpy as np
import torch
from PIL import Image

from common import protocol
from common.datasets import cifar10, europarl, mosei, sst2, vqa
from common.metrics import (accuracy, corpus_bleu, mosei_binary_accuracy, psnr)
from common.text import END, PAD, detokenize
from baselines.sscc.receiver import CleanTask
from baselines.sscc.link import (THRESHOLD_DB, decoding_threshold_db, link_delivers,
                            payload_bytes)

BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
           65536, 131072, 262144, 524288, 1048576, 2097152]

JPEG_QUALITIES = [95, 85, 75, 65, 55, 45, 35, 25, 15, 10, 5, 1]


def jpeg_profile(arr_uint8):
    """(bytes, image) at every JPEG quality, smallest first"""
    im = Image.fromarray(arr_uint8)
    out, seen = [], set()
    for q in JPEG_QUALITIES:
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=q)
        data = b.getvalue()
        if len(data) in seen:
            continue
        seen.add(len(data))
        out.append((len(data), np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))))
    return sorted(out, key=lambda t: t[0])


def best_fitting(profile, budget_bytes):
    """Highest-quality (largest) encoding that fits, or None"""
    fits = [p for p in profile if p[0] <= budget_bytes]
    return fits[-1] if fits else None


def pcm16_bytes(n_values):
    return 2 * n_values


def pcm16_roundtrip(x):
    """Linear 16-bit quantisation over the tensor's own range"""
    lo, hi = x.min(), x.max()
    scale = (hi - lo).clamp_min(1e-8) / 65535.0
    q = torch.round((x - lo) / scale)
    return q * scale + lo


def load_clean(task, ckpt, device, **kw):
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = CleanTask(task, state["args"].get("level", "M"), **kw).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def eval_image(task, args, device):
    """imgr (PSNR) and imgc (accuracy) on CIFAR-10"""
    _, test = cifar10(args.data, args.batch_size, 0, augment=False)
    model = None
    if task == "imgc":
        model = load_clean("imgc", args.ckpt, device, num_classes=10)

    imgs, labels = [], []
    for x, y in test:
        imgs.append(x)
        labels.append(y)
        if sum(t.size(0) for t in imgs) >= args.limit:
            break
    imgs = torch.cat(imgs)[: args.limit]
    labels = torch.cat(labels)[: args.limit]
    arrs = (imgs.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)

    print(f"profiling JPEG on {len(arrs)} images...", flush=True)
    profiles = [jpeg_profile(a) for a in arrs]
    floor = min(p[0][0] for p in profiles)
    print(f"smallest JPEG codestream over the set: {floor} bytes "
          f"({math.ceil(floor * 8 / 1)} channel uses needed)", flush=True)

    results = {}
    for budget in BUDGETS:
        nbytes = payload_bytes(budget)
        picked = [best_fitting(p, nbytes) for p in profiles]
        feasible = sum(p is not None for p in picked) / len(picked)

        dec = np.stack([p[1] if p is not None else
                        np.full_like(arrs[0], 128) for p in picked])
        dec_t = torch.from_numpy(dec).permute(0, 3, 1, 2).float().div(255.0)

        per_snr = {}
        for snr in protocol.SNR_TEST:
            if not link_delivers(snr):
                got = torch.full_like(dec_t, 128 / 255.0)
            else:
                got = dec_t
            if task == "imgr":
                per_snr[snr] = psnr(got.to(device), imgs.to(device)).item()
            else:
                preds = []
                for i in range(0, got.size(0), args.batch_size):
                    preds.append(model(got[i:i + args.batch_size].to(device)))
                per_snr[snr] = accuracy(torch.cat(preds),
                                        labels.to(device)).item()
        results[budget] = {"feasible_fraction": feasible,
                           "payload_bytes": nbytes,
                           "per_snr": per_snr}
        print(f"  {budget:7d} uses ({nbytes:6d} B): feasible {feasible*100:5.1f}%  "
              f"low {per_snr[protocol.SNR_LOW]:.4f}  "
              f"high {per_snr[protocol.SNR_HIGH]:.4f}", flush=True)
    return results


@torch.no_grad()
def eval_text(task, args, device):
    loader = europarl if task == "textr" else sst2
    _, test, vocabulary = loader(args.data, args.batch_size, 0)
    model = None
    if task == "textc":
        model = load_clean("textc", args.ckpt, device,
                           vocab_size=len(vocabulary), max_len=32)

    ids, labels = [], []
    for a, _, y in test:
        ids.append(a)
        labels.append(y)
    ids = torch.cat(ids)[: args.limit]
    labels = torch.cat(labels)[: args.limit]

    sizes, tokens = [], []
    for row in ids:
        toks = [int(i) for i in row if int(i) not in (PAD, END) and int(i) != 1]
        words = [vocabulary.itos[i] for i in toks]
        sizes.append(len(detokenize(words).encode("utf-8")))
        tokens.append(toks)
    sizes = np.array(sizes)
    print(f"UTF-8 sentence bytes: median {np.median(sizes):.0f}  "
          f"p95 {np.percentile(sizes, 95):.0f}  max {sizes.max()}", flush=True)

    results = {}
    for budget in BUDGETS:
        nbytes = payload_bytes(budget)
        fits = torch.from_numpy(sizes <= nbytes)
        per_snr = {}
        for snr in protocol.SNR_TEST:
            got = fits & bool(link_delivers(snr))
            if task == "textr":
                # a delivered sentence is lossless: BLEU is 1 or 0
                hyps = [tokens[i] if got[i] else [] for i in range(len(tokens))]
                per_snr[snr] = corpus_bleu(hyps, tokens)
            else:
                arrived = ids.clone()
                arrived[~got] = PAD
                preds = []
                for i in range(0, arrived.size(0), args.batch_size):
                    preds.append(model(arrived[i:i + args.batch_size].to(device)))
                per_snr[snr] = accuracy(torch.cat(preds), labels.to(device)).item()
        results[budget] = {"feasible_fraction": float(fits.float().mean()),
                           "payload_bytes": nbytes, "per_snr": per_snr}
        print(f"  {budget:7d} uses ({nbytes:6d} B): feasible "
              f"{float(fits.float().mean())*100:5.1f}%  "
              f"low {per_snr[protocol.SNR_LOW]:.4f}  "
              f"high {per_snr[protocol.SNR_HIGH]:.4f}", flush=True)
    return results


@torch.no_grad()
def eval_msa(args, device):
    """CMU-MOSEI sentiment: 16-bit PCM over the tri-modal feature frames"""
    _, test, dims = mosei(args.data, args.batch_size, 0)
    model = load_clean("msa", args.ckpt, device, mosei_dims=dims)

    T, A, V, Y = [], [], [], []
    for t, a, v, y in test:
        T.append(t); A.append(a); V.append(v); Y.append(y)
    T, A, V, Y = (torch.cat(x) for x in (T, A, V, Y))
    per_sample_values = T[0].numel() + A[0].numel() + V[0].numel()
    need = pcm16_bytes(per_sample_values)
    print(f"per-utterance 16-bit PCM payload: {need} bytes "
          f"({need * 8} bits -> {need * 8} channel uses at rate 1/2)", flush=True)

    quant = tuple(pcm16_roundtrip(x) for x in (T, A, V))

    results = {}
    for budget in BUDGETS:
        nbytes = payload_bytes(budget)
        fits = need <= nbytes
        per_snr = {}
        for snr in protocol.SNR_TEST:
            got = fits and link_delivers(snr)
            src = quant if got else tuple(torch.zeros_like(x) for x in (T, A, V))
            preds = []
            for i in range(0, T.size(0), args.batch_size):
                sl = tuple(x[i:i + args.batch_size].to(device) for x in src)
                preds.append(model(sl))
            per_snr[snr] = mosei_binary_accuracy(torch.cat(preds),
                                                 Y.to(device)).item()
        results[budget] = {"feasible_fraction": float(fits),
                           "payload_bytes": nbytes, "per_snr": per_snr}
        print(f"  {budget:7d} uses ({nbytes:6d} B): feasible {fits}  "
              f"low {per_snr[protocol.SNR_LOW]:.4f}  "
              f"high {per_snr[protocol.SNR_HIGH]:.4f}", flush=True)
    return results


@torch.no_grad()
def eval_vqa(args, device):
    """VQAv2: JPEG image + UTF-8 question over one shared budget"""
    _, test, meta = vqa(args.data, args.batch_size, 2)
    model = load_clean("vqa", args.ckpt, device,
                       vocab_size=len(meta["qvocab_itos"]),
                       num_answers=meta["num_answers"], max_len=meta["q_len"])
    itos = meta["qvocab_itos"]

    imgs, qs, ai, ac = [], [], [], []
    for img, q, _, a_i, a_c in test:
        imgs.append(img); qs.append(q); ai.append(a_i); ac.append(a_c)
        if sum(t.size(0) for t in imgs) >= args.limit:
            break
    imgs = torch.cat(imgs)[: args.limit]
    qs = torch.cat(qs)[: args.limit]
    ai = torch.cat(ai)[: args.limit]
    ac = torch.cat(ac)[: args.limit]

    arrs = imgs.permute(0, 2, 3, 1).numpy()
    print(f"profiling JPEG on {len(arrs)} VQA images (96x96)...", flush=True)
    profiles = [jpeg_profile(a) for a in arrs]

    q_bytes = np.array([
        len(detokenize([itos[int(i)] for i in row
                        if int(i) not in (PAD, END, 1)]).encode("utf-8"))
        for row in qs])

    from common.metrics import vqa_accuracy
    results = {}
    for budget in BUDGETS:
        nbytes = payload_bytes(budget)
        # question bytes first, the image gets the rest
        img_budget = nbytes - q_bytes
        picked = [best_fitting(profiles[i], int(img_budget[i]))
                  for i in range(len(profiles))]
        q_ok = torch.from_numpy(q_bytes <= nbytes)
        feasible = float(np.mean([p is not None for p in picked]))

        dec = np.stack([p[1] if p is not None else
                        np.full_like(arrs[0], 128) for p in picked])
        dec_t = torch.from_numpy(dec).permute(0, 3, 1, 2).float().div(255.0)

        per_snr = {}
        for snr in protocol.SNR_TEST:
            up = bool(link_delivers(snr))
            got_img = dec_t if up else torch.full_like(dec_t, 128 / 255.0)
            got_q = qs.clone()
            if not up:
                got_q[:] = PAD
            else:
                got_q[~q_ok] = PAD
            preds = []
            for i in range(0, got_img.size(0), args.batch_size):
                preds.append(model((got_img[i:i + args.batch_size].to(device),
                                    got_q[i:i + args.batch_size].to(device))))
            per_snr[snr] = vqa_accuracy(torch.cat(preds).argmax(-1),
                                        ai.to(device), ac.to(device)).item()
        results[budget] = {"feasible_fraction": feasible,
                           "payload_bytes": nbytes, "per_snr": per_snr}
        print(f"  {budget:7d} uses ({nbytes:6d} B): image feasible "
              f"{feasible*100:5.1f}%  low {per_snr[protocol.SNR_LOW]:.4f}  "
              f"high {per_snr[protocol.SNR_HIGH]:.4f}", flush=True)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["imgc", "imgr", "textc", "textr",
                                      "msa", "vqa"], required=True)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs/sscc")
    p.add_argument("--ckpt", default=None,
                   help="frozen receiver-side task network (train_receiver.py)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--limit", type=int, default=10000)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    thr = decoding_threshold_db()
    print(f"[sscc:{args.task}] rate-1/2 QPSK decoding threshold {thr:+.2f} dB "
          f"-> link is down at SNR in "
          f"{[s for s in protocol.SNR_TEST if s < thr]}", flush=True)

    if args.task in ("imgc", "imgr"):
        res = eval_image(args.task, args, device)
    elif args.task in ("textc", "textr"):
        res = eval_text(args.task, args, device)
    elif args.task == "msa":
        res = eval_msa(args, device)
    else:
        res = eval_vqa(args, device)

    blob = {"task": args.task, "method": "SSCC",
            "threshold_db": thr, "budgets": BUDGETS,
            "snr_test": protocol.SNR_TEST,
            "source_coding": {"imgc": "JPEG", "imgr": "JPEG",
                              "textc": "UTF-8", "textr": "UTF-8",
                              "msa": "16-bit PCM",
                              "vqa": "JPEG + UTF-8"}[args.task],
            "channel_coding": "rate-1/2, QPSK",
            "results": {str(k): v for k, v in res.items()}}
    path = os.path.join(args.out, f"sscc_{args.task}.json")
    with open(path, "w") as f:
        json.dump(blob, f, indent=2, default=str)
    print(f"[sscc:{args.task}] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
