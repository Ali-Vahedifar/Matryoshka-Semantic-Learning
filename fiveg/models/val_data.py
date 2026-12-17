"""Validation splits taken from the training data."""

import os
import random

from torch.utils.data import DataLoader

from common.datasets import DATA_ROOT, MOSEI, SST2
from common.tasks import build_data
from common.text import read_sst2

N_VAL, MIN_WORDS, KGRAM, SEED = 600, 15, 4, 0
N_VAL_IMG = 5000


def grams(sentence):
    w = sentence.split()
    return {tuple(w[i:i + KGRAM]) for i in range(len(w) - KGRAM + 1)}


def split_sst2(root):
    """-> (train_rows, val_rows), no KGRAM shared between them"""
    rows = read_sst2(root)[0]
    long_rows = sorted({r for r in rows if len(r[0].split()) >= MIN_WORDS})
    random.Random(SEED).shuffle(long_rows)
    val, taken = [], set()
    for r in long_rows:
        g = grams(r[0])
        if len(val) < N_VAL and not g & taken:
            val.append(r)
            taken |= g
    train = [r for r in rows if not grams(r[0]) & taken]
    return train, val


def val_data(task, args):
    tr, _, kw = build_data(task, args)
    root = getattr(args, "data", DATA_ROOT)
    if task == "msa":
        val = MOSEI(os.path.join(root, "mosei", "aligned_50.pkl"), "valid")
    elif task == "textc":
        train_rows, val_rows = split_sst2(root)
        val = SST2(val_rows, kw["_vocab"], 32)
        tr = DataLoader(SST2(train_rows, kw["_vocab"], 32), args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.workers > 0)
    elif task == "imgr":
        # CIFAR-10: hold out the last N_VAL_IMG training images
        import torch
        from torch.utils.data import Subset
        from torchvision import datasets as tvd, transforms
        full = tr.dataset
        idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED)).tolist()
        tr = DataLoader(Subset(full, idx[N_VAL_IMG:]), args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.workers > 0)
        val = Subset(tvd.CIFAR10(root, train=True, download=False, transform=transforms.ToTensor()),
                     idx[:N_VAL_IMG])
    else:
        raise AssertionError(task)
    return tr, DataLoader(val, args.batch_size, shuffle=False, num_workers=args.workers,
                          pin_memory=True, persistent_workers=args.workers > 0), kw
