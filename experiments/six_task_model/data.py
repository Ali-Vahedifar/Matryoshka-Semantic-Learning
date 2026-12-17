"""Data for the second six-task model."""

import os
import pickle
import random

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from fiveg.models.bert_data import MAX_LEN, _tok, read_sst2_sentences
from common.text import read_europarl, read_sst2

DATA = "data"
CLS, SEP, BERT_PAD = 101, 102, 0


class _Items(Dataset):
    def __init__(self, n, get):
        self.n, self.get = n, get

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.get(i)


def _stack(v):
    if v[0] is None:
        return None
    if isinstance(v[0], tuple):
        return tuple(_stack(list(z)) for z in zip(*v))
    return torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v)


def _collate(items):
    xs, ts, es = zip(*items)
    return _stack(list(xs)), _stack(list(ts)), _stack(list(es))


def _dl(ds, batch, train, workers=0):
    return DataLoader(ds, batch, shuffle=train, num_workers=workers, pin_memory=True,
                      drop_last=train, collate_fn=_collate, persistent_workers=workers > 0)


def _subset(n, frac, seed):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    k = int(round(frac * n))
    return sorted(idx[k:]), sorted(idx[:k])  # (train, val)


def _cifar(task, batch, workers):
    aug = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                              transforms.ToTensor()])
    plain = transforms.ToTensor()
    tr = datasets.CIFAR10(DATA, train=True, download=False, transform=aug)
    va = datasets.CIFAR10(DATA, train=True, download=False, transform=plain)
    te = datasets.CIFAR10(DATA, train=False, download=False, transform=plain)

    def item(ds, off=0):
        def get(i):
            x, y = ds[i + off]
            return (x,), (y if task == "imgc" else x), None
        return get
    return {"train": _dl(_Items(45000, item(tr)), batch, True, workers),
            "val": _dl(_Items(5000, item(va, 45000)), batch, False),
            "test": _dl(_Items(len(te), item(te)), batch, False)}


def _text(task, batch, textr_data="sst2s"):
    if task == "textc":
        rows, name = read_sst2(DATA), task
    elif textr_data == "sst2s":
        rows, name = read_sst2_sentences(DATA), "textr_sst2s"
    else:
        rows, name = read_europarl(DATA), task
    out = {}
    tr_ids, tr_mask = _tok(f"{name}_train", [s for s, _ in rows[0]], MAX_LEN[task])
    te_ids, te_mask = _tok(f"{name}_test", [s for s, _ in rows[1]], MAX_LEN[task])
    tr_lab = torch.tensor([int(y) for _, y in rows[0]])
    te_lab = torch.tensor([int(y) for _, y in rows[1]])
    n = tr_ids.size(0)
    if task == "textc":
        tr_idx, va_idx = _subset(n, 0.03, seed=0)
    elif textr_data == "sst2s":
        tr_idx, va_idx = _subset(n, 0.05, seed=0)
    else:
        tr_idx, va_idx = list(range(n - 5000)), list(range(n - 5000, n))

    def item(ids, mask, lab, idx):
        def get(i):
            j = idx[i]
            return ((ids[j], mask[j]),), (lab[j] if task == "textc" else ids[j]), None
        return get
    out["train"] = _dl(_Items(len(tr_idx), item(tr_ids, tr_mask, tr_lab, tr_idx)), batch, True)
    out["val"] = _dl(_Items(len(va_idx), item(tr_ids, tr_mask, tr_lab, va_idx)), batch, False)
    out["test"] = _dl(_Items(te_ids.size(0), item(te_ids, te_mask, te_lab, list(range(te_ids.size(0))))),
                      batch, False)
    return out


def _msa(batch):
    with open(os.path.join(DATA, "mosei", "aligned_50.pkl"), "rb") as f:
        blob = pickle.load(f)
    out = {}
    for name, split in (("train", "train"), ("val", "valid"), ("test", "test")):
        d = blob[split]
        tb = torch.as_tensor(d["text_bert"]).long()  # [N, 3, 50]: ids, mask, type
        aud = torch.nan_to_num(torch.as_tensor(d["audio"]).float(), 0.0, 0.0, 0.0)
        vis = torch.nan_to_num(torch.as_tensor(d["vision"]).float(), 0.0, 0.0, 0.0)
        lab = torch.as_tensor(d["regression_labels"]).float().view(-1)
        get = lambda i, t=tb, a=aud, v=vis, l=lab: (((t[i, 0], t[i, 1]), a[i], v[i]), l[i], None)
        out[name] = _dl(_Items(lab.numel(), get), batch, name == "train")
    return out


def _vqa(batch):
    from common.datasets import VQA
    base = os.path.join(DATA, "vqa")
    meta = torch.load(os.path.join(base, "vqa_meta.pt"), weights_only=False)
    out = {}
    for split, coco in (("train", "train2014"), ("test", "val2014")):
        cache = torch.load(os.path.join(base, f"vqa_{split}.pt"), weights_only=False)
        packed = torch.load(os.path.join(base, f"{coco}_96.pt"), weights_only=False)
        ds = VQA(cache, packed["images"], packed["index"])
        ids, mask = _tok(f"vqa_{split}", None, MAX_LEN["vqa"])

        def item(idx, d=ds, a=ids, m=mask):
            def get(i):
                j = idx[i]
                img, _, _, ai, ac = d[j]
                return (img, (a[j], m[j])), None, (ai, ac)
            return get
        if split == "train":
            imgs = sorted(set(cache["img_id"].tolist()))
            random.Random(0).shuffle(imgs)
            held = set(imgs[:int(round(0.02 * len(imgs)))])
            is_val = torch.tensor([int(i) in held for i in cache["img_id"].tolist()])
            tr_idx = torch.nonzero(~is_val).view(-1).tolist()
            va_idx = torch.nonzero(is_val).view(-1).tolist()
            out["train"] = _dl(_Items(len(tr_idx), item(tr_idx)), batch, True)
            out["val"] = _dl(_Items(len(va_idx), item(va_idx)), batch, False)
        else:
            out["test"] = _dl(_Items(len(ds), item(list(range(len(ds))))), batch, False)
    return out, meta["num_answers"]


def splits(task, batch=50, workers=4, textr_data="sst2s"):
    """-> ({"train", "val", "test"} loaders, meta)"""
    if task in ("imgc", "imgr"):
        return _cifar(task, batch, workers), {}
    if task in ("textc", "textr"):
        return _text(task, batch, textr_data), {}
    if task == "msa":
        return _msa(batch), {}
    if task == "vqa":
        d, n = _vqa(batch)
        return d, {"num_answers": n}
    raise AssertionError(task)
