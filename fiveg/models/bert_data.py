"""BERT tokens and images for the unified U-DeepSC."""

import os
import pickle

# fast tokenizers + forked workers deadlock
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from common.text import read_europarl, read_sst2

DATA = "data"
CACHE = os.path.join(DATA, "bert_cache")
BERT = "prajjwal1/bert-small"
MAX_LEN = {"textc": 66, "textr": 66, "vqa": 24}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


SST2S_MIN_TOK = 10


def read_sst2_sentences(root=DATA, min_tok=SST2S_MIN_TOK):
    from common.text import tokenize
    tr, dev = read_sst2(root)
    return [r for r in tr if len(tokenize(r[0])) >= min_tok], dev


def tokenizer():
    from transformers import BertTokenizerFast
    return BertTokenizerFast.from_pretrained(BERT)


def _tok(name, sentences, max_len):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}_L{max_len}.pt")
    if os.path.exists(path):
        return torch.load(path)
    enc = tokenizer()(list(sentences), max_length=max_len, padding="max_length", truncation=True,
                      return_tensors="pt")
    out = (enc["input_ids"], enc["attention_mask"])
    torch.save(out, path)
    return out


class _Wrap(Dataset):
    """(x, target, extra) items from a function of the index"""

    def __init__(self, n, get):
        self.n, self.get = n, get

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.get(i)


def _collate(items):
    def stack(v):
        if v is None:
            return None
        if isinstance(v[0], tuple):
            return tuple(torch.stack(z) for z in zip(*v))
        return torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v)
    xs, ts, es = zip(*items)
    return stack(list(xs)), (None if ts[0] is None else stack(list(ts))), \
        (None if es[0] is None else stack(list(es)))


def _dl(ds, batch, workers, train):
    return DataLoader(ds, batch, shuffle=train, num_workers=workers, pin_memory=True, drop_last=train,
                      collate_fn=_collate, persistent_workers=workers > 0)


def loaders(task, batch=64, workers=4, textr_data="europarl"):
    """textr_data: "europarl" (default, the repo's) or "sst2s" (SST-2 rows of >= 10 words)"""
    if task in ("imgc", "imgr"):
        if task == "imgc":
            up = transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC)
            norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
            tr_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                        up, transforms.ToTensor(), norm])
            te_tf = transforms.Compose([up, transforms.ToTensor(), norm])
        else:
            tr_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                        transforms.ToTensor()])
            te_tf = transforms.ToTensor()
        out = []
        for train, tf in ((True, tr_tf), (False, te_tf)):
            base = datasets.CIFAR10(DATA, train=train, download=False, transform=tf)
            if task == "imgc":
                get = lambda i, b=base: (b[i][0], b[i][1], None)
            else:
                get = lambda i, b=base: (b[i][0], b[i][0], None)
            out.append(_dl(_Wrap(len(base), get), batch, workers if train else 0, train))
        return out[0], out[1], {}

    if task in ("textc", "textr"):
        if task == "textc":
            rows, name = read_sst2(DATA), task
        elif textr_data == "sst2s":
            rows, name = read_sst2_sentences(DATA), "textr_sst2s"
        else:
            rows, name = read_europarl(DATA), task
        out = []
        for split, data in zip(("train", "test"), rows):
            ids, mask = _tok(f"{name}_{split}", [s for s, _ in data], MAX_LEN[task])
            if task == "textc":
                lab = torch.tensor([int(y) for _, y in data])
                get = lambda i, a=ids, m=mask, l=lab: ((a[i], m[i]), l[i], None)
            else:
                get = lambda i, a=ids, m=mask: ((a[i], m[i]), a[i, 1:-1], None)
            # in memory, no workers: a fork after the tokenizer can deadlock
            out.append(_dl(_Wrap(len(data), get), batch, 0, split == "train"))
        return out[0], out[1], {"vocab_size": tokenizer().vocab_size}

    if task == "vqa":
        from common.datasets import VQA
        base = os.path.join(DATA, "vqa")
        meta = torch.load(os.path.join(base, "vqa_meta.pt"), weights_only=False)
        itos = meta["qvocab_itos"]
        out = []
        for split, coco in (("train", "train2014"), ("test", "val2014")):
            cache = torch.load(os.path.join(base, f"vqa_{split}.pt"), weights_only=False)
            packed = torch.load(os.path.join(base, f"{coco}_96.pt"), weights_only=False)
            ds = VQA(cache, packed["images"], packed["index"])
            words = [" ".join(itos[t] for t in row.tolist() if t > 3) for row in cache["q"]]
            ids, mask = _tok(f"vqa_{split}", words, MAX_LEN["vqa"])

            def get(i, d=ds, a=ids, m=mask):
                img, _, _, ai, ac = d[i]
                return (img, a[i], m[i]), None, (ai, ac)
            out.append(_dl(_Wrap(len(ds), get), batch, 0, split == "train"))
        return out[0], out[1], {"num_answers": meta["num_answers"]}

    if task == "msa":
        with open(os.path.join(DATA, "mosei", "aligned_50.pkl"), "rb") as f:
            blob = pickle.load(f)
        out = []
        for split in ("train", "test"):
            d = blob[split]
            tb = torch.as_tensor(d["text_bert"]).long()  # [N, 3, 50]: ids, mask, type
            aud = torch.nan_to_num(torch.as_tensor(d["audio"]).float(), 0.0, 0.0, 0.0)
            vis = torch.nan_to_num(torch.as_tensor(d["vision"]).float(), 0.0, 0.0, 0.0)
            lab = torch.as_tensor(d["regression_labels"]).float().view(-1)
            get = lambda i, t=tb, a=aud, v=vis, l=lab: ((t[i, 0], t[i, 1], a[i], v[i]), l[i], None)
            out.append(_dl(_Wrap(lab.numel(), get), batch, 0, split == "train"))
        return out[0], out[1], {}
    raise AssertionError(task)
