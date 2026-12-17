"""Data loaders."""

import os

import torch
import torch.multiprocessing
from torch.utils.data import DataLoader, Dataset

# /dev/shm is often only 64 MB in containers
torch.multiprocessing.set_sharing_strategy("file_system")
from torchvision import datasets as tvd
from torchvision import transforms

from common.text import SST2, Vocab, read_europarl, read_sst2

DATA_ROOT = "./data"


def cifar10(root=DATA_ROOT, batch_size=128, workers=8, augment=True):
    train_tf = transforms.Compose(
        ([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
         if augment else []) + [transforms.ToTensor()])
    test_tf = transforms.ToTensor()

    train = tvd.CIFAR10(root, train=True, download=False, transform=train_tf)
    test = tvd.CIFAR10(root, train=False, download=False, transform=test_tf)
    return (
        DataLoader(train, batch_size, shuffle=True, num_workers=workers,
                   pin_memory=True, drop_last=True, persistent_workers=workers > 0),
        DataLoader(test, batch_size, shuffle=False, num_workers=workers,
                   pin_memory=True, persistent_workers=workers > 0),
    )


def sst2(root=DATA_ROOT, batch_size=128, workers=4, max_len=32):
    train_rows, dev_rows = read_sst2(root)

    cache = os.path.join(root, "sst2", f"vocab_min2.txt")
    if os.path.exists(cache):
        vocab = Vocab.load(cache)
    else:
        vocab = Vocab.build([s for s, _ in train_rows])
        vocab.save(cache)

    train = SST2(train_rows, vocab, max_len)
    test = SST2(dev_rows, vocab, max_len)
    return (
        DataLoader(train, batch_size, shuffle=True, num_workers=workers,
                   pin_memory=True, drop_last=True, persistent_workers=workers > 0),
        DataLoader(test, batch_size, shuffle=False, num_workers=workers,
                   pin_memory=True, persistent_workers=workers > 0),
        vocab,
    )


def europarl(root=DATA_ROOT, batch_size=128, workers=4, max_len=32,
             min_freq=5):
    train_rows, dev_rows = read_europarl(root)

    cache = os.path.join(root, "europarl", f"vocab_min{min_freq}.txt")
    if os.path.exists(cache):
        vocab = Vocab.load(cache)
    else:
        vocab = Vocab.build([s for s, _ in train_rows], min_freq=min_freq)
        vocab.save(cache)

    train = SST2(train_rows, vocab, max_len)
    test = SST2(dev_rows, vocab, max_len)
    return (
        DataLoader(train, batch_size, shuffle=True, num_workers=workers,
                   pin_memory=True, drop_last=True, persistent_workers=workers > 0),
        DataLoader(test, batch_size, shuffle=False, num_workers=workers,
                   pin_memory=True, persistent_workers=workers > 0),
        vocab,
    )


class MOSEI(Dataset):
    """Aligned CMU-MOSEI, 50 steps of text, audio and video"""

    def __init__(self, path, split):
        import pickle
        with open(path, "rb") as f:
            blob = pickle.load(f)
        d = blob[split]

        def pick(*names):
            for n in names:
                if n in d:
                    return torch.as_tensor(d[n]).float()
            raise KeyError(f"none of {names} in MOSEI['{split}'] "
                           f"(has {sorted(d.keys())})")

        self.text = pick("text", "text_bert", "language")
        self.audio = pick("audio", "acoustic")
        self.vision = pick("vision", "video", "visual")

        if self.text.dim() == 3 and self.text.size(1) == 3 and "text" not in d:
            self.text = self.text.permute(0, 2, 1)

        self.label = pick("regression_labels", "labels", "annotations").view(-1)

        # a few utterances have non-finite features
        for t in (self.text, self.audio, self.vision):
            torch.nan_to_num_(t, nan=0.0, posinf=0.0, neginf=0.0)

    def dims(self):
        return self.text.size(-1), self.audio.size(-1), self.vision.size(-1)

    def __len__(self):
        return self.label.size(0)

    def __getitem__(self, i):
        return self.text[i], self.audio[i], self.vision[i], self.label[i]


def mosei(root=DATA_ROOT, batch_size=64, workers=4):
    path = os.path.join(root, "mosei", "aligned_50.pkl")
    train = MOSEI(path, "train")
    test = MOSEI(path, "test")
    return (
        DataLoader(train, batch_size, shuffle=True, num_workers=workers,
                   pin_memory=True, drop_last=True, persistent_workers=workers > 0),
        DataLoader(test, batch_size, shuffle=False, num_workers=workers,
                   pin_memory=True, persistent_workers=workers > 0),
        train.dims(),
    )


class VQA(Dataset):
    def __init__(self, cache, images, index):
        self.q = cache["q"]
        self.qlen = cache["qlen"]
        self.ans_idx = cache["ans_idx"]
        self.ans_cnt = cache["ans_cnt"]
        self.images = images
        self.rows = torch.tensor([index[int(i)] for i in cache["img_id"]],
                                 dtype=torch.long)

    def __len__(self):
        return self.q.size(0)

    def __getitem__(self, i):
        return (self.images[self.rows[i]], self.q[i], self.qlen[i],
                self.ans_idx[i], self.ans_cnt[i])


def vqa(root=DATA_ROOT, batch_size=64, workers=8):
    base = os.path.join(root, "vqa")
    meta = torch.load(os.path.join(base, "vqa_meta.pt"), weights_only=False)

    loaders = []
    for split, coco in (("train", "train2014"), ("test", "val2014")):
        cache = torch.load(os.path.join(base, f"vqa_{split}.pt"), weights_only=False)
        packed = torch.load(os.path.join(base, f"{coco}_96.pt"), weights_only=False)
        ds = VQA(cache, packed["images"], packed["index"])
        loaders.append(DataLoader(
            ds, batch_size, shuffle=(split == "train"), num_workers=workers,
            pin_memory=True, drop_last=(split == "train"),
            persistent_workers=workers > 0))
    return loaders[0], loaders[1], meta
