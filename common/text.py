"""Word vocabulary, SST-2 and Europarl."""

import os
import re

import torch

PAD, START, END, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]

MAX_LEN = 32  # tokens, including <start> and <end>
MIN_FREQ = 2  # rarer words become <unk>

_TOKEN_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9']")


def tokenize(sentence):
    return _TOKEN_RE.findall(sentence.lower().strip())


def detokenize(tokens):
    out = " ".join(tokens)
    return re.sub(r" ([^\w\s])", r"\1", out)


class Vocab:
    def __init__(self, itos):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, sentences, min_freq=MIN_FREQ):
        from collections import Counter
        freq = Counter()
        for s in sentences:
            freq.update(tokenize(s))
        words = sorted([w for w, c in freq.items() if c >= min_freq])
        return cls(SPECIALS + words)

    def encode(self, sentence, max_len=MAX_LEN):
        """<start> words <end>, padded, and the length"""
        ids = [self.stoi.get(w, UNK) for w in tokenize(sentence)]
        ids = ids[: max_len - 2]
        ids = [START] + ids + [END]
        n = len(ids)
        ids = ids + [PAD] * (max_len - n)
        return torch.tensor(ids, dtype=torch.long), n

    def decode(self, ids):
        return detokenize([self.itos[int(i)] for i in ids])

    def save(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.itos))

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(f.read().split("\n"))


def read_sst2(root):
    def rows(path, labelled=True):
        out = []
        with open(path) as f:
            next(f)
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                if labelled:
                    sent, lab = line.rsplit("\t", 1)
                    out.append((sent.strip(), int(lab)))
        return out

    base = os.path.join(root, "sst2", "SST-2")
    return rows(os.path.join(base, "train.tsv")), rows(os.path.join(base, "dev.tsv"))


class SST2(torch.utils.data.Dataset):
    def __init__(self, rows, vocab, max_len=MAX_LEN):
        self.vocab = vocab
        self.max_len = max_len
        self.ids = torch.zeros(len(rows), max_len, dtype=torch.long)
        self.lens = torch.zeros(len(rows), dtype=torch.long)
        self.labels = torch.zeros(len(rows), dtype=torch.long)
        for i, (sent, lab) in enumerate(rows):
            ids, n = vocab.encode(sent, max_len)
            self.ids[i] = ids
            self.lens[i] = n
            self.labels[i] = lab

    def __len__(self):
        return self.ids.size(0)

    def __getitem__(self, i):
        return self.ids[i], self.lens[i], self.labels[i]


EUROPARL_MIN_TOK = 4  # as in DeepSC
EUROPARL_MAX_TOK = 30
EUROPARL_TRAIN = 300_000  # subsampled; see the note below
EUROPARL_TEST = 5_000


def read_europarl(root, n_train=EUROPARL_TRAIN, n_test=EUROPARL_TEST, seed=0):
    """Sentences of 4 to 30 words, split by a fixed seed"""
    import random

    path = os.path.join(root, "europarl", "europarl-v7.de-en.en")
    keep = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("<"):
                continue
            n = len(tokenize(line))
            if EUROPARL_MIN_TOK <= n <= EUROPARL_MAX_TOK:
                keep.append(line)

    rng = random.Random(seed)
    rng.shuffle(keep)
    need = n_train + n_test
    assert len(keep) >= need, f"only {len(keep)} usable sentences, need {need}"
    train = [(s, 0) for s in keep[:n_train]]
    test = [(s, 0) for s in keep[n_train:need]]
    return train, test
