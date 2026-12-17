"""Turn the VQAv2 JSON files into tensors.

    python -m scripts.data.prep_vqa
"""

import json
import os
from collections import Counter

import torch

from common.text import Vocab

BASE = os.path.join("data", "vqa")
NUM_ANSWERS = 3129  # the usual VQAv2 answer-vocabulary size
Q_LEN = 16
MAX_ANN = 10  # annotators per question


def load(split):
    q = json.load(open(f"{BASE}/v2_OpenEnded_mscoco_{split}_questions.json"))
    a = json.load(open(f"{BASE}/v2_mscoco_{split}_annotations.json"))
    ann = {x["question_id"]: x for x in a["annotations"]}
    return q["questions"], ann


def tensorise(questions, ann, qvocab, avocab):
    n = len(questions)
    q_ids = torch.zeros(n, Q_LEN, dtype=torch.long)
    q_len = torch.zeros(n, dtype=torch.long)
    img_id = torch.zeros(n, dtype=torch.long)
    ans_idx = torch.full((n, MAX_ANN), -1, dtype=torch.long)
    ans_cnt = torch.zeros(n, MAX_ANN, dtype=torch.float)

    for i, qq in enumerate(questions):
        ids, ln = qvocab.encode(qq["question"], Q_LEN)
        q_ids[i] = ids
        q_len[i] = ln
        img_id[i] = qq["image_id"]

        counts = Counter(x["answer"] for x in ann[qq["question_id"]]["answers"])
        for k, (a, c) in enumerate(counts.most_common(MAX_ANN)):
            if a in avocab:
                ans_idx[i, k] = avocab[a]
                ans_cnt[i, k] = c

    return {"q": q_ids, "qlen": q_len, "img_id": img_id,
            "ans_idx": ans_idx, "ans_cnt": ans_cnt}


def main():
    train_q, train_a = load("train2014")
    val_q, val_a = load("val2014")
    print(f"questions: train {len(train_q)}  val {len(val_q)}")

    freq = Counter(x["multiple_choice_answer"] for x in train_a.values())
    answers = [a for a, _ in freq.most_common(NUM_ANSWERS)]
    avocab = {a: i for i, a in enumerate(answers)}
    covered = sum(c for a, c in freq.items() if a in avocab) / sum(freq.values())
    print(f"answer vocab {len(answers)} covers {covered*100:.1f}% of train answers")

    qvocab = Vocab.build([q["question"] for q in train_q], min_freq=3)
    print(f"question vocab {len(qvocab)}")

    torch.save({"answers": answers, "qvocab_itos": qvocab.itos,
                "num_answers": len(answers), "q_len": Q_LEN},
               f"{BASE}/vqa_meta.pt")

    for name, qs, an in (("train", train_q, train_a), ("test", val_q, val_a)):
        cache = tensorise(qs, an, qvocab, avocab)
        torch.save(cache, f"{BASE}/vqa_{name}.pt")
        hit = (cache["ans_idx"] >= 0).any(dim=1).float().mean()
        print(f"{name}: {cache['q'].size(0)} questions, "
              f"{hit*100:.1f}% have an in-vocabulary answer")


if __name__ == "__main__":
    main()
