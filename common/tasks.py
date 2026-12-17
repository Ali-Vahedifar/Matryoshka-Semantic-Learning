"""What each task loads, compares and scores."""

import torch.nn.functional as F

from common.datasets import cifar10, europarl, mosei, sst2, vqa
from common.metrics import (accuracy, corpus_bleu, ids_to_tokens,
                            mosei_binary_accuracy, psnr, vqa_accuracy,
                            vqa_soft_targets)
from common.text import END, PAD

TASKS = ("imgc", "imgr", "textc", "textr", "msa", "vqa")

TASK_METRIC = {"imgc": "acc", "imgr": "psnr_db", "textc": "acc",
               "textr": "bleu", "msa": "acc", "vqa": "acc"}

HIGHER_IS_BETTER = {t: True for t in TASKS}


def build_data(task, args):
    """Train loader, test loader, model arguments"""
    if task in ("imgc", "imgr"):
        tr, te = cifar10(args.data, args.batch_size, args.workers)
        return tr, te, {"num_classes": 10}
    if task == "textc":
        tr, te, vocab = sst2(args.data, args.batch_size, args.workers)
        return tr, te, {"vocab_size": len(vocab), "max_len": 32, "_vocab": vocab}
    if task == "textr":
        # Europarl, not SST-2: SST-2 trains on phrases but tests on sentences
        tr, te, vocab = europarl(args.data, args.batch_size, args.workers)
        return tr, te, {"vocab_size": len(vocab), "max_len": 32, "_vocab": vocab}
    if task == "msa":
        tr, te, dims = mosei(args.data, args.batch_size, args.workers)
        return tr, te, {"mosei_dims": dims}
    if task == "vqa":
        tr, te, meta = vqa(args.data, args.batch_size, args.workers)
        return tr, te, {"vocab_size": len(meta["qvocab_itos"]),
                        "num_answers": meta["num_answers"],
                        "max_len": meta["q_len"]}
    raise AssertionError(task)


def split_batch(task, batch, device, num_answers=None):
    """Batch -> (input, target, decoder input, extra for the metric)"""
    to = lambda t: t.to(device, non_blocking=True)

    if task == "imgc":
        x, y = batch
        return to(x), to(y), None, None
    if task == "imgr":
        x, _ = batch
        x = to(x)
        return x, x, None, None
    if task == "textc":
        ids, _, y = batch
        return to(ids), to(y), None, None
    if task == "textr":
        ids, _, _ = batch
        ids = to(ids)
        return ids, ids[:, 1:].contiguous(), ids[:, :-1].contiguous(), ids
    if task == "msa":
        t, a, v, y = batch
        return (to(t), to(a), to(v)), to(y), None, None
    if task == "vqa":
        img, q, _, ans_idx, ans_cnt = batch
        img, q = to(img).float().div_(255.0), to(q)
        ans_idx, ans_cnt = to(ans_idx), to(ans_cnt)
        return (img, q), vqa_soft_targets(ans_idx, ans_cnt, num_answers), \
            None, (ans_idx, ans_cnt)
    raise AssertionError(task)


def task_loss(output, target, task):
    if task == "imgr":
        return F.mse_loss(output, target)
    if task in ("imgc", "textc"):
        return F.cross_entropy(output, target)
    if task == "textr":
        return F.cross_entropy(output.reshape(-1, output.size(-1)),
                               target.reshape(-1), ignore_index=PAD)
    if task == "msa":
        return F.l1_loss(output, target)
    if task == "vqa":
        return F.binary_cross_entropy_with_logits(
            output, target, reduction="sum") / output.size(0)
    raise AssertionError(task)


def score_batch(output, target, task, extra=None):
    if task == "imgr":
        return psnr(output, target).item()
    if task == "msa":
        return mosei_binary_accuracy(output, target).item()
    if task == "vqa":
        return vqa_accuracy(output.argmax(-1), *extra).item()
    return accuracy(output, target).item()


def bleu_from_ids(hyp_ids, ref_ids):
    hyps = [ids_to_tokens(r, END, PAD) for r in hyp_ids]
    refs = [ids_to_tokens(r, END, PAD) for r in ref_ids]
    return corpus_bleu(hyps, refs)
