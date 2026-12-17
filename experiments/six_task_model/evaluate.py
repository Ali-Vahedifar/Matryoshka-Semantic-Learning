"""Test the second six-task model and the unified U-DeepSC.

    python -m experiments.six_task_model.evaluate
"""

import json
import os

import torch

from experiments.six_task_model.data import splits
from experiments.six_task_model.train import TextrBLEU, UnifiedMSL, evaluate
from fiveg.models import train_udeepsc_unified as UT
from fiveg.models.bert_data import loaders, tokenizer
from fiveg.models.udeepsc_unified import UDeepSC

TASKS = ("imgc", "imgr", "textc", "textr", "msa", "vqa")
SNRS = [-6.0, -4.0, 12.0]
VQA_BATCHES = 200  # x 50 = 10,000 questions
dev = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    out = {"snrs": SNRS, "vqa_items": VQA_BATCHES * 50, "msl": {}, "udeepsc": None}

    data = {t: splits(t, 50, 4, "sst2s")[0]["test"] for t in TASKS}
    bleu = TextrBLEU("sst2s")
    for s in (0, 1, 2):
        ck = torch.load(f"runs/msl/msl_unified_paper_s{s}/best.pt", map_location="cpu", weights_only=False)
        model = UnifiedMSL(G=8, num_answers=ck["num_answers"]).to(dev)
        model.load_state_dict(ck["model"])
        r = {}
        for t in TASKS:
            res = evaluate(model, t, data[t], dev, SNRS, [model.G], num_answers=ck["num_answers"], bleu=bleu,
                           max_batches=VQA_BATCHES if t == "vqa" else None)
            r[t] = {str(snr): res[snr][model.G] for snr in SNRS}
        out["msl"][f"s{s}"] = {"epoch": ck["epoch"], "scores": r}
        print(f"MSL s{s} (epoch {ck['epoch'] + 1}): " + "  ".join(
            f"{t} " + "/".join(f"{r[t][str(x)]:.3f}" for x in SNRS) for t in TASKS), flush=True)
        del model
        torch.cuda.empty_cache()

    ck = torch.load("runs/udeepsc/udeepsc_unified_200ep/last.pt", map_location="cpu", weights_only=False)
    model = UDeepSC(ck["num_answers"], tokenizer().vocab_size).to(dev)
    model.load_state_dict(ck["model"])
    ubleu = UT.TextrBLEU("sst2s")
    r = {}
    for t in TASKS:
        _, te, _ = loaders(t, 50, 0, textr_data="sst2s")
        res = UT.evaluate(model, t, te, dev, SNRS, ck["num_answers"], ubleu,
                          VQA_BATCHES if t == "vqa" else None)
        r[t] = {str(snr): res[snr] for snr in SNRS}
    out["udeepsc"] = {"scores": r}
    print("U-DeepSC: " + "  ".join(f"{t} " + "/".join(f"{r[t][str(x)]:.3f}" for x in SNRS) for t in TASKS), flush=True)
    os.makedirs("results/six_task_model", exist_ok=True)
    json.dump(out, open("results/six_task_model/unified_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
