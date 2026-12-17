"""Test the six-task MSL.

    python -m fiveg.models.eval_msl_unified
"""

import json
import math
import os

import torch

from MSL.eval_msl import load
from MSL.evaluate import evaluate

RUN = "runs/msl/msl_unified_G10"
SNRS = [-6.0, -4.0, 12.0]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    out = {"snrs": SNRS}
    for which in ("best", "last"):
        model, args, loaders, meta = load(os.path.join(RUN, f"{which}.pt"), dev)
        G, na = model.G, meta.get("num_answers")
        r = {}
        for task in args.tasks.split(","):
            test = loaders[task][1]
            cap = math.ceil(10000 / test.batch_size) if task == "vqa" else None
            res = evaluate(model, task, test, dev, SNRS, args.channel, erase_p=0.0, levels=[G], num_answers=na,
                           eval_batches=cap, bleu_batches=None, seed=1234, cfg=args)
            r[task] = {str(s): res[s][G] for s in SNRS}
            print(f"{which} {task}: " + " / ".join(f"{r[task][str(s)]:.3f}" for s in SNRS), flush=True)
        out[which] = r
        del model
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(RUN, "test_eval.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
