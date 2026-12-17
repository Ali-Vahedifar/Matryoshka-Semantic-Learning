"""Train U-DeepSC on one task.

    python -m baselines.udeepsc.train --task imgr --epochs 200
"""

import argparse

import torch

from common.tasks import TASKS, build_data
from common.train_loop import standard_args, train
from baselines.udeepsc.model import UDeepSCTask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True)
    standard_args(p, "./runs/udeepsc", epochs_default=200)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    tag = args.tag or f"udeepsc_{args.task}"

    train_loader, test_loader, kw = build_data(args.task, args)
    kw.pop("_vocab", None)
    num_answers = kw.get("num_answers")

    model = UDeepSCTask(args.task, **kw)
    train(model, args.task, train_loader, test_loader, args, tag,
          num_answers=num_answers,
          param_breakdown={"decoder": "dec_blocks", "head": "head"},
          extra_meta={"method": "U-DeepSC",
                      "tokens_transmitted": model.n_tokens,
                      "symbols_per_token": model.num_symbols})


if __name__ == "__main__":
    main()
