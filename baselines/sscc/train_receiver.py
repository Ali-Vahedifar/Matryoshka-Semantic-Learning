"""Train the SSCC receiver networks on clean data.

    python -m baselines.sscc.train_receiver --task imgc --epochs 200
"""

import argparse

import torch

from common.tasks import build_data
from common.train_loop import standard_args, train
from baselines.sscc.receiver import CleanTask

NEEDS_MODEL = ("imgc", "imgr", "textc", "msa", "vqa")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=NEEDS_MODEL, required=True)
    p.add_argument("--level", default="M")
    standard_args(p, "./runs/sscc_receiver", epochs_default=100)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    tag = args.tag or f"clean_{args.task}"
    train_loader, test_loader, kw = build_data(args.task, args)
    kw.pop("_vocab", None)

    model = CleanTask(args.task, args.level, **kw)
    train(model, args.task, train_loader, test_loader, args, tag,
          num_answers=kw.get("num_answers"),
          param_breakdown={"encoder": "trunk", "head": "head"},
          extra_meta={"method": "SSCC-receiver", "channel": "none"})


if __name__ == "__main__":
    main()
