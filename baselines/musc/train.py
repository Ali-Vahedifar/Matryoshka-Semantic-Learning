"""Train MU-SC.

    python -m baselines.musc.train --epochs 12 --eval-every 2
"""

import argparse

import torch

from common.tasks import build_data
from common.train_loop import standard_args, train
from baselines.musc.model import MUSCVQA


def main():
    p = argparse.ArgumentParser()
    standard_args(p, "./runs/musc", epochs_default=25)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    task = "vqa"
    tag = args.tag or "musc_vqa"
    train_loader, test_loader, kw = build_data(task, args)
    kw.pop("_vocab", None)

    model = MUSCVQA(**kw)
    train(model, task, train_loader, test_loader, args, tag,
          num_answers=kw["num_answers"],
          param_breakdown={"img_enc": "img_enc", "txt_enc": "txt_enc",
                           "classifier": "classifier"},
          extra_meta={"method": "MU-SC", "native_task": True, "users": 2})


if __name__ == "__main__":
    main()
