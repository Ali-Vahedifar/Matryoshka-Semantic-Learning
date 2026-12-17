"""Train DeepSC.

    python -m baselines.deepsc.train --epochs 30 --eval-every 3
"""

import argparse

import torch

from common.tasks import build_data
from common.train_loop import standard_args, train
from baselines.deepsc.model import DeepSCText


def main():
    p = argparse.ArgumentParser()
    standard_args(p, "./runs/deepsc", epochs_default=100)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    task = "textr"
    tag = args.tag or "deepsc_textr"
    train_loader, test_loader, kw = build_data(task, args)
    kw.pop("_vocab", None)

    model = DeepSCText(**kw)
    train(model, task, train_loader, test_loader, args, tag,
          param_breakdown={"encoder": "encoder", "decoder": "decoder",
                           "chan_enc": "chan_enc", "chan_dec": "chan_dec"},
          extra_meta={"method": "DeepSC", "native_task": True,
                      "mi_loss_omitted": True})


if __name__ == "__main__":
    main()
