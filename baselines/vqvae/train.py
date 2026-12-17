"""Train the masked VQ-VAE.

    python -m baselines.vqvae.train --task imgr --epochs 200
    python -m baselines.vqvae.train --task imgc --init runs/vqvae/vqvae_imgr_uncoded/best.pt
"""

import argparse

import torch
import torch.nn as nn

from common.tasks import build_data
from common.train_loop import standard_args, train
from baselines.vqvae.model import MaskedVQVAE


class VQVAEForLoop(nn.Module):
    """MaskedVQVAE behind the shared training loop"""

    def __init__(self, task="imgr", num_classes=10, coded=False, **_):
        super().__init__()
        self.task = task
        self.coded = coded
        self.inner = MaskedVQVAE()
        self._vq = None
        if task == "imgc":
            embed = self.inner.enc_norm.normalized_shape[0]
            self.inner.head = nn.Identity()
            self.cls = nn.Linear(embed, num_classes)

    def classify(self, img, snr_db):
        """Same path as decode(), stopping at the decoder features"""
        z_q, idx, vq = self.inner.quantize(img)
        self._vq = vq
        if self.training:
            feats = self.inner.decode_features(z_q)
        else:
            rx = self.inner.receive(idx, snr_db, self.coded)
            feats = (self.inner.outage_features(idx.size(0), idx.size(1),
                                                idx.device)
                     if rx is None else self.inner.decode_features(rx))
        return self.cls(feats.mean(dim=1))

    def forward(self, img, snr_db):
        if self.task == "imgc":
            return self.classify(img, snr_db)
        if self.training:
            rec, vq = self.inner(img, None, mask=True)
        else:
            rec, vq = self.inner(img, snr_db, mask=False, coded=self.coded)
        self._vq = vq
        return rec

    def aux_loss(self):
        return self._vq if self._vq is not None else 0.0

    def channel_uses(self):
        return (self.inner.CHANNEL_USES_CODED if self.coded
                else self.inner.CHANNEL_USES)


def main():
    p = argparse.ArgumentParser()
    standard_args(p, "./runs/vqvae", epochs_default=200)
    p.add_argument("--task", choices=["imgr", "imgc"], default="imgr")
    p.add_argument("--link", choices=["uncoded", "coded"], default="coded",
                   help="uncoded: raw QPSK indices, 256 uses, graceful decay. "
                        "coded: the protocol's rate-1/2 QPSK link (+1.16 dB "
                        "threshold), 512 uses, clean above / outage below.")
    p.add_argument("--init", default=None,
                   help="checkpoint to warm-start from (the pre-trained "
                        "masked VQ-VAE, per the paper's fine-tuning recipe)")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    task = args.task
    tag = args.tag or f"vqvae_{task}"
    train_loader, test_loader, kw = build_data(task, args)
    kw.pop("_vocab", None)

    model = VQVAEForLoop(task=task, coded=(args.link == "coded"), **kw)
    if args.init:
        sd = torch.load(args.init, map_location="cpu", weights_only=False)["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[init] {args.init}: {len(missing)} missing, "
              f"{len(unexpected)} unexpected (expected: the swapped head)")

    train(model, task, train_loader, test_loader, args, tag,
          param_breakdown={"codebook": "inner.vq"},
          extra_meta={"method": "VQ-VAE-SC", "native_task": True,
                      "digital_indices": True, "snr_aware_training": False,
                      "link": args.link, "init_from": args.init})


if __name__ == "__main__":
    main()
