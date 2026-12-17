# Baselines

Every baseline trains on the same data, channel and SNR range as MSL. That means a few departures from the original papers.

| Folder | Method | Tasks | What differs from the paper |
|---|---|---|---|
| `udeepsc/` | U-DeepSC, Zhang et al., 2024 ([code](https://github.com/zhang-guangyi/t-udeepsc)) | all six | Trained from scratch, because the ImageNet-pretrained weights aren't public. One model per task here; the single six-task version is in `fiveg/models/`. |
| `deepsc/` | DeepSC, Xie et al., IEEE TSP 2021 ([code](https://github.com/13274086/DeepSC)) | text reconstruction | No mutual-information loss. The paper credits it with a few BLEU points at low SNR, so read our low-SNR scores as slightly pessimistic. |
| `musc/` | MU-DeepSC, Xie et al., IEEE JSAC 2022 | VQA | Image and question still come from two separate users. Each gets 8 channel uses. |
| `vqvae/` | Masked VQ-VAE, Hu et al., IEEE TWC 2023 | image classification and reconstruction | CIFAR-10 instead of ImageNet. No adversarial training. No channel during training, as in the paper. |
| `sscc/` | Separate source and channel coding | all six | JPEG, UTF-8 or PCM, then a rate-1/2 code and QPSK. The link is modelled as a threshold: a message arrives intact or not at all. |

The six-task U-DeepSC in `fiveg/models/` is ported from the authors' code. We made its task tokens trainable (the original never trains or saves them), used the standard BERT-small, and fed VQA with 96x96 images instead of region features.
