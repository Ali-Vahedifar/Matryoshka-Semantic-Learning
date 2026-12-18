# MSL: Matryoshka Semantic Learning

**One embedding. Any channel. Send only as much as the task needs.**

Code for the paper *Matryoshka Semantic Learning: Goal-Oriented Wireless Communication*.

Most semantic communication systems pick a message size and hope the channel cooperates. MSL doesn't pick. It nests small messages inside bigger ones, like Russian dolls. The first few symbols already carry a usable answer, and every extra segment sharpens it. Lose some on the way and the receiver restores what it can from the rest.

We test it on six tasks: text classification, sentiment from video, image classification, text reconstruction, image reconstruction, and visual question answering (VQA).

![Task score against SNR for MSL and five baselines](results/benchmark/fig_snr_six_tasks.png)

## What it does well

- **The smallest doll does most of the work.** At 12 dB, the first segment alone lands within one point of the full message on all four decision tasks. That's 12 to 32 channel uses instead of 768 to 2,048.
- **Losing half barely hurts.** Drop half the segments at 6 dB and MSL keeps 96% of its score across six tasks. On the five tasks where we can compare, MSL keeps 99% and U-DeepSC keeps 88%.
- **Bad channels are home turf.** At −4 dB, MSL comes first on all six tasks.
- **It travels light.** Six MSL models total 112.9 M parameters and average 0.55 GFLOPs per sample. Six U-DeepSC models need 282.1 M and 1.93.
- **It survives a real radio stack.** Over a simulated 5G NR link with fading, MSL reaches the same quality as U-DeepSC with 50 to 66% fewer radio resources for image reconstruction. Text classification is the closest race, at 15 to 35% fewer.

![Messages per 5G slot at equal quality, MSL against U-DeepSC](results/fiveg/fig5g_savings.png)

## Where it loses

Ask for perfect pixels over a clean channel and MSL falls behind. At 12 dB, U-DeepSC rebuilds images at 24.5 dB PSNR; we get 20.0. On text it reaches 0.999 BLEU; we get 0.640. Classic separate coding (SSCC) also shines up there, if you can afford 2 to 1,365 times the channel uses.

MSL is built for decisions and rough links. Use it there.

Every number, with its spread over seeds, is in [results/benchmark/table.md](results/benchmark/table.md).

## Try it

```bash
pip install -r requirements.txt
python -c "import torchvision as t; [t.datasets.CIFAR10('data', train=s, download=True) for s in (True, False)]"

python -m MSL.train_msl --tasks imgc --epochs 200 --out runs/msl      # about 2.6 h on one RTX PRO 6000
python -m MSL.eval_msl --ckpt runs/msl/msl_imgc/best.pt
```

No GPU? The results ship with the code. These rebuild tables and figures in seconds, with no data and no training:

```bash
python -m experiments.robustness.build
python -m experiments.robustness.figures F2 F3 F5 F6
python -m experiments.ablation.make_table
```

Run everything from the repo root.

## What's inside

| Folder | What you'll find |
|---|---|
| [`MSL/`](MSL) | The method: nested encoders, segment restorer, masked training, and the policy that decides how much to send |
| [`baselines/`](baselines) | U-DeepSC, DeepSC, MU-SC, VQ-VAE-SC and SSCC, all under the same protocol |
| [`fiveg/`](fiveg) | The 5G NR link test: quantisation, transport blocks, fading, HARQ, latency and a full cell |
| [`experiments/`](experiments) | Benchmark, robustness, ablation, and a second six-task model |
| [`results/`](results) | The numbers, tables and figures those scripts produced |
| [`common/`](common) | Data loaders, channel, metrics and the shared training loop |
| [`scripts/data/`](scripts/data) | Where to get each dataset and where to put it |

Want the whole paper? Start with [experiments/README.md](experiments/README.md), then [fiveg/README.md](fiveg/README.md).

## Read this before you compare

- **Checkpoints.** In the benchmark, `best.pt` is the epoch with the best 12 dB score on the test split. Every method gets the same treatment, but it flatters all of them a little.
- **Seeds.** MSL rows use one seed. Baselines use 3 to 10.
- **Baselines** are re-implementations trained from scratch on our protocol, so their scores differ from their own papers. [What we changed](baselines/README.md).
- **Gaps.** We have no text-reconstruction weights for U-DeepSC and DeepSC, so the robustness tables leave those cells blank.
- **Exact reruns.** Set `PYTHONHASHSEED=0` to repeat a sentiment or VQA training run digit for digit.

Trained weights aren't in the repo.

## Credits

The baselines stand on other people's work: [U-DeepSC](https://github.com/zhang-guangyi/t-udeepsc), [DeepSC](https://github.com/13274086/DeepSC), MU-DeepSC and Masked VQ-VAE. The papers are listed in [baselines/README.md](baselines/README.md). Code ported from those repositories remains its authors'.

## Cite

```bibtex
@misc{vahedifar2026matryoshkasemanticlearninggoaloriented,
      title={Matryoshka Semantic Learning: Goal-Oriented Wireless Communication}, 
      author={Mohammad Ali Vahedifar and Georgios Kokkinis and Qi Zhang},
      year={2026},
      eprint={2612.29112},
      archivePrefix={arXiv},
      primaryClass={eess.SY},
      url={https://arxiv.org/abs/2612.29112}, 
}
```
