# Experiments

Run from the repo root, in this order. Later steps read what earlier ones wrote.

Task names in the code: `textc` text classification, `msa` sentiment from video, `imgc` image classification, `textr` text reconstruction, `imgr` image reconstruction, `vqa` visual question answering.

## 1. Benchmark

Trains MSL and every baseline, then builds the main table, the SNR figure and the cost table.

```bash
python -m experiments.train_all --max-concurrent 3      # seed 0; restartable, finished runs are skipped
python -m experiments.train_all --seeds                 # extra seeds for the baselines

# SSCC has no channel in training, so sweep it separately (text reconstruction needs no --ckpt)
for t in textc msa imgc imgr vqa; do
  case $t in textc) n=872;; msa) n=100000;; vqa) n=8000;; *) n=10000;; esac
  python -m baselines.sscc.evaluate --task $t --limit $n --ckpt runs/sscc_receiver/clean_$t/best.pt
done
python -m baselines.sscc.evaluate --task textr --limit 872

python -m experiments.benchmark.table
python -m experiments.benchmark.fig_snr
python -m experiments.benchmark.cost
```

The six MSL models took 24 GPU-hours on an RTX PRO 6000.

## 2. Robustness

Erasures, fading, burst losses, message length, compute and perceptual quality, on the trained models. Ten noise draws each.

```bash
for t in textc msa imgc textr imgr vqa; do
  python -m experiments.robustness.evaluate --method MSL --task $t
  python -m experiments.robustness.evaluate --method U-DeepSC --task $t
done
python -m experiments.robustness.evaluate --method DeepSC --task textr
python -m experiments.robustness.evaluate --method MU-SC --task vqa
python -m experiments.robustness.evaluate --method VQ-VAE-SC --task imgc
python -m experiments.robustness.evaluate --method VQ-VAE-SC --task imgr
python -m experiments.robustness.sscc                   # needs benchmark.table first
python -m experiments.robustness.text_similarity
python -m experiments.robustness.bartscore results/robustness/raw/MSL_textr
python -m experiments.robustness.compute
python -m experiments.robustness.channel_uses
python -m experiments.robustness.noiseless

python -m experiments.robustness.build                  # tables E1.1 to E1.8
python -m experiments.robustness.figures                # figures F2 to F6
python -m experiments.robustness.arch_table             # the implementation table
```

| Output in `results/robustness/` | Question it answers |
|---|---|
| `E1.1_erasure_table`, `E1.2_erasure_sweep` | How much score survives when segments vanish? |
| `E1.3_erasure_pattern`, `F3_erasure_patterns` | Does it matter which segments vanish? |
| `E1.4_channel_uses`, `F2_quality_vs_channel_uses` | What does each extra channel use buy? |
| `E1.5_rayleigh` | What does fading do? |
| `E1.6_quality_vs_prefix`, `E1.7_compute` | What does each extra segment buy, and cost? |
| `E1.8_semantic_metrics`, `F4_image_examples`, `F5_image_quality` | Do the reconstructions look and read right? |
| `T5.0_noiseless`, `F6_model_limit` | Is reconstruction limited by the channel or by the model? |

## 3. Ablation

Turns off one ingredient at a time: the light encoder, masked reconstruction, and the age-aware sending policy.

```bash
bash experiments/ablation/run_train.sh
python -m experiments.ablation.evaluate
python -m experiments.ablation.make_table
```

## 4. A second six-task model

One model, six tasks, with a ViT and a pretrained BERT-small instead of the light encoders. It isn't in the paper. Scores for three seeds are in `results/six_task_model/unified_test.json`. Text reconstruction there uses SST-2 sentences, so don't compare it with the benchmark.

```bash
for s in 0 1 2; do
  python -m experiments.six_task_model.train --epochs-phase1 100 --epochs-phase2 100 \
      --steps-per-epoch 3005 --seed $s --tag msl_unified_paper_s$s
done
python -m fiveg.models.train_udeepsc_unified --epochs 200 --steps-per-epoch 2348 \
    --textr-data sst2s --tag udeepsc_unified_200ep
python -m experiments.six_task_model.evaluate
```
