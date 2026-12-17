# The 5G link test

Analog symbols make nice plots. Real networks send bits. This folder puts MSL and U-DeepSC on a simulated 5G NR uplink and asks one question: **how much radio does each need for the same quality?**

## How it works

1. **Quantise.** Each embedding value becomes 1 to 8 bits (`link.py`).
2. **Pack.** Segments go into transport blocks with standard 5G sizes and modulation-and-coding schemes.
3. **Fade.** Each message gets one Rayleigh fade, and the sender doesn't know it in advance (`fading.py`).
4. **Lose blocks.** Block errors follow the finite-blocklength formula plus a 1 dB gap. A lost block is a lost segment.
5. **Search.** Over every segment count, bit width and coding scheme, keep the cheapest that still meets the target (`search.py`).

The target comes from U-DeepSC, not from us: 90% of the way from its "nothing received" score to its best score. Image reconstruction uses a fixed 20 dB PSNR (`target.py`).

`harq.py` adds retransmissions, `latency.py` measures delay at a fixed bandwidth, and `cell.py` fills a whole cell with users.

## Results

Savings in radio resources against U-DeepSC, one transmission, same quality (full table with HARQ in [`results/fiveg/tab5g_fading.tex`](../results/fiveg/tab5g_fading.tex)):

| Task | 0 dB | 10 dB | 20 dB |
|---|---|---|---|
| Image classification | 94% | 84% | 61% |
| Text classification | 35% | 30% | 15% |
| Sentiment from video | 91% | 84% | 75% |
| VQA | 64% | 52% | 60% |
| Image reconstruction | 60% | 55% | 63% |

In a loaded cell, 200 image-reconstruction users leave 80% of the carrier free with MSL and 53% with U-DeepSC.

One caveat: U-DeepSC's image classifier is weak here, so its target is only 32.1%. Read the first row with that in mind.

## Reproduce it

Both methods get one six-task model plus a dedicated image-reconstruction model. After normal training, the receivers are retuned on quantised symbols with the encoders frozen. Same recipe, same epochs for both.

**1. Train**

```bash
python -m MSL.train_msl --tasks imgc,imgr,textc,textr,msa,vqa --G 10 --epochs 100 \
    --eval-every 5 --eval-batches 160 --workers 4 --tag msl_unified_G10 --out runs/analog
python -m fiveg.models.train_msl_image --no-rec --level-weights full:3 --dec-depth 11 \
    --tag msl_imgr_full3_dec11 --out runs/analog
python -m fiveg.models.train_udeepsc_unified --out runs/analog
python -m baselines.udeepsc.train --task imgr --epochs 200 --out runs/analog
```

**2. Retune the receivers**

```bash
python -m fiveg.models.retune_msl_receiver --ckpt runs/analog/msl_unified_G10/last.pt \
    --tasks imgc,imgr,textc,msa,vqa --tag msl_unified_G10
python -m fiveg.models.retune_msl_receiver --ckpt runs/analog/msl_imgr_full3_dec11/last.pt \
    --tasks imgr --val-pick --full-weight 3 --full-qs 4,6,8 --tag rx_full3_fullw
python -m fiveg.models.retune_udeepsc_receiver --ckpt runs/analog/udeepsc_unified/last.pt --unified
python -m fiveg.models.retune_udeepsc_receiver --ckpt runs/analog/udeepsc_imgr/last.pt --task imgr
```

Keep step 1 in `runs/analog`. Step 2 writes to `runs/msl` and `runs/udeepsc`, and would overwrite checkpoints with the same name there. It also replaces the benchmark's `runs/udeepsc/udeepsc_imgr/last.pt`; the benchmark itself reads `best.pt`.

**3. Score every loss pattern once**

```bash
U=runs/udeepsc/udeepsc_unified/last.pt; M=runs/msl/msl_unified_G10/last.pt
python -m fiveg.build_table --ckpt $M --task imgc --out runs/fiveg/table/msl_unified_imgc
python -m fiveg.build_table_udeepsc_unified --ckpt $U --task imgc
for t in textc msa vqa; do
  python -m fiveg.build_table --ckpt $M --task $t --limit 2000 --out runs/fiveg/table/msl_unified_$t
  python -m fiveg.build_table_udeepsc_unified --ckpt $U --task $t --limit 2000
done
python -m fiveg.build_table --ckpt runs/msl/rx_full3_fullw/best.pt --task imgr --out runs/fiveg/table/msl_imgr_full3
python -m fiveg.build_table_udeepsc --task imgr --ckpt runs/udeepsc/udeepsc_imgr/last.pt
```

**4. Run the link**

These two need no GPU and take a few minutes each. Run them as separate commands.

```bash
mkdir -p results/fiveg
python -m fiveg.paper_cell | tee results/fiveg/cell.log
python -m fiveg.paper_5g results/fiveg
```

`tables.py`, `target.py`, `equal_bandwidth.py` and `latency.py` draw extra per-task figures into `figures/fiveg/`. They need per-task models; `MSL_RUN` in `tables.py` lists them.
