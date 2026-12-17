#!/bin/bash
# A: no light encoder, no masked reconstruction   B: light   C: masked   D: the benchmark models
# Text tasks have no image encoder, so there A = B and C = D.
set -e
export TOKENIZERS_PARALLELISM=false
declare -A RECIPE=( [imgc]="--tasks imgc --epochs 200" [imgr]="--tasks imgr --epochs 200"
                    [msa]="--tasks msa --epochs 100 --eval-every 5 --batch-size 64"
                    [vqa]="--tasks vqa --epochs 12 --eval-every 2 --eval-batches 160"
                    [textr]="--tasks textr --epochs 30 --eval-every 3"
                    [textc]="--tasks textc --epochs 60 --eval-every 5" )
declare -A CONFIG=( [A]="--std-conv --lambda-rec 0" [B]="--lambda-rec 0" [C]="--std-conv" )
for run in B_textc B_textr B_msa {A,B,C}_{imgc,imgr,vqa}; do
  cfg=${run%%_*}; task=${run#*_}
  [ -f "runs/ablation/$run/last.pt" ] && [ -f "runs/ablation/$run/metrics.json" ] && continue
  python -m experiments.ablation.train ${CONFIG[$cfg]} ${RECIPE[$task]} --tag "$run" --out runs/ablation
done
