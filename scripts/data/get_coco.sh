#!/bin/bash
# Download COCO and pack it at 96x96. Run from the repo root.
set -e
mkdir -p data/vqa
for split in val2014 train2014; do
  out=data/vqa/${split}_96.pt; zip=data/vqa/${split}.zip
  if [ -f "$out" ]; then echo "$split cached"; continue; fi
  curl -fL -o "$zip" "http://images.cocodataset.org/zips/${split}.zip"
  python scripts/data/pack_coco.py "$zip" "$out"
  rm -f "$zip"
done
