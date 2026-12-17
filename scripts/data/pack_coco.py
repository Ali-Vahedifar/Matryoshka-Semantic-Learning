"""Pack a COCO zip into one 96x96 uint8 tensor.

    python scripts/data/pack_coco.py val2014.zip data/vqa/val2014_96.pt
"""

import io
import os
import sys
import zipfile

import numpy as np
import torch
from PIL import Image

RES = 96


def main(zip_path, out_path):
    zf = zipfile.ZipFile(zip_path)
    names = [n for n in zf.namelist() if n.lower().endswith(".jpg")]
    names.sort()
    n = len(names)
    print(f"{zip_path}: {n} images -> {out_path} at {RES}x{RES}", flush=True)

    images = torch.empty(n, 3, RES, RES, dtype=torch.uint8)
    index = {}

    for i, name in enumerate(names):
        # COCO_val2014_000000000042.jpg -> 42
        img_id = int(os.path.splitext(os.path.basename(name))[0].split("_")[-1])
        with zf.open(name) as fh:
            im = Image.open(io.BytesIO(fh.read())).convert("RGB").resize(
                (RES, RES), Image.BILINEAR)
        images[i] = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
        index[img_id] = i
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{n}", flush=True)

    torch.save({"images": images, "index": index, "size": RES}, out_path)
    print(f"saved {out_path}: {tuple(images.shape)} "
          f"({images.numel()/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
