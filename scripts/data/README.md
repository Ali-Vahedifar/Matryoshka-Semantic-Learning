# Data

Everything lives in `data/` at the repo root. Nothing is shipped; you download it once.

| Task | Dataset | Put it here |
|---|---|---|
| Image classification, image reconstruction | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | `data/cifar-10-batches-py/` |
| Text classification | [SST-2](https://dl.fbaipublicfiles.com/glue/data/SST-2.zip) (GLUE) | `data/sst2/SST-2/{train,dev}.tsv` |
| Text reconstruction | [Europarl v7](https://www.statmt.org/europarl/v7/de-en.tgz), English side of de-en | `data/europarl/europarl-v7.de-en.en` |
| Sentiment from video | CMU-MOSEI, the `aligned_50.pkl` features released with [MMSA](https://github.com/thuiar/MMSA) | `data/mosei/aligned_50.pkl` |
| VQA | [VQAv2](https://visualqa.org/download.html) questions and annotations, plus COCO images | `data/vqa/` |

CIFAR-10 takes one line:

```bash
python -c "import torchvision as t; [t.datasets.CIFAR10('data', train=s, download=True) for s in (True, False)]"
```

VQA takes three steps. Unzip the four VQAv2 JSON files (train2014 and val2014, questions and annotations) into `data/vqa/`, then:

```bash
bash scripts/data/get_coco.sh          # about 20 GB of downloads, packed to 96x96 and deleted as it goes
python -m scripts.data.prep_vqa
```

The 5G models and the second six-task model also fetch `prajjwal1/bert-small` from Hugging Face on first use.
