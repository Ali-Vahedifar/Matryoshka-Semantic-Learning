"""BERT similarity of the reconstructed sentences.

    python -m experiments.robustness.text_similarity
"""

import json
import os

import torch

from experiments.robustness import lib

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


@torch.no_grad()
def embed(sents, tok, bert, dev, bs=256):
    out = []
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
        hs = bert(**enc, output_hidden_states=True).hidden_states[-2]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((hs * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu())
    return torch.cat(out)


def main():
    from transformers import AutoModel, AutoTokenizer
    from common.text import detokenize
    log = lib.Log(os.path.join(lib.RES, "raw", "MSL_textr", "textsim.log"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert = AutoModel.from_pretrained("bert-base-uncased").to(dev).eval()
    vocab = lib.text_vocab("textr")
    path = os.path.join(lib.RES, "raw", "MSL_textr")
    H = json.load(open(os.path.join(path, "hyps.json")))
    words = lambda ids: detokenize([vocab.itos[i] for i in ids])
    refs = [words(r) for r in H.pop("_refs")]
    er = embed(refs, tok, bert, dev)
    sims = {}
    for k, hy in H.items():
        eh = embed([words(h) for h in hy], tok, bert, dev)
        s = torch.nn.functional.cosine_similarity(eh, er, dim=1)
        sims[k] = float(s.mean())
    self_sim = float(torch.nn.functional.cosine_similarity(er, er, dim=1).mean())
    shuf = float(torch.nn.functional.cosine_similarity(er, er.roll(1, 0), dim=1).mean())
    log(f"self similarity {self_sim:.4f}, mismatched-pair similarity {shuf:.4f}, {len(refs)} sentences")
    m = json.load(open(os.path.join(path, "metrics.json")))
    for k, c in m["conditions"].items():
        ds = [sims[f"{k}|d{d}"] for d in range(lib.DRAWS) if f"{k}|d{d}" in sims]
        if ds:
            mean, sd = lib.mean_sd(ds)
            c.setdefault("extra", {})["bert_similarity"] = {"mean": mean, "sd": sd, "draws": ds}
            log(f"  {k}: BERT similarity {mean:.4f} +- {sd:.4f}")
    m["bert_similarity_reference"] = {"self": self_sim, "mismatched_pairs": shuf,
                                      "pooling": "mean of the second-to-last layer, bert-base-uncased"}
    lib.dump_json(m, os.path.join(path, "metrics.json"))
    log(f"done, {log.hours():.3f} h")


if __name__ == "__main__":
    main()
