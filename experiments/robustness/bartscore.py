"""BARTScore of the reconstructed sentences.

    python -m experiments.robustness.bartscore results/robustness/raw/MSL_textr
"""

import json
import os
import sys

import torch

from experiments.robustness import lib

MODEL = "facebook/bart-large-cnn"


@torch.no_grad()
def score(src, tgt, tok, bart, dev, bs=64):
    """Mean log p(tgt token | tgt prefix, src) per sentence"""
    out = []
    for i in range(0, len(src), bs):
        e = tok(src[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        d = tok(tgt[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        lab = d["input_ids"]
        logits = bart(input_ids=e["input_ids"], attention_mask=e["attention_mask"], labels=lab).logits
        lp = torch.log_softmax(logits.float(), -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        m = d["attention_mask"].float()
        out.append(((lp * m).sum(1) / m.sum(1).clamp_min(1)).cpu())
    return torch.cat(out)


def main():
    from transformers import AutoTokenizer, BartForConditionalGeneration
    from common.text import detokenize
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    bart = BartForConditionalGeneration.from_pretrained(MODEL).to(dev).eval()
    vocab = lib.text_vocab("textr")
    words = lambda ids: detokenize([vocab.itos[i] for i in ids])
    for path in sys.argv[1:]:
        log = lib.Log(os.path.join(path, "bartscore.log"))
        H = json.load(open(os.path.join(path, "hyps.json")))
        refs = [words(r) for r in H.pop("_refs")]
        ref_self = float(score(refs, refs, tok, bart, dev).mean())
        shuf = refs[1:] + refs[:1]
        ref_shuf = float(((score(shuf, refs, tok, bart, dev) + score(refs, shuf, tok, bart, dev)) / 2).mean())
        log(f"{path}: {len(refs)} sentences; reference vs itself {ref_self:.4f}, unrelated pairs {ref_shuf:.4f}")
        S = {}
        for k, hy in H.items():
            hs = [words(h) for h in hy]
            p = score(refs, hs, tok, bart, dev)
            r = score(hs, refs, tok, bart, dev)
            S[k] = {"p": float(p.mean()), "r": float(r.mean()), "f": float(((p + r) / 2).mean())}
        m = json.load(open(os.path.join(path, "metrics.json")))
        for k, c in m["conditions"].items():
            for part in ("p", "r", "f"):
                ds = [S[f"{k}|d{d}"][part] for d in range(lib.DRAWS) if f"{k}|d{d}" in S]
                if ds:
                    mean, sd = lib.mean_sd(ds)
                    c.setdefault("extra", {})[f"bartscore_{part}"] = {"mean": mean, "sd": sd, "draws": ds}
            if f"{k}|d0" in S:
                log(f"  {k}: BARTScore F {c['extra']['bartscore_f']['mean']:.4f} "
                    f"(P {c['extra']['bartscore_p']['mean']:.4f}, R {c['extra']['bartscore_r']['mean']:.4f})")
        m["bartscore_reference"] = {"model": MODEL, "self": ref_self, "unrelated_pairs": ref_shuf,
                                    "definition": "mean log-likelihood per token; F = (P + R) / 2"}
        lib.dump_json(m, os.path.join(path, "metrics.json"))
        log(f"done, {log.hours():.3f} h")


if __name__ == "__main__":
    main()
