"""Shared code of the robustness experiments."""

import json
import math
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

RES = "results/robustness"
DATA = "data"

TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")
TASK_LABEL = {"textc": "Text Cls.", "msa": "Video Sent.", "imgc": "Image Cls.",
              "textr": "Text Rec.", "imgr": "Image Rec.", "vqa": "VQA"}
METRIC = {"textc": "accuracy", "msa": "binary accuracy", "imgc": "accuracy",
          "textr": "BLEU", "imgr": "PSNR (dB)", "vqa": "VQA accuracy"}
CHANCE = {"textc": 0.5, "msa": 0.5, "imgc": 0.1}  # accuracy sanity floor

MSL_CKPT = {t: f"runs/msl/msl_{t}/best.pt" for t in TASKS}
BASE_CKPT = {
    "U-DeepSC": {t: f"runs/udeepsc/udeepsc_{t}/best.pt" for t in TASKS},
    "DeepSC": {"textr": "runs/deepsc/deepsc_textr/best.pt"},
    "MU-SC": {"vqa": "runs/musc/musc_vqa/best.pt"},
    "VQ-VAE-SC": {t: f"runs/vqvae/vqvae_{t}/best.pt" for t in ("imgc", "imgr")},
}
# the published results have no U-DeepSC / DeepSC text reconstruction
MISSING_CKPT = {k: p for k, p in ((("U-DeepSC", "textr"), BASE_CKPT["U-DeepSC"]["textr"]),
                                  (("DeepSC", "textr"), BASE_CKPT["DeepSC"]["textr"])) if not os.path.exists(p)}
CLASSIFIER = "runs/sscc_receiver/clean_imgc/best.pt"  # fixed CIFAR-10 classifier (E1.8)

SNRS = [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
EPS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
DRAWS = 10
BLOCKS = 8


class Log:
    """Tee to stdout and a run.log; records wall-clock GPU time"""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a")
        self.t0 = time.time()
        self(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv[1:])}")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def hours(self):
        return (time.time() - self.t0) / 3600.0


def dump_yaml(obj, path):
    import yaml
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def dump_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def environment():
    """What produced a run: torch version and GPU"""
    return {"torch": str(torch.__version__), "gpu": gpu_name()}


def load_msl(key, device, workers=0):
    """MSL checkpoint (read only) -> (model, args, test_loader, meta, task)"""
    from MSL.eval_msl import load
    task = key
    model, args, loaders, meta = load(MSL_CKPT[key], device, workers=workers)
    return model, args, loaders[task][1], meta, task


def load_baseline(method, key, device, workers=0):
    """Baseline checkpoint (read only) -> (model, args, test_loader, kw, task)"""
    from common.tasks import build_data
    task = key
    blob = torch.load(BASE_CKPT[method][key], map_location="cpu", weights_only=False)
    a = SimpleNamespace(**blob["args"])
    a.workers = workers
    _, test, kw = build_data(task, a)
    vocab = kw.pop("_vocab", None)
    if method == "U-DeepSC":
        from baselines.udeepsc.model import UDeepSCTask
        model = UDeepSCTask(task, **kw)
    elif method == "DeepSC":
        from baselines.deepsc.model import DeepSCText
        model = DeepSCText(**kw)
    elif method == "MU-SC":
        from baselines.musc.model import MUSCVQA
        model = MUSCVQA(**kw)
    elif method == "VQ-VAE-SC":
        from baselines.vqvae.train import VQVAEForLoop
        model = VQVAEForLoop(task=task, coded=(blob["args"].get("link", "coded") == "coded"), **kw)
    else:
        raise KeyError(method)
    model.load_state_dict(blob["model"])
    kw["_vocab"] = vocab
    return model.to(device).eval(), blob, test, kw, task


def text_vocab(key):
    from common.datasets import europarl, sst2
    return (europarl if key == "textr" else sst2)(DATA, 128, 0)[2]


def noise_std(snr_db):
    """Per real coordinate, unit power per complex symbol (common.protocol)"""
    return math.sqrt(1.0 / (2.0 * 10.0 ** (snr_db / 10.0)))


def fade(b, device, gen=None):
    """|h| for h ~ CN(0,1), one draw per message (Rayleigh block fading)"""
    hr = torch.randn(b, generator=gen) / math.sqrt(2.0)
    hi = torch.randn(b, generator=gen) / math.sqrt(2.0)
    return torch.sqrt(hr ** 2 + hi ** 2).to(device)


def analog(x, snr_db, channel, gen):
    b = x.size(0)
    shape = [-1] + [1] * (x.dim() - 1)
    n = (torch.randn_like(x) if gen is None else torch.randn(x.shape, generator=gen).to(x.device)) * noise_std(snr_db)
    if channel == "awgn":
        return x + n
    g = fade(b, x.device, gen).view(shape)
    return (g * x + n) / g.clamp_min(1e-4)


def block_keep(b, p, gen, pattern="iid", blocks=BLOCKS):
    """Which of the 8 blocks of a baseline message survive"""
    keep = torch.ones(b, blocks, dtype=torch.bool)
    if pattern == "iid":
        if p > 0:
            keep = torch.rand(b, blocks, generator=gen) >= p
    elif pattern == "burst":
        L = blocks // 2
        s = torch.randint(0, blocks - L + 1, (b,), generator=gen)
        j = torch.arange(blocks)
        keep = ~((j[None] >= s[:, None]) & (j[None] < s[:, None] + L))
    elif pattern == "tail":
        keep[:, blocks // 2:] = False
    elif pattern == "first":
        keep[:, 0] = False
    else:
        raise KeyError(pattern)
    return keep


def apply_blocks(x, keep):
    """Zero the lost blocks of a flattened symbol vector (contiguous equal blocks)"""
    b = x.size(0)
    flat = x.reshape(b, -1)
    n = flat.size(1)
    idx = torch.arange(n, device=x.device) * keep.size(1) // n
    return (flat * keep.to(x.device)[:, idx].to(flat.dtype)).reshape_as(x)


def msl_seg_bounds(D, G):
    from MSL.nested import segment_widths
    w = segment_widths(D, G)
    edges = [0]
    for v in w:
        edges.append(edges[-1] + v)
    return w, edges


def msl_keep(model, task, b, p, gen, pattern="iid"):
    """-> ({modality: [B, G] bool}, fraction of channel uses discarded per sample [B])"""
    G = model.G
    keys = model.keys(task)
    D = model.dims[keys[0]]
    w, edges = msl_seg_bounds(D, G)
    wt = torch.tensor(w, dtype=torch.float)
    if pattern == "iid":
        keep = {k: (torch.rand(b, G, generator=gen) >= p) if p > 0 else torch.ones(b, G, dtype=torch.bool)
                for k in keys}
        lost = torch.stack([((~keep[k]).float() * wt).sum(1) / D for k in keys]).mean(0)
        return keep, lost
    if pattern == "burst":
        # MSL drops every segment the burst touches
        s = torch.rand(b, generator=gen) * (D / 2)
        e = s + D / 2
        lo = torch.tensor(edges[:-1], dtype=torch.float)
        hi = torch.tensor(edges[1:], dtype=torch.float)
        hit = (lo[None] < e[:, None]) & (hi[None] > s[:, None])
        k1 = ~hit
    elif pattern == "tail":
        k1 = torch.ones(b, G, dtype=torch.bool)
        k1[:, -1] = False
    elif pattern == "first":
        k1 = torch.ones(b, G, dtype=torch.bool)
        k1[:, 0] = False
    else:
        raise KeyError(pattern)
    lost = ((~k1).float() * wt).sum(1) / D
    return {k: k1.clone() for k in keys}, lost


def _gauss(win, sigma, device):
    x = torch.arange(win, dtype=torch.float, device=device) - (win - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, win, win).contiguous()


def _ssim_parts(x, y, win, sigma):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    k = _gauss(win, sigma, x.device)
    mu_x = F.conv2d(x, k, groups=3)
    mu_y = F.conv2d(y, k, groups=3)
    sxx = F.conv2d(x * x, k, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, k, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, k, groups=3) - mu_x * mu_y
    cs = (2 * sxy + C2) / (sxx + syy + C2)
    lum = (2 * mu_x * mu_y + C1) / (mu_x ** 2 + mu_y ** 2 + C1)
    return (lum * cs).flatten(1).mean(1), cs.flatten(1).mean(1)


def ssim(x, y):
    """Per-image SSIM, 11x11 Gaussian window, sigma 1.5, valid convolution, data range 1"""
    return _ssim_parts(x.clamp(0, 1), y.clamp(0, 1), 11, 1.5)[0]


MS_WEIGHTS = (0.0448, 0.2856, 0.3001)  # first three of Wang et al. 2003, renormalised


def ms_ssim(x, y):
    """Per-image MS-SSIM for 32x32 inputs"""
    w = torch.tensor(MS_WEIGHTS, device=x.device)
    w = w / w.sum()
    x, y = x.clamp(0, 1), y.clamp(0, 1)
    vals = []
    for i in range(3):
        s, cs = _ssim_parts(x, y, 7, 1.5)
        if i < 2:
            vals.append(cs.clamp_min(1e-6))
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
        else:
            vals.append(s.clamp_min(1e-6))
    out = torch.ones_like(vals[0])
    for v, wi in zip(vals, w):
        out = out * v ** wi
    return out


def psnr_per_image(rec, tgt):
    mse = F.mse_loss(rec, tgt, reduction="none").flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def load_classifier(device):
    """The SSCC receiver's CIFAR-10 classifier (ResNet50, trained on clean images, no channel)"""
    from baselines.sscc.evaluate import load_clean
    return load_clean("imgc", CLASSIFIER, device, num_classes=10)


def tokens(ids, eos, pad):
    from common.metrics import ids_to_tokens
    return ids_to_tokens(ids, eos, pad)


def mean_sd(v):
    v = [float(x) for x in v]
    if not v:
        return None, None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
    return m, sd


def fmt(v, task):
    if v is None:
        return "--"
    if task == "textr":
        return f"{v:.3f}"
    if task == "imgr":
        return f"{v:.2f}"
    return f"{100 * v:.1f}"


def ms(m, sd, task, ours=False):
    if m is None:
        return "--"
    s = fmt(m, task) if sd is None else f"\\ms{{{fmt(m, task)}}}{{{fmt(sd, task)}}}"
    return f"\\ours{{{s}}}" if ours else s


def write_outputs(exp_id, config, metrics, table_tex, log=None):
    d = os.path.join(RES, exp_id)
    os.makedirs(d, exist_ok=True)
    dump_yaml(config, os.path.join(d, "config.yaml"))
    dump_json(metrics, os.path.join(d, "metrics.json"))
    with open(os.path.join(d, "table.tex"), "w") as f:
        f.write(table_tex)
    if log:
        log(f"wrote {d}/{{config.yaml,metrics.json,table.tex}}")
    return d
