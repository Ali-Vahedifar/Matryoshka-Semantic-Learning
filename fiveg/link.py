"""5G NR link: quantiser, MCS tables, BLER, transport blocks."""

import json
import math
import os

import torch

# TS 38.214 Table 5.1.3.1-2: (Qm, R x 1024), MCS 0..27
MCS_256QAM = [(2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 434),
              (4, 490), (4, 553), (4, 616), (4, 658), (6, 466), (6, 517), (6, 567),
              (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873), (8, 682.5),
              (8, 711), (8, 754), (8, 797), (8, 841), (8, 885), (8, 916.5), (8, 948)]
# TS 38.214 Table 5.1.3.1-3, MCS 0..28
MCS_LOWSE = [(2, 30), (2, 40), (2, 50), (2, 64), (2, 78), (2, 99), (2, 120), (2, 157),
             (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602),
             (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616), (6, 438),
             (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772)]


def mcs_table(name="union"):
    """(Qm, R) sorted by spectral efficiency"""
    raw = {"256qam": MCS_256QAM, "lowse": MCS_LOWSE,
           "union": MCS_256QAM + MCS_LOWSE}[name]
    seen = sorted({(q, r / 1024) for q, r in raw}, key=lambda t: t[0] * t[1])
    return seen


# step of the MSE-optimal uniform quantiser for a unit Gaussian (Max, 1960)
MAX_STEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041,
            7: 0.0569, 8: 0.0308}


def quantise(x, q, sigma=math.sqrt(0.5)):
    """Uniform quantiser with 2^q levels"""
    if not q:
        return x
    d = MAX_STEP[q] * sigma
    L = 2 ** (q - 1)
    idx = torch.floor(x / d).clamp(-L, L - 1)
    return (idx + 0.5) * d


_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qam_capacity.json")
SNR_GRID = [x / 4 for x in range(-80, 161)]  # -20 .. 40 dB, 0.25 dB


def qam_points(Qm):
    m = int(round(2 ** (Qm / 2)))
    a = torch.arange(m, dtype=torch.float64) * 2 - (m - 1)
    pts = (a[:, None] + 1j * a[None, :]).flatten()
    return pts / pts.abs().pow(2).mean().sqrt()


def _qam_capacity(Qm, snr_db, n=200_000, seed=0):
    """Mutual information of uniform 2^Qm-QAM over complex AWGN (bits/RE)"""
    g = torch.Generator().manual_seed(seed)
    pts = qam_points(Qm)
    s = 10 ** (snr_db / 10)
    n0 = 1 / s
    x = pts[torch.randint(0, pts.numel(), (n,), generator=g)]
    w = (torch.randn(n, generator=g, dtype=torch.float64)
         + 1j * torch.randn(n, generator=g, dtype=torch.float64)) * math.sqrt(n0 / 2)
    y = x + w
    out = 0.0
    for i in range(0, n, 20_000):
        yi, xi = y[i:i + 20_000, None], x[i:i + 20_000, None]
        d = -((yi - pts[None]).abs() ** 2 - (yi - xi).abs() ** 2) / n0
        out += torch.logsumexp(d, 1).sum().item() / math.log(2)
    return max(Qm - out / n, 0.0)


def capacity_table():
    """{Qm: [C at each SNR_GRID point]}, computed once and cached to disk"""
    if os.path.exists(_CACHE):
        with open(_CACHE) as f:
            t = json.load(f)
        if t.get("grid") == SNR_GRID:
            return {int(k): v for k, v in t["C"].items()}
    C = {Qm: [_qam_capacity(Qm, s) for s in SNR_GRID] for Qm in (2, 4, 6, 8)}
    for Qm in C:
        for i in range(1, len(C[Qm])):
            C[Qm][i] = min(max(C[Qm][i], C[Qm][i - 1]), Qm)
    with open(_CACHE, "w") as f:
        json.dump({"grid": SNR_GRID, "C": {str(k): v for k, v in C.items()}}, f)
    return C


_CAP = None


def capacity(Qm, snr_db):
    global _CAP
    if _CAP is None:
        _CAP = capacity_table()
    t = (snr_db - SNR_GRID[0]) / (SNR_GRID[1] - SNR_GRID[0])
    t = min(max(t, 0), len(SNR_GRID) - 1.0001)
    i = int(t)
    return _CAP[Qm][i] + (t - i) * (_CAP[Qm][i + 1] - _CAP[Qm][i])


def dispersion(snr_db):
    s = 10 ** (snr_db / 10)
    return (1 - 1 / (1 + s) ** 2) * math.log2(math.e) ** 2


def bler_cb(n, k, Qm, snr_db, gap_db=1.0):
    """Normal-approximation error probability of one code block"""
    if k <= 0:
        return 0.0
    s = snr_db - gap_db
    C, V = capacity(Qm, s), dispersion(s)
    z = (n * C - k + 0.5 * math.log2(max(n, 2))) / math.sqrt(max(n * V, 1e-12))
    return 0.5 * math.erfc(z / math.sqrt(2))


KCB = 8448


def tb_bits(payload):
    """payload bits -> list of code-block sizes k (info bits incl. all CRCs)."""
    if payload <= 0:
        return []
    B = payload + (16 if payload <= 3824 else 24)
    if B <= KCB:
        return [B]
    C = math.ceil(B / (KCB - 24))
    per = math.ceil(B / C) + 24
    return [per] * C


def tb(payload, Qm, R, snr_db, gap_db=1.0):
    """One transport block -> (REs used, BLER)"""
    cbs = tb_bits(payload)
    if not cbs:
        return 0, 0.0
    res, ok = 0, 1.0
    for k in cbs:
        n = math.ceil(k / (Qm * R))
        res += n
        ok *= 1 - bler_cb(n, k, Qm, snr_db, gap_db)
    return res, 1 - ok


# TS 38.214 Table 5.1.3.2-1
TBS_TABLE = [24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168,
             176, 184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432,
             456, 480, 504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984,
             1032, 1064, 1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480, 1544, 1608,
             1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600,
             2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824]
TBS_ROUND = True  # pad to a valid NR TB size


def tbs(payload):
    """Smallest valid TB size for this payload"""
    if payload <= 0:
        return 0
    if payload <= 3824:
        return next(t for t in TBS_TABLE if t >= payload)
    return max(3840, 8 * math.ceil(payload / 8))


def padding_res(bits, Qm, R):
    if not TBS_ROUND:
        return 0
    total = sum(bits)
    return math.ceil((tbs(total) - total) / (Qm * R))


def segment_bits(widths, m, q):
    """Payload bits of segments 1..m (q bits per real value)"""
    return [w * q for w in widths[:m]]


def layout(widths, m, q, mcs, snr_db, mapping="per-segment", gap_db=1.0):
    """REs and survival probability of each segment"""
    bits = segment_bits(widths, m, q)
    if mapping == "single":
        Qm, R = mcs
        res, p = tb(sum(bits), Qm, R, snr_db, gap_db)
        return res + padding_res(bits, Qm, R), [1 - p] * m
    per = mcs if isinstance(mcs, list) else [mcs] * m
    res, keep = 0, []
    for b, (Qm, R) in zip(bits, per):
        r, p = tb(b, Qm, R, snr_db, gap_db)
        res += r
        keep.append(1 - p)
    return res + padding_res(bits, *per[0]), keep


def pattern_probs(keep_prob, mapping):
    """Probability of every loss pattern; bit j = segment j+1 arrived"""
    m = len(keep_prob)
    if m == 0:
        return torch.ones(1, dtype=torch.float64)
    if mapping == "single":
        p = torch.zeros(2 ** m, dtype=torch.float64)
        p[-1], p[0] = keep_prob[0], 1 - keep_prob[0]
        return p
    bits = (torch.arange(2 ** m)[:, None] >> torch.arange(m)[None]) & 1  # [P, m]
    kp = torch.tensor(keep_prob, dtype=torch.float64)
    return torch.where(bits.bool(), kp, 1 - kp).prod(1)


if __name__ == "__main__":
    for i, (Qm, R) in enumerate(mcs_table("256qam")):
        lo, hi = -15.0, 40.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if tb(1000, Qm, R, mid)[1] > 0.1:
                lo = mid
            else:
                hi = mid
        print(f"MCS{i:2d} Qm={Qm} R={R:.3f} SE={Qm * R:.2f}  10% BLER at {hi:5.1f} dB")
