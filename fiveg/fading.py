"""Rayleigh block fading, channel unknown to the sender."""

import functools
import math

from fiveg import link
from fiveg.link import tb


@functools.lru_cache(maxsize=None)
def nodes(K=40, u_min=1e-6):
    """-> ((gain_dB, weight), ...): weights sum to 1"""
    edges = [0.0] + [u_min * (1 / u_min) ** (i / (K - 1)) for i in range(K)]
    out = []
    for a, b in zip(edges, edges[1:]):
        u = math.sqrt(max(a, u_min / 10) * b)
        g = -math.log1p(-min(u, 1 - 1e-12))
        out.append((10 * math.log10(g), b - a))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _tb(payload, Qm, R, snr_db, gap_db):
    return tb(payload, Qm, R, snr_db, gap_db)


def layout_fading(widths, m, q, mcs, snr_db, mapping, gap_db=1.0, K=40):
    """REs, and the survival probabilities at each fading node"""
    bits = [w * q for w in widths[:m]]
    tbs = [sum(bits)] if mapping == "single" else bits
    res = sum(_tb(b, mcs[0], mcs[1], snr_db, gap_db)[0] for b in tbs) + link.padding_res(bits, *mcs)
    out = []
    for gdb, w in nodes(K):
        s = round(snr_db + gdb, 2)
        p = [_tb(b, mcs[0], mcs[1], s, gap_db)[1] for b in tbs]
        out.append((w, [1 - p[0]] * m if mapping == "single" else [1 - v for v in p]))
    return res, out
