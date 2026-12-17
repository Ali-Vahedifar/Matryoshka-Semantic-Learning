"""Nested embedding and the channel (Sec. 3)."""

import torch

from common import protocol


def segment_widths(D, G):
    if D % (1 << (G - 1)):
        raise ValueError(f"D={D} is not divisible by 2^(G-1)={1 << (G - 1)}")
    return [D >> (G - 1)] + [D >> (G - j + 1) for j in range(2, G + 1)]


def prefix_width(D, G, m):
    return 0 if m == 0 else D >> (G - m)


def channel_uses(dims, G, m):
    """Two real values per channel use"""
    return sum(prefix_width(D, G, m) for D in dims) // 2


def normalize(x):
    """Unit power per complex symbol"""
    power = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-8)
    return x / torch.sqrt(2.0 * power)


def erasure_pattern(batch, G, p, device, generator=None):
    """Each segment survives with probability 1 - p"""
    if p <= 0:
        return torch.ones(batch, G, dtype=torch.bool, device=device)
    u = torch.rand(batch, G, generator=generator)
    return (u >= p).to(device)


def expand_keep(keep_m, widths):
    """[B, m] segment mask -> [B, sum(widths[:m])] coordinate mask"""
    reps = torch.tensor(widths[: keep_m.size(1)], device=keep_m.device)
    return keep_m.repeat_interleave(reps, dim=1)


def send_prefix(zs, order, dims, G, m, snr_db, channel, keep=None):
    """Send the first m segments of every modality"""
    b = next(iter(zs.values())).size(0)
    if m == 0:
        empty = {k: zs[k].new_zeros(b, 0) for k in order}
        return empty, dict(empty)

    sizes = [prefix_width(dims[k], G, m) for k in order]
    x = normalize(torch.cat([zs[k][:, :w] for k, w in zip(order, sizes)], 1))
    y = x if snr_db is None else protocol.transmit(x, snr_db, channel)

    sent = dict(zip(order, torch.split(x, sizes, dim=1)))
    received = dict(zip(order, torch.split(y, sizes, dim=1)))
    if keep is not None:
        for k in order:
            widths = segment_widths(dims[k], G)
            mask = expand_keep(keep[k][:, :m], widths).to(y.dtype)
            received[k] = received[k] * mask
    return sent, received
