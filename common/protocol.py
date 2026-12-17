"""Channel and SNR range shared by all methods."""

import math

import torch

SNR_TRAIN_LO = -4.0
SNR_TRAIN_HI = 4.0

SNR_TEST = [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]

SNR_LOW = -4.0  # "low" column of the results table
SNR_HIGH = 12.0  # "high" column

CHANNEL = "awgn"


def sample_snr(generator=None):
    u = torch.rand(1, generator=generator).item()
    return SNR_TRAIN_LO + u * (SNR_TRAIN_HI - SNR_TRAIN_LO)


def noise_std_per_real(snr_db):
    """For unit power per complex symbol"""
    return math.sqrt(1.0 / (2.0 * 10.0 ** (snr_db / 10.0)))


def transmit(x, snr_db, channel=CHANNEL):
    """Normalise to unit power, then add the channel"""
    flat = x.flatten(1)
    power = flat.pow(2).mean(dim=1).clamp_min(1e-8)
    shape = [-1] + [1] * (x.dim() - 1)
    tx = x / torch.sqrt(2.0 * power).view(shape)

    sigma = noise_std_per_real(snr_db)

    if channel == "rayleigh":
        b = tx.size(0)
        hr = torch.randn(b, device=tx.device) / math.sqrt(2.0)
        hi = torch.randn(b, device=tx.device) / math.sqrt(2.0)
        gain = torch.sqrt(hr.pow(2) + hi.pow(2)).view(shape)
        y = gain * tx + sigma * torch.randn_like(tx)
        return y / gain.clamp_min(1e-4)

    return tx + sigma * torch.randn_like(tx)
