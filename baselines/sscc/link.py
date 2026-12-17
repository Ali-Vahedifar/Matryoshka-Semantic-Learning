"""SSCC link: rate-1/2 code, QPSK, all or nothing."""

import math

import numpy as np

BITS_PER_SYMBOL = 2  # QPSK
CODE_RATE = 0.5
IMPLEMENTATION_GAP_DB = 1.0  # LDPC/Turbo vs capacity


def qpsk_capacity(snr_db):
    """Monte Carlo, bits per channel use"""
    snr = 10.0 ** (snr_db / 10.0)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(200000)
    arg = -2.0 * snr - 2.0 * math.sqrt(snr) * z
    c_bpsk = 1.0 - np.mean(np.log2(1.0 + np.exp(np.clip(arg, -60, 60))))
    return 2.0 * max(c_bpsk, 0.0)


def decoding_threshold_db(rate=CODE_RATE, gap_db=IMPLEMENTATION_GAP_DB):
    """Lowest SNR at which a rate-`rate` QPSK block decodes, plus the gap"""
    need = rate * BITS_PER_SYMBOL
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if qpsk_capacity(mid) < need:
            lo = mid
        else:
            hi = mid
    return hi + gap_db


THRESHOLD_DB = None


def link_delivers(snr_db):
    """Does the fixed rate-1/2 QPSK block decode at this SNR?"""
    global THRESHOLD_DB
    if THRESHOLD_DB is None:
        THRESHOLD_DB = decoding_threshold_db()
    return snr_db >= THRESHOLD_DB


def payload_bits(channel_uses):
    """Information bits carried by `channel_uses` QPSK symbols at rate 1/2"""
    return int(channel_uses * BITS_PER_SYMBOL * CODE_RATE)


def payload_bytes(channel_uses):
    return payload_bits(channel_uses) // 8


if __name__ == "__main__":
    t = decoding_threshold_db()
    print(f"QPSK capacity at 0 dB : {qpsk_capacity(0.0):.4f} bits/symbol")
    print(f"rate-1/2 QPSK needs   : {CODE_RATE * BITS_PER_SYMBOL} bits/symbol")
    print(f"capacity threshold    : {t - IMPLEMENTATION_GAP_DB:+.2f} dB")
    print(f"+ {IMPLEMENTATION_GAP_DB} dB implementation gap = {t:+.2f} dB")
    for uses in (256, 512, 1024, 2048, 4096, 8192):
        print(f"  {uses:5d} channel uses -> {payload_bytes(uses):6d} bytes")
