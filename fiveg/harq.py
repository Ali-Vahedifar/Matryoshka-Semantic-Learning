"""HARQ for both methods, and "send more on request" for MSL.

    python -m fiveg.harq --task imgc [--fading indep|static|awgn] [--rounds 4]
"""

import argparse
import json
import math
import os

import numpy as np
import torch

from fiveg import link
from fiveg.tables import clean
from fiveg.fading import nodes
from fiveg.style import SNRS
from fiveg.scoring import table_score

MSL_RUN = {"imgc": "msl_imgc_G10", "textc": "msl_textc_G10", "msa": "msl_msa_G10",
           "vqa": "msl_vqa_G10", "imgr": "msl_imgr_paper_norec"}
TARGET = {"imgr": 20.0}
MSL_Q = (1, 2, 3, 4, 6, 8)
N_TAU = 30


def _cap_vec(Qm, snr):
    C = link.capacity_table()[Qm]
    return np.interp(snr, link.SNR_GRID, C)


def tb_vec(payload, Qm, R, snr, gap_db=1.0):
    """link.tb over an SNR array -> (REs incl"""
    cbs = link.tb_bits(payload)
    s = np.asarray(snr, dtype=np.float64) - gap_db
    C = _cap_vec(Qm, s)
    lin = 10 ** (s / 10)
    V = (1 - 1 / (1 + lin) ** 2) * math.log2(math.e) ** 2
    ok, res = np.ones_like(s), 0
    for k in cbs:
        n = math.ceil(k / (Qm * R))
        res += n
        z = (n * C - k + 0.5 * math.log2(max(n, 2))) / np.sqrt(np.maximum(n * V, 1e-12))
        ok = ok * (1 - 0.5 * torch.erfc(torch.from_numpy(z / math.sqrt(2))).numpy())
    return res + link.padding_res([payload], Qm, R), 1 - ok


def success(payload, mcs, fading):
    """REs [M] and decoding probability [K, M, S]"""
    snr = np.asarray(SNRS)
    if fading == "awgn":
        g, w = np.zeros(1), np.ones(1)
    else:
        nd = nodes()
        g, w = np.array([x[0] for x in nd]), np.array([x[1] for x in nd])
    res = np.zeros(len(mcs))
    p = np.zeros((len(g), len(mcs), len(snr)))
    for mi, (Qm, R) in enumerate(mcs):
        r, bler = tb_vec(payload, Qm, R, snr[None, :] + g[:, None])
        res[mi], p[:, mi] = r, 1 - bler
    if fading == "indep":
        p = (w[:, None, None] * p).sum(0, keepdims=True)
    return res, p, (w if fading == "static" else np.ones(1))


def deliver(chunks, rounds):
    K, M, S = chunks[0][1].shape
    st = np.zeros((rounds + 1, K, M, S))
    st[0] = 1
    Pdel, ERes, ETx = [], [], []
    for res, p in chunks:
        new = np.zeros_like(st)
        etx = np.zeros((K, M, S))
        for u in range(rounds):
            s = st[u]
            fail = np.ones_like(p)
            for k in range(1, rounds - u + 1):
                etx += s * fail
                new[u + k] += s * fail * p
                fail = fail * (1 - p)
        Pdel.append(new.sum(0))
        ETx.append(etx)
        ERes.append(etx * res[None, :, None])
        st = new
    return np.stack(Pdel), np.stack(ERes), np.stack(ETx)


def average(arr, w):
    return np.tensordot(w, arr, axes=([0], [1]))  # [C, K, M, S] -> [C, M, S]


def best_per_snr(acc, res, etx, target, info):
    """acc/res/etx [X, M, S] over X configs -> per SNR the cheapest meeting target"""
    out = []
    ok = acc >= target
    cost = np.where(ok, res, np.inf)
    for si in range(len(SNRS)):
        c = cost[:, :, si]
        if not np.isfinite(c).any():
            out.append(None)
            continue
        x, mi = np.unravel_index(np.argmin(c), c.shape)
        out.append({"res": float(res[x, mi, si]), "acc": float(acc[x, mi, si]),
                    "tx": float(etx[x, mi, si]), "mcs": int(mi), **info(x)})
    return out


def udeepsc(U, mcs, fading, rounds, target):
    S = table_score(U).float().mean(-1).double().numpy()  # [Q, P]
    off = U["offset"]
    acc, res, etx, meta = [], [], [], []
    for qi, q in enumerate(U["q"]):
        if q == 0:
            continue
        lost, recv = S[qi, off[1]], S[qi, off[1] + 1]
        r, p, w = success(U["widths"][0] * q, mcs, fading)
        for rr in range(1, rounds + 1):
            Pd, ER, ET = (average(a, w) for a in deliver([(r, p)], rr))
            acc.append(lost + Pd[0] * (recv - lost))
            res.append(ER[0])
            etx.append(ET[0])
            meta.append({"q": q, "rounds": rr})
    return best_per_snr(np.stack(acc), np.stack(res), np.stack(etx), target, lambda x: meta[x])


def msl(P, mcs, fading, rounds, target, feedback=True):
    G, widths = P["G"], P["widths"]
    sc_all = P["score"].float().numpy()  # [Q, G+1, N]
    cf_all = P["conf"].numpy() if "conf" in P else None
    seg_cache = {}
    best = [None] * len(SNRS)
    for qi, q in enumerate(P["q"]):
        if q not in MSL_Q:
            continue
        sc = sc_all[qi]
        s0 = sc[0].mean()
        for m1 in range(1, G + 1):
            r1 = success(sum(widths[:m1]) * q, mcs, fading)
            more = []
            for j in range(m1, G):
                key = (widths[j] * q, fading)
                if key not in seg_cache:
                    seg_cache[key] = success(widths[j] * q, mcs, fading)
                more.append(seg_cache[key])
            chunks = [r1] + more if feedback else [r1]
            w = r1[2]
            C = len(chunks)
            lev = [m1 + c for c in range(C)]
            prev = [0] + lev[:-1]
            delta = np.stack([sc[lev[c]] - sc[prev[c]] for c in range(C)])  # [C, N]
            if feedback and cf_all is not None:
                cf = cf_all[qi][m1:]  # [C, N]
                taus = [-np.inf] + list(np.quantile(cf, np.linspace(0, 1, N_TAU)[1:-1])) + [np.inf]
            else:
                taus = [-np.inf] if not feedback else [-np.inf, np.inf]
            D, F, info = [], [], []
            for tau in taus:
                if tau == -np.inf:
                    first = np.zeros(sc.shape[1], dtype=int)
                elif tau == np.inf:
                    first = np.full(sc.shape[1], C - 1)
                else:
                    hit = cf >= tau
                    first = np.where(hit.any(0), hit.argmax(0), C - 1)
                for cm in range(C if feedback else 1):
                    if tau == -np.inf and cm > 0:
                        continue
                    last = np.minimum(first, cm)
                    reach = (np.arange(C)[:, None] <= last[None, :])  # [C, N]
                    D.append((delta * reach).mean(1))
                    F.append(reach.mean(1))
                    info.append({"q": q, "m1": m1, "m_max": lev[cm],
                                 "tau": None if not np.isfinite(tau) else float(tau),
                                 "rule": "harq" if tau == -np.inf else ("all" if tau == np.inf else "conf"),
                                 "mean_level_asked": float(np.mean([lev[l] for l in last]))})
            D, F = np.stack(D), np.stack(F)  # [X, C]
            for rr in range(1, rounds + 1):
                Pd, ER, ET = (average(a, w) for a in deliver([(c[0], c[1]) for c in chunks], rr))
                acc = s0 + np.einsum("xc,cms->xms", D, Pd)
                res = np.einsum("xc,cms->xms", F, ER)
                etx = np.einsum("xc,cms->xms", F, ET)
                cand = best_per_snr(acc, res, etx, target, lambda x: {**info[x], "rounds": rr})
                best = [c if (b is None or (c is not None and c["res"] < b["res"])) else b
                        for b, c in zip(best, cand)]
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(MSL_RUN))
    p.add_argument("--fading", default="indep", choices=["indep", "static", "awgn"])
    p.add_argument("--rounds", type=int, default=4, help="max transmissions per item (deadline)")
    p.add_argument("--msl-run", default=None)
    p.add_argument("--target", type=float, default=None, help="default: U-DeepSC's own best (imgr 20 dB)")
    a = p.parse_args()

    mcs = link.mcs_table()
    P = torch.load(f"runs/fiveg/table/{a.msl_run or MSL_RUN[a.task]}/prefix_table.pt", weights_only=False)
    U = torch.load(f"runs/fiveg/table/udeepsc_{a.task}/digital_table.pt", weights_only=False)
    n_m, n_u = P["score"].shape[-1], table_score(U).shape[-1]
    assert n_m == n_u, f"MSL prefix table has {n_m} items, U-DeepSC table {n_u}: rebuild with --limit {n_u}"
    target = a.target if a.target is not None else TARGET.get(a.task)
    if target is None:
        target = clean(U)
        Su = table_score(U).float().mean(-1)
        best_q = float(max(Su[i, U["offset"][1] + 1] for i, q in enumerate(U["q"]) if q))
        if best_q < target:
            target = math.floor(best_q * 1000) / 1000

    rows = {
        "U-DeepSC, one shot": udeepsc(U, mcs, a.fading, 1, target),
        "U-DeepSC + HARQ": udeepsc(U, mcs, a.fading, a.rounds, target),
        "MSL, one shot": msl(P, mcs, a.fading, 1, target, feedback=False),
        "MSL + HARQ": msl(P, mcs, a.fading, a.rounds, target, feedback=False),
        "MSL + feedback": msl(P, mcs, a.fading, a.rounds, target, feedback=True),
    }
    os.makedirs("runs/fiveg/harq", exist_ok=True)
    path = (f"runs/fiveg/harq/{a.task}_{a.fading}_R{a.rounds}"
            + ("" if a.target is None else f"_t{a.target:.4g}") + ".json")
    with open(path, "w") as f:
        json.dump({"task": a.task, "fading": a.fading, "rounds": a.rounds, "target": target,
                   "snrs": SNRS, "mcs": mcs, "rows": rows}, f)

    print(f"{a.task}: target {target:.4g}, fading {a.fading}, max {a.rounds} transmissions")
    show = [s for s in SNRS if s % 5 == 0]
    print("REs per item (expected transmissions) | " + " | ".join(f"{s:g} dB" for s in show))
    for name, r in rows.items():
        cells = []
        for s in show:
            x = r[SNRS.index(s)]
            cells.append("-" if x is None else f"{x['res']:.0f} ({x['tx']:.2f})")
        print(f"  {name:20s} | " + " | ".join(cells))
    for s in (0.0, 10.0, 20.0):
        x = rows["MSL + feedback"][SNRS.index(s)]
        if x:
            print(f"  MSL + feedback @ {s:g} dB: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                                 for k, v in x.items()}))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
