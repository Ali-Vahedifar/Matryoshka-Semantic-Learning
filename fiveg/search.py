"""Search over segments, bits, MCS and mapping."""

from fiveg.link import layout, pattern_probs
from fiveg.scoring import table_score


def evaluate_all(T, snrs, mcs, gap_db, mappings=("per-segment", "single"), channel="awgn"):
    """Cost and score of every configuration"""
    if channel != "awgn":
        return _evaluate_fading(T, snrs, mcs, gap_db, mappings, channel)
    acc_pat = table_score(T).float().mean(-1).double()  # [Q, P]
    G, off, widths = T["G"], T["offset"], T["widths"]
    rows = []
    for s in snrs:
        for m in range(1, G + 1):
            for qi, q in enumerate(T["q"]):
                if q == 0:
                    continue
                A = acc_pat[qi, off[m]:off[m] + 2 ** m]
                for mi, mc in enumerate(mcs):
                    for mp in mappings:
                        if mp == "single" and m == 1:
                            continue
                        res, keep = layout(widths, m, q, mc, s, mp, gap_db)
                        acc = float((pattern_probs(keep, mp) * A).sum())
                        rows.append({"snr": s, "m": m, "q": q, "mcs": mi, "Qm": mc[0],
                                     "R": mc[1], "map": mp, "res": res, "acc": acc,
                                     "bler_max": 1 - min(keep), "bler_mean": 1 - sum(keep) / m})
    return rows


def _evaluate_fading(T, snrs, mcs, gap_db, mappings, channel):
    from fiveg.fading import layout_fading
    acc_pat = table_score(T).float().mean(-1).double()  # [Q, P]
    G, off, widths = T["G"], T["offset"], T["widths"]
    rows = []
    for s in snrs:
        for m in range(1, G + 1):
            for qi, q in enumerate(T["q"]):
                if q == 0:
                    continue
                A = acc_pat[qi, off[m]:off[m] + 2 ** m]
                for mi, mc in enumerate(mcs):
                    for mp in mappings:
                        if mp == "single" and m == 1:
                            continue
                        res, pts = layout_fading(widths, m, q, mc, s, mp, gap_db)
                        keep = [sum(w * k[j] for w, k in pts) for j in range(m)]
                        if channel == "rayleigh" or mp == "single":
                            acc = float((pattern_probs(keep, mp) * A).sum())
                        else:
                            acc = float(sum(w * (pattern_probs(k, mp) * A).sum() for w, k in pts))
                        rows.append({"snr": s, "m": m, "q": q, "mcs": mi, "Qm": mc[0],
                                     "R": mc[1], "map": mp, "res": res, "acc": acc,
                                     "bler_max": 1 - min(keep), "bler_mean": 1 - sum(keep) / m})
    return rows


def cheapest(rows, target, **cond):
    ok = [r for r in rows if r["acc"] >= target and all(r[k] == v for k, v in cond.items())]
    return min(ok, key=lambda r: (r["res"], -r["acc"])) if ok else None


def pareto(rows):
    """Lowest-RE configuration for every achievable accuracy (non-dominated set)"""
    front, best = [], -1.0
    for r in sorted(rows, key=lambda r: (r["res"], -r["acc"])):
        if r["acc"] > best:
            front.append(r)
            best = r["acc"]
    return front
