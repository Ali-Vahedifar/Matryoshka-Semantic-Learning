"""Sending policy based on the Age of Incorrect Information (Sec. 4-C).

    python -m MSL.aoii --ckpt runs/msl/msl_imgc/best.pt
"""

import argparse
import json
import os

import torch

from common import protocol
from common.tasks import split_batch
from MSL.eval_msl import load
from MSL.nested import erasure_pattern

CLASS_TASKS = ("imgc", "textc", "vqa")


@torch.no_grad()
def tabulate(model, task, loader, device, snr, erase_p, K, max_samples, na,
             channel, seed=0):
    model.eval()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    G = model.G
    tx, rx, labels, n = [], [], [], 0
    for batch in loader:
        x, target, aux, extra = split_batch(task, batch, device, na)
        xs = model.inputs(task, x)
        zs = model.encode(task, xs)
        b = xs[0].size(0)

        clean = [model.level_output(task, zs, m, None) for m in range(G + 1)]
        if task == "msa":
            tx.append(torch.stack(clean, 1).cpu())
        else:
            tx.append(torch.stack([o.float().log_softmax(-1) for o in clean],
                                  1).half().cpu())

        per_level = [[] for _ in range(G + 1)]
        for _ in range(K):
            keep = {k: erasure_pattern(b, G, erase_p, device, gen)
                    for k in model.keys(task)}
            for m in range(G + 1):
                o = model.level_output(task, zs, m, snr, channel, keep)
                per_level[m].append(o if task == "msa" else o.argmax(-1))
        rx.append(torch.stack([torch.stack(r, -1) for r in per_level], 1).cpu())

        labels.append(target.cpu() if task != "vqa"
                      else torch.stack([extra[0].float(), extra[1].float()], 1).cpu())
        n += b
        if n >= max_samples:
            break
    return {"tx": torch.cat(tx)[:max_samples], "rx": torch.cat(rx)[:max_samples],
            "label": torch.cat(labels)[:max_samples]}


def correct_fn(task, label):
    if task in ("imgc", "textc"):
        return lambda idx, pred: pred == label[idx]
    if task == "msa":
        return lambda idx, pred: (pred > 0) == (label[idx] > 0)
    ans_idx, ans_cnt = label[:, 0].long(), label[:, 1].float()

    def vqa_ok(idx, pred):
        hit = (ans_idx[idx] == pred.view(-1, 1)).float() * ans_cnt[idx]
        return hit.sum(1) >= 3
    return vqa_ok


def simulate(task, tab, cu, policy, S, T, rho, age_src, seed):
    """Run S streams for T slots under `policy`"""
    g = torch.Generator().manual_seed(seed)
    tx, rx = tab["tx"], tab["rx"]
    N, L, K = rx.shape[0], rx.shape[1], rx.shape[2]
    G = L - 1
    ok = correct_fn(task, tab["label"])

    if task == "msa":
        best = tx[:, G]
        def deficit(idx, lvl, cur):
            return (tx[idx, lvl] - best[cur]).abs()
        def tx_pred(idx):
            return (best[idx] > 0).float()
    else:
        yG = tx[:, G].float().argmax(-1)
        lpG = tx[torch.arange(N), G, yG].float()
        def deficit(idx, lvl, cur):
            return (lpG[cur] - tx[idx, lvl, yG[cur]].float()).clamp_min(0)
        def tx_pred(idx):
            return yG[idx]

    cur = torch.randint(N, (S,), generator=g)
    held_idx, held_lvl = cur.clone(), torch.zeros(S, dtype=torch.long)
    held_pred = rx[cur, 0, 0]
    A = torch.zeros(S)
    A_proxy = torch.zeros(S)
    since = torch.zeros(S, dtype=torch.long)
    cost_tab = torch.tensor([float(c) for c in cu])
    tot_A = tot_wrong = tot_cost = tot_send = 0.0

    kind, *par = policy.split(":")
    for t in range(T):
        jump = torch.rand(S, generator=g) < rho
        cur = torch.where(jump, torch.randint(N, (S,), generator=g), cur)
        age = A if age_src == "true" else A_proxy

        if kind == "always":
            m = torch.full((S,), int(par[0]))
        elif kind == "periodic":
            m = torch.where(since + 1 >= int(par[0]), G, 0)
        else:
            eta0 = float(par[0])
            kappa = float(par[1]) if kind != "static" else 0.0
            eta = eta0 * torch.exp(-kappa * age)
            dm = torch.stack([deficit(cur, torch.full((S,), l), cur)
                              for l in range(1, G + 1)], 1)  # [S, G]
            fits = dm <= eta.unsqueeze(1)
            first = torch.where(fits.any(1), fits.float().argmax(1) + 1, G)
            if kind == "aoii-always":
                m = first
            else:
                silent = deficit(held_idx, held_lvl, cur) <= eta
                m = torch.where(silent, 0, first)

        send = m > 0
        r = torch.randint(K, (S,), generator=g)
        new_pred = rx[cur, m, r]
        held_pred = torch.where(send, new_pred, held_pred)
        held_idx = torch.where(send, cur, held_idx)
        held_lvl = torch.where(send, m, held_lvl)
        since = torch.where(send, 0, since + 1)

        wrong = ~ok(cur, held_pred)
        A = torch.where(wrong, A + 1, torch.zeros_like(A))
        if task == "msa":
            proxy_wrong = (held_pred > 0).float() != tx_pred(cur)
        else:
            proxy_wrong = held_pred != tx_pred(cur)
        A_proxy = torch.where(proxy_wrong, A_proxy + 1, torch.zeros_like(A_proxy))

        tot_A += float(A.mean())
        tot_wrong += float(wrong.float().mean())
        tot_cost += float(cost_tab[m].mean())
        tot_send += float(send.float().mean())
    return {"policy": policy, "mean_aoii": tot_A / T,
            "p_incorrect": tot_wrong / T, "channel_uses_per_slot": tot_cost / T,
            "tx_fraction": tot_send / T}


def policy_grid(G):
    etas = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    kappas = [0.1, 0.3, 1.0]
    out = [f"always:{m}" for m in range(1, G + 1)]
    out += [f"periodic:{p}" for p in (1, 2, 3, 5, 10, 20)]
    out += [f"static:{e}" for e in etas]
    out += [f"aoii:{e}:{k}" for e in etas for k in kappas]
    out += [f"aoii-always:{e}:{k}" for e in etas for k in kappas]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--snr", type=float, default=protocol.SNR_LOW)
    p.add_argument("--erase", type=float, default=0.25)
    p.add_argument("--rho", type=float, default=0.05,
                   help="per-slot probability that the source changes")
    p.add_argument("--streams", type=int, default=2000)
    p.add_argument("--slots", type=int, default=2000)
    p.add_argument("--realisations", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=5000)
    p.add_argument("--age", choices=["proxy", "true"], default="proxy")
    p.add_argument("--targets", default=None,
                   help="mean-AoII bounds A_bar; default: 1.0/1.1/1.25/1.5/2x "
                        "the lowest AoII any policy reached")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, args, loaders, meta = load(a.ckpt, device, a.data)
    task = a.task or args.tasks.split(",")[0]
    assert task in CLASS_TASKS + ("msa",), \
        f"AoII needs a task with a correct/incorrect decision, not {task}"
    tab = tabulate(model, task, loaders[task][1], device, a.snr, a.erase,
                   a.realisations, a.max_samples, meta.get("num_answers"),
                   args.channel, a.seed)
    cu = [model.channel_uses(task, m) for m in range(model.G + 1)]

    rows = []
    for pol in policy_grid(model.G):
        rows.append(simulate(task, tab, cu, pol, a.streams, a.slots, a.rho,
                             a.age, a.seed))
        r = rows[-1]
        print(f"{pol:24s} AoII {r['mean_aoii']:7.3f}  P(wrong) {r['p_incorrect']:.3f}"
              f"  cu/slot {r['channel_uses_per_slot']:8.2f}  tx {r['tx_fraction']:.3f}",
              flush=True)

    best = {}
    floor = min(r["mean_aoii"] for r in rows)
    targets = ([float(v) for v in a.targets.split(",")] if a.targets else
               [round(floor * f, 4) for f in (1.0, 1.1, 1.25, 1.5, 2.0)])
    for tgt in targets:
        feas = [r for r in rows if r["mean_aoii"] <= tgt]
        fam = {}
        for r in feas:
            f = r["policy"].split(":")[0]
            if f not in fam or r["channel_uses_per_slot"] < fam[f]["channel_uses_per_slot"]:
                fam[f] = r
        best[str(tgt)] = fam
    print("\nCheapest policy per family meeting mean AoII <= A_bar:")
    for tgt, fam in best.items():
        print(f"  A_bar={tgt}: " + "  ".join(
            f"{f}={r['channel_uses_per_slot']:.1f}cu ({r['policy']})"
            for f, r in sorted(fam.items(), key=lambda kv: kv[1]["channel_uses_per_slot"])))

    out = os.path.join(os.path.dirname(a.ckpt),
                       f"aoii_{task}_snr{a.snr:g}_eps{a.erase:g}_rho{a.rho:g}_{a.age}.json")
    with open(out, "w") as f:
        json.dump({"config": vars(a), "channel_uses": cu, "rows": rows,
                   "cheapest": best}, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
