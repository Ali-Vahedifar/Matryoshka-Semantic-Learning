"""MSL training loss: prefix risks + erasure loss + masked reconstruction."""

import random

import torch
import torch.nn.functional as F

from common.tasks import task_loss
from MSL import masking
from MSL.model import TASK_MODS
from MSL.nested import erasure_pattern


def level_weights(G, mode="uniform"):
    if mode == "uniform":
        return [1.0] * (G + 1)
    if mode == "no-prior":
        return [0.0] + [1.0] * G
    if mode.startswith("full:"):
        return [1.0] * G + [float(mode.split(":")[1])]
    raise ValueError(mode)


def draw_input_masks(model, task, xs, cfg, training=True, ratio=None,
                     rows=None):
    """Per-modality drop masks (None where a modality is not masked)"""
    b = xs[0].size(0)
    if rows is None:
        if not training or cfg.lambda_rec <= 0 or cfg.mask_frac <= 0:
            return None
        rows = torch.rand(b, device=xs[0].device) < cfg.mask_frac
    drops = []
    for x, (_, kind, _) in zip(xs, TASK_MODS[task]):
        if kind == "image":
            r = cfg.mask_img if ratio is None else ratio
            drops.append(masking.mask_image(x, r, rows))
        elif kind == "tokens":
            r = cfg.mask_txt if ratio is None else ratio
            drops.append(masking.mask_tokens(x, r, rows))
        else:
            r = cfg.mask_seq if ratio is None else ratio
            drops.append(masking.mask_frames(x, r, rows))
    return drops


def msl_loss(model, task, x, target, aux, cfg, snr_db, channel):
    xs = model.inputs(task, x)
    drops = draw_input_masks(model, task, xs, cfg)
    zs = model.encode(task, xs, drops)
    b, G, dev = xs[0].size(0), model.G, xs[0].device
    keys = model.keys(task)
    w = level_weights(G, cfg.level_weights)

    keep = {k: erasure_pattern(b, G, cfg.erase_p, dev) for k in keys}
    risk, parts = 0.0, {}
    for m in range(G + 1):
        if w[m] == 0:
            continue
        out = model.level_output(task, zs, m, snr_db, channel, keep, aux)
        loss = task_loss(out, target, task)
        risk = risk + w[m] * loss
        parts[m] = loss.detach()
    total, logs = risk, {"risk": float(risk)}

    if cfg.lambda_ers > 0 and cfg.restorer:
        m = random.randint(1, G)
        keep2 = {k: erasure_pattern(b, G, cfg.erase_p_ers, dev) for k in keys}
        sent, zhat = model.restore(task, zs, m, snr_db, channel, keep2)
        l_ers = sum(F.mse_loss(zhat[k], sent[k].detach()) for k in keys)
        total = total + cfg.lambda_ers * l_ers
        logs["ers"] = float(l_ers)

    if drops is not None and cfg.lambda_rec > 0:
        rows = drops[0].flatten(1).any(1)
        for d in drops[1:]:
            rows = rows | d.flatten(1).any(1)
        if bool(rows.any()):
            m = random.randint(1, G)
            sub = {k: z[rows] for k, z in zs.items()}
            _, zhat = model.restore(task, sub, m, None, channel, None)
            l_rec = 0.0
            for i, (k, kind, var) in enumerate(TASK_MODS[task]):
                head = model.rec[model.rec_name(k, var)]
                pred = head(zhat[k], m, int(rows.sum()))
                l_rec = l_rec + masking.rec_loss(kind, pred, xs[i][rows],
                                                 drops[i][rows])
            total = total + cfg.lambda_rec * l_rec
            logs["rec"] = float(l_rec)

    return total, parts, logs
