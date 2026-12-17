"""Parameters, GFLOPs, GPU-hours and memory."""

import resource

import torch


def count_params(module, breakdown=None):
    total = sum(p.numel() for p in module.parameters())
    out = {
        "params_total": total,
        "params_millions": round(total / 1e6, 4),
        "model_size_mb_fp32": round(total * 4 / 1024 / 1024, 4),
    }
    for label, path in (breakdown or {}).items():
        sub = module
        for part in path.split("."):
            sub = getattr(sub, part, None)
            if sub is None:
                break
        if sub is not None:
            out[f"params_{label}"] = sum(p.numel() for p in sub.parameters())
    return out


def peak_gpu_mb(device):
    dev = device if isinstance(device, str) else getattr(device, "type", "")
    if not str(dev).startswith("cuda"):
        return {"peak_gpu_mem_alloc_mb": 0.0, "peak_gpu_mem_reserved_mb": 0.0}
    return {
        "peak_gpu_mem_alloc_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 3),
        "peak_gpu_mem_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024 / 1024, 3),
    }


def peak_host_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3)


@torch.no_grad()
def count_gflops(fn, device="cuda"):
    """GFLOPs of one forward pass"""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None

    # the transformer fast path is invisible to the FLOP counter
    mha = getattr(torch.backends, "mha", None)
    prev = mha.get_fastpath_enabled() if mha is not None else None
    try:
        if mha is not None:
            mha.set_fastpath_enabled(False)
        counter = FlopCounterMode(display=False)
        with counter:
            fn()
        return round(counter.get_total_flops() / 1e9, 4)
    except Exception as exc:
        print(f"[resources] FLOP counting failed: {type(exc).__name__}: {exc}")
        return None
    finally:
        if mha is not None:
            mha.set_fastpath_enabled(prev)
