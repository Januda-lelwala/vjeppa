import math

import torch


def build_optimizer(modules, weight_decay, betas=(0.9, 0.999), eps=1e-8):
    params = [(n, p) for m in modules for n, p in m.named_parameters() if p.requires_grad]
    no_decay = [p for n, p in params if p.ndim == 1 or "bias" in n]
    decay = [p for n, p in params if not (p.ndim == 1 or "bias" in n)]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=0.0, betas=betas, eps=eps)


def warmup_cosine(step, warmup, total, start_lr, lr, final_lr):
    """step counts from 1. Pass a stretched total to stop before the cosine finishes."""
    if step < warmup:
        return start_lr + (lr - start_lr) * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return final_lr + (lr - final_lr) * 0.5 * (1 + math.cos(math.pi * progress))
