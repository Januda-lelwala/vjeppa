"""Plumbing shared by the training scripts."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, DistributedSampler

from .encoder import build_encoder


def parse_config(description):
    """--config file.yaml, plus dotted overrides such as optim.lr=1e-4."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="e.g. optim.lr=1e-4 data.batch_size=8")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for item in args.overrides:
        key, sep, value = item.partition("=")
        *parents, leaf = key.split(".")
        node = cfg
        for parent in parents:
            node = node.get(parent) if isinstance(node, dict) else None
        if not sep or not isinstance(node, dict) or leaf not in node:
            parser.error(f"unknown override {item!r}; use an existing key, as key=value")
        value = yaml.safe_load(value)
        if isinstance(node[leaf], float):
            value = float(value)  # YAML reads 1e-4 as a string
        node[leaf] = value
    return cfg


def setup(seed):
    """Start distributed training if launched by torchrun. Returns (device, rank, world size)."""
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    for seed_fn in (random.seed, np.random.seed, torch.manual_seed):
        seed_fn(seed + rank)
    return device, rank, world


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def endless_batches(dataset, batch_size, workers, rank=0, world=1, collate_fn=None, seed=0, start_step=0):
    """Yield shuffled batches forever, reshuffling after each pass over the data."""
    sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=seed, drop_last=True)
    loader = DataLoader(dataset, batch_size, sampler=sampler, num_workers=workers, collate_fn=collate_fn,
                        drop_last=True, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                        worker_init_fn=seed_worker)
    if len(loader) == 0:
        raise ValueError(f"{len(dataset)} samples cannot fill a batch of {batch_size} on {world} process(es)")
    epoch = start_step // len(loader)
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def save_checkpoint(path, **state):
    """Write to a temporary file first, so an interrupted save cannot destroy the last one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_pretrained_encoder(path):
    """Rebuild the EMA target encoder from a train.py checkpoint. Returns (encoder, config)."""
    ckpt = load_checkpoint(path)
    encoder = build_encoder(**ckpt["config"]["encoder"])
    encoder.load_state_dict(ckpt["target_encoder"])
    return encoder.eval().requires_grad_(False), ckpt["config"]
