"""Train an attentive probe on frozen features and report held-out accuracy.

python eval_probe.py --config configs/tiny_probe.yaml
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vjepa2 import AttentiveClassifier, build_encoder
from vjepa2.data import EvalTransform, MovingDiscs, TrainTransform, VideoDataset
from vjepa2.optim import build_optimizer, warmup_cosine
from vjepa2.utils import autocast, endless_batches, load_pretrained_encoder, parse_config, setup


def build_datasets(cfg, clip_cfg):
    frames, size = clip_cfg["num_frames"], clip_cfg["size"]
    if cfg["train_list"] is None:
        return (MovingDiscs(cfg["synthetic_train"], frames, size, seed=1),
                MovingDiscs(cfg["synthetic_val"], frames, size, seed=2), MovingDiscs.num_classes)
    # No flips: they would corrupt direction-sensitive labels (as in Something-Something).
    train = VideoDataset(cfg["train_list"], frames, clip_cfg["fps"], TrainTransform(size, flip=False))
    val = VideoDataset(cfg["val_list"], frames, clip_cfg["fps"], EvalTransform(size), random_start=False)
    return train, val, cfg["num_classes"]


def main():
    cfg = parse_config(__doc__)
    device, _, world = setup(cfg["seed"])
    if world > 1:
        raise SystemExit("eval_probe.py runs on a single process")
    encoder, pretrain_cfg = load_pretrained_encoder(cfg["checkpoint"])
    if cfg["random_encoder"]:  # baseline: what the probe manages without pretraining
        encoder = build_encoder(**pretrain_cfg["encoder"]).eval().requires_grad_(False)
    encoder.to(device)
    train, val, num_classes = build_datasets(cfg["data"], pretrain_cfg["data"])
    probe = AttentiveClassifier(encoder.embed_dim, num_classes, **cfg["probe"]).to(device)
    optimizer = build_optimizer([probe], cfg["weight_decay"])

    batches = endless_batches(train, cfg["batch_size"], cfg["workers"], seed=cfg["seed"])
    for step in range(1, cfg["steps"] + 1):
        clips, labels = next(batches)
        for group in optimizer.param_groups:
            group["lr"] = warmup_cosine(step, 0, cfg["steps"], 0.0, cfg["lr"], 0.0)
        with autocast(device):
            loss = F.cross_entropy(probe(encoder(clips.to(device))), labels.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % cfg["log_every"] == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}", flush=True)

    probe.eval()
    correct = 0
    with torch.no_grad(), autocast(device):
        for clips, labels in DataLoader(val, cfg["batch_size"], num_workers=cfg["workers"]):
            correct += (probe(encoder(clips.to(device))).argmax(1).cpu() == labels).sum().item()
    print(f"accuracy {correct / len(val):.3f}  (chance {1 / num_classes:.3f}, {len(val)} clips)")


if __name__ == "__main__":
    main()
