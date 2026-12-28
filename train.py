"""V-JEPA 2 self-supervised pretraining.

python train.py --config configs/tiny_synthetic.yaml
torchrun --nproc_per_node=8 train.py --config configs/vitl16_256.yaml
"""

import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from vjepa2 import VJEPA2, MaskCollator, MaskGenerator, Predictor, build_encoder
from vjepa2.data import MovingDiscs, TrainTransform, VideoDataset
from vjepa2.optim import build_optimizer, warmup_cosine
from vjepa2.utils import autocast, endless_batches, load_checkpoint, parse_config, save_checkpoint, setup


def build_dataset(cfg):
    transform = TrainTransform(cfg["size"], tuple(cfg["crop_scale"]))
    if cfg["list_file"] is None:
        return MovingDiscs(cfg["synthetic_length"], cfg["num_frames"], cfg["size"], transform)
    return VideoDataset(cfg["list_file"], cfg["num_frames"], cfg["fps"], transform)


def main():
    cfg = parse_config(__doc__)
    data, optim = cfg["data"], cfg["optim"]
    device, rank, world = setup(cfg["seed"])

    encoder = build_encoder(**cfg["encoder"])
    side = data["size"] // encoder.patch_size
    grid = (data["num_frames"] // encoder.tubelet_size, side, side)
    predictor = Predictor(grid[1:], encoder.embed_dim, num_mask_tokens=len(cfg["masks"]),
                          checkpointing=encoder.checkpointing, **cfg["predictor"])
    model = VJEPA2(encoder, predictor).to(device)
    optimizer = build_optimizer([model.encoder, model.predictor], optim["weight_decay"])

    path, step = Path(cfg["output_dir"]) / "latest.pt", 0
    if path.exists():
        ckpt = load_checkpoint(path)
        for name in ("encoder", "target_encoder", "predictor"):
            getattr(model, name).load_state_dict(ckpt[name])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        if rank == 0:
            print(f"resuming {path} at step {step}")

    trainer = DistributedDataParallel(model) if world > 1 else model
    collator = MaskCollator([MaskGenerator(grid, **m) for m in cfg["masks"]], start_step=step, seed=cfg["seed"])
    batches = endless_batches(build_dataset(data), data["batch_size"], data["workers"], rank, world, collator,
                              cfg["seed"], step)

    start, first = time.time(), step
    while step < optim["steps"]:
        step += 1
        (clips, _), masks = next(batches)
        clips = clips.to(device, non_blocking=True)
        masks = [tuple(m.to(device, non_blocking=True) for m in pair) for pair in masks]

        lr = warmup_cosine(step, optim["warmup_steps"], optim["steps"] * optim["schedule_stretch"],
                           optim["start_lr"], optim["lr"], optim["final_lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        with autocast(device):
            loss, feature_std = trainer(clips, masks)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.update_target(optim["ema"])

        if rank == 0 and (step % cfg["log_every"] == 0 or step == optim["steps"]):
            speed = (time.time() - start) / (step - first)
            print(f"step {step:6d}  loss {loss.item():.4f}  feature_std {feature_std.item():.3f}  "
                  f"lr {lr:.2e}  {speed:.2f}s/step", flush=True)
        if rank == 0 and (step % cfg["save_every"] == 0 or step == optim["steps"]):
            save_checkpoint(path, encoder=model.encoder.state_dict(), predictor=model.predictor.state_dict(),
                            target_encoder=model.target_encoder.state_dict(), optimizer=optimizer.state_dict(),
                            step=step, config=cfg)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
