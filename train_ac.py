"""Train the action-conditioned world model (V-JEPA 2-AC) on a frozen encoder.

python train_ac.py --config configs/tiny_ac.yaml
"""

from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from vjepa2 import ACPredictor, ACWorldModel
from vjepa2.data import ReachingDiscs, TrajectoryDataset, to_clip
from vjepa2.optim import build_optimizer, warmup_cosine
from vjepa2.planning import plan
from vjepa2.utils import (autocast, endless_batches, load_checkpoint, load_pretrained_encoder, parse_config,
                          save_checkpoint, setup)


def evaluate_planning(model, size, device, episodes, max_steps=6, angle=0.0, rotation=None, use_state=True):
    """
    Reach goal images in the synthetic environment. Returns the distance to the goal before and
    after each episode. angle: camera angle in degrees, for both the current view and the goal.
    rotation: optional [2, 2] correction for that camera, from planning.fit_rotation.
    """
    before, after = [], []
    for episode in range(episodes):
        rng = torch.Generator().manual_seed(episode)
        state = torch.zeros(ReachingDiscs.ACTION_DIM)
        state[:2] = torch.rand(2, generator=rng) * 0.6 + 0.2
        goal = torch.rand(2, generator=rng) * 0.6 + 0.2
        goal_image = to_clip(ReachingDiscs.render(goal.numpy(), size, angle)[None])[:, 0].to(device)
        before.append((state[:2] - goal).norm().item())
        for _ in range(max_steps):
            frame = to_clip(ReachingDiscs.render(state[:2].numpy(), size, angle)[None])[:, 0].to(device)
            with autocast(device):
                action = plan(model, frame, goal_image, state.to(device) * use_state, samples=64, elites=8,
                              iterations=4, max_action=ReachingDiscs.MAX_ACTION, action_dims=(0, 1))[0].float().cpu()
            if rotation is not None:
                action[:2] = action[:2] @ rotation
            state = state + action
            state[:2] = state[:2].clamp(0.1, 0.9)
        after.append((state[:2] - goal).norm().item())
    return before, after


def main():
    cfg = parse_config(__doc__)
    data, optim = cfg["data"], cfg["optim"]
    device, rank, world = setup(cfg["seed"])
    encoder, pretrain_cfg = load_pretrained_encoder(cfg["checkpoint"])
    size = pretrain_cfg["data"]["size"]
    side = size // encoder.patch_size
    model = ACWorldModel(encoder, ACPredictor((side, side), encoder.embed_dim, **cfg["predictor"])).to(device)
    optimizer = build_optimizer([model.predictor], optim["weight_decay"])

    path, step = Path(cfg["output_dir"]) / "latest.pt", 0
    if path.exists():
        ckpt = load_checkpoint(path)
        model.predictor.load_state_dict(ckpt["predictor"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]

    if data["folder"] is None:
        dataset = ReachingDiscs(data["synthetic_length"], data["num_frames"], size, camera_range=data["camera_range"])
    else:
        dataset = TrajectoryDataset(data["folder"], data["num_frames"], size)
    batches = endless_batches(dataset, data["batch_size"], data["workers"], rank, world, seed=cfg["seed"],
                              start_step=step)
    trainer = DistributedDataParallel(model) if world > 1 else model

    while step < optim["steps"]:
        step += 1
        clips, actions, states = (x.to(device, non_blocking=True) for x in next(batches))
        states = states * cfg["use_state"]
        lr = warmup_cosine(step, optim["warmup_steps"], optim["steps"], optim["start_lr"], optim["lr"],
                           optim["final_lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        with autocast(device):
            teacher_forced, rollout = trainer(clips, actions, states, rollout_steps=cfg["rollout_steps"])
        loss = teacher_forced + rollout
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if rank == 0 and (step % cfg["log_every"] == 0 or step == optim["steps"]):
            print(f"step {step:6d}  teacher-forced {teacher_forced.item():.4f}  rollout {rollout.item():.4f}",
                  flush=True)
        if rank == 0 and (step % cfg["save_every"] == 0 or step == optim["steps"]):
            save_checkpoint(path, predictor=model.predictor.state_dict(), optimizer=optimizer.state_dict(),
                            step=step, config=cfg)
    if rank == 0 and data["folder"] is None and cfg["planning_episodes"]:
        episodes = cfg["planning_episodes"]
        before, after = evaluate_planning(model, size, device, episodes, use_state=cfg["use_state"])
        print(f"planning: mean distance to goal {sum(before) / episodes:.3f} -> {sum(after) / episodes:.3f} "
              f"({episodes} episodes)")
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
