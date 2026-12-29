"""Test the rotation fix for turned cameras on trained tiny world models (synthetic data only).

python eval_camera.py runs/camera/fixed_s0/latest.pt [more checkpoints]

For each camera angle: make random moves, let the model infer them, fit one rotation, then plan
with and without it. "move error" is relative to the size of the real moves. Writes
camera_eval.json next to each checkpoint.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from train_ac import evaluate_planning
from vjepa2 import ACPredictor, ACWorldModel
from vjepa2.data import ReachingDiscs, to_clip
from vjepa2.planning import fit_rotation, plan
from vjepa2.utils import autocast, load_checkpoint, load_pretrained_encoder

ANGLES = (0, 20, 40, 60, 90, 135, 180)
MOVES = (1, 2, 4, 8, 16, 32)
PLANNING_MOVES = 8  # calibration moves used when planning
REPEATS = 3  # independent sets of calibration moves
EPISODES = 30
# Goals nearer than this overlap the disc in the current view. Beyond it the feature distance hardly
# changes with the action, so planning is unreliable at every camera angle, turned or not.
NEAR = 0.25
SUCCESS = 0.05


def rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return torch.tensor([[c, -s], [s, c]])


def angle_between(a, b):
    """Degrees between two rotations."""
    r = a.T @ b
    return abs(math.degrees(math.atan2(r[1, 0].item(), r[0, 0].item())))


def success(before, after, near):
    """Share of episodes that end within SUCCESS of the goal, for near or for far goals."""
    return np.mean([end < SUCCESS for start, end in zip(before, after) if (start < NEAR) == near])


def random_moves(model, size, device, angle, count, use_state, seed):
    """Random walk under a turned camera. Returns inferred and executed moves, [count, 2] each."""
    rng = np.random.default_rng((seed, angle))
    position, inferred, executed = rng.uniform(0.3, 0.7, 2), [], []
    while len(executed) < count:
        # Length and direction are drawn separately, so no direction is favoured or clipped.
        length, heading = rng.uniform(0.05, 0.15), rng.uniform(0, 2 * math.pi)
        after = position + length * np.array([math.cos(heading), math.sin(heading)])
        if np.any(np.abs(after - 0.5) > 0.3):
            continue
        frame, target = (to_clip(ReachingDiscs.render(p, size, angle)[None])[:, 0].to(device)
                         for p in (position, after))
        state = torch.zeros(ReachingDiscs.ACTION_DIM, device=device)
        if use_state:
            state[:2] = torch.from_numpy(position)
        with autocast(device):
            action = plan(model, frame, target, state, samples=64, elites=8, iterations=4,
                          max_action=ReachingDiscs.MAX_ACTION, action_dims=(0, 1))[0, :2]
        inferred.append(action.float().cpu())
        executed.append(torch.from_numpy(after - position).float())
        position = after
    return torch.stack(inferred), torch.stack(executed)


def evaluate(path, device):
    ckpt = load_checkpoint(path)
    cfg = ckpt["config"]
    encoder, pretrain_cfg = load_pretrained_encoder(cfg["checkpoint"])
    size = pretrain_cfg["data"]["size"]
    side = size // encoder.patch_size
    model = ACWorldModel(encoder, ACPredictor((side, side), encoder.embed_dim, **cfg["predictor"]))
    model.predictor.load_state_dict(ckpt["predictor"])
    model.to(device).eval()
    use_state, results = cfg.get("use_state", True), []  # older checkpoints predate these two options
    camera_range = cfg["data"].get("camera_range", 0.0)
    print(f"\n{path}  camera_range {camera_range}  use_state {use_state}", flush=True)
    for angle in ANGLES:
        torch.manual_seed(angle)
        sets = [random_moves(model, size, device, angle, max(MOVES), use_state, seed) for seed in range(REPEATS)]
        reference = fit_rotation(torch.cat([a for a, _ in sets]), torch.cat([b for _, b in sets]))
        inferred, executed = torch.cat([a for a, _ in sets]), torch.cat([b for _, b in sets])
        row = {
            "angle": angle,
            "model_axis_error": angle_between(torch.eye(2), reference),
            # Error left after the best single rotation, relative to always inferring no move (1.0).
            "residual_before": ((inferred - executed).norm(dim=1).mean() / executed.norm(dim=1).mean()).item(),
            "residual_after": ((inferred @ reference - executed).norm(dim=1).mean()
                               / executed.norm(dim=1).mean()).item(),
            "fit_error_vs_camera": {n: [angle_between(fit_rotation(a[:n], b[:n]), rotation(angle)) for a, b in sets]
                                    for n in MOVES},
        }
        fitted = fit_rotation(sets[0][0][:PLANNING_MOVES], sets[0][1][:PLANNING_MOVES])
        for name, fix in (("uncorrected", None), ("corrected", fitted), ("true_angle", rotation(angle))):
            torch.manual_seed(angle)
            row["before"], row[name] = evaluate_planning(model, size, device, EPISODES, angle=angle, rotation=fix,
                                                         use_state=use_state)
        results.append(row)
        print(f"  {angle:4d} deg  axis error {row['model_axis_error']:5.1f}  move error {row['residual_before']:.2f}"
              f" -> {row['residual_after']:.2f}", end="")
        for near, label in ((True, "near"), (False, "far")):
            rates = [success(row["before"], row[k], near) for k in ("uncorrected", "corrected", "true_angle")]
            print(f"  {label} goals reached {rates[0]:4.0%} -> {rates[1]:4.0%} (true angle {rates[2]:4.0%})", end="")
        print(flush=True)
    out = {"camera_range": camera_range, "use_state": use_state, "seed": cfg["seed"], "results": results}
    Path(path).with_name("camera_eval.json").write_text(json.dumps(out))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in sys.argv[1:]:
        evaluate(path, device)


if __name__ == "__main__":
    main()
