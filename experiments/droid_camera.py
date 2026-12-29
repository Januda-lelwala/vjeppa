"""Does the rotation fix help Meta's released V-JEPA 2-AC on real robot video from an unfamiliar side?

.venv/bin/modal run experiments/droid_camera.py --stage prepare   # once: weights and episodes
.venv/bin/modal run experiments/droid_camera.py --stage dev       # a few episodes, to check the setup
.venv/bin/modal run experiments/droid_camera.py --stage main      # the test
.venv/bin/modal run experiments/droid_camera.py --stage analyse   # print the saved results again

Each DROID episode was filmed from the robot's left and right at once. Meta trained on the left cameras
only. For pairs of frames, the model infers the (x, y, z) move that best explains the second frame. A
rotation is fitted on the first CALIBRATION moves of an episode and scored on its later moves.

With --mirror, the images are also flipped left to right, so a right camera looks like a left one. The
robot state and the known wrist rotation are mirrored to match, and the inferred sideways move is flipped
back. Nothing is fitted. Mirrored left cameras are the control: they should get worse.

.venv/bin/modal run experiments/droid_camera.py --stage main --mirror   # after the main test

Main measure, fixed before the test was run: mean horizontal direction error on the later moves of the
right cameras, with and without the rotation (or the mirroring), paired by episode. Development episodes
are not in the test.
"""

import json
import math
import os
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

META_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
WEIGHTS = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt"
DROID = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/"
EXTRINSICS = "https://huggingface.co/KarlP/droid/resolve/main/cam2base_extrinsic_superset.json"
ROOT = Path("/runs/droid")

DEV, MAIN = 6, 72  # episodes
CALIBRATION, HELD_OUT = 8, 16  # moves per episode (at most HELD_OUT are scored)
MIN_HELD_OUT = 6
MIN_MOVE, MAX_COMPONENT = 0.025, 0.075  # metres: horizontal length, and Meta's bound on each axis
MIRROR = [1, -1, 1, -1, 1, -1, 1]  # signs of (x, y, z, roll, pitch, yaw, gripper) in a left-right mirror
SEARCH_BOUND = 0.1  # wider than MAX_COMPONENT, so the search edge does not distort directions

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "torchvision", "numpy", "scipy", "h5py", "av", "timm", "einops", "requests")
    .run_commands("git clone https://github.com/facebookresearch/vjepa2 /meta",
                  f"cd /meta && git checkout {META_COMMIT}")
    .add_local_dir("vjepa2", "/project/vjepa2", ignore=["**/__pycache__"])
)
app = modal.App("vjepa2-droid-camera", image=image)
runs = modal.Volume.from_name("vjepa2-runs", create_if_missing=True)


@app.function(cpu=4, memory=32768, timeout=3600, volumes={"/runs": runs}, ephemeral_disk=524288)
def prepare_weights():
    """Keep only the encoder and predictor, in half precision."""
    import torch

    out = ROOT / "vjepa2-ac-vitg-slim.pt"
    if out.exists():
        return "weights already there"
    torch.hub.download_url_to_file(WEIGHTS, "/tmp/full.pt", progress=False)
    ckpt = torch.load("/tmp/full.pt", map_location="cpu", weights_only=True, mmap=True)
    slim = {name: {k.replace("module.", "").replace("backbone.", ""): v.to(torch.bfloat16)
                   for k, v in ckpt[name].items()} for name in ("encoder", "predictor")}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out)
    runs.commit()
    return f"weights saved; checkpoint held {list(ckpt)}, epoch {ckpt.get('epoch')}"


@app.function(timeout=600)
def choose_episodes(count):
    """Random episodes with both side cameras calibrated: labs take turns, one per lab and day."""
    import random

    import requests

    entries = requests.get(EXTRINSICS, timeout=120).json()
    by_lab = {}
    for uuid, entry in sorted(entries.items()):
        cameras = [k for k, v in entry.items() if isinstance(v, list)]
        lab, day = uuid.split("+")[0], entry["relative_path"].split("/")[2]
        if len(cameras) == 2 and "/success/" in entry["relative_path"]:
            by_lab.setdefault(lab, {}).setdefault(day, []).append((uuid, entry))
    rng, queues = random.Random(0), []
    for lab in sorted(by_lab):
        picks = [rng.choice(by_lab[lab][day]) for day in sorted(by_lab[lab])]
        rng.shuffle(picks)
        queues.append(picks)
    chosen = []
    while len(chosen) < count and any(queues):
        for picks in queues:
            if picks:
                chosen.append(picks.pop())
    return chosen[:count]


@app.function(cpu=2, memory=8192, timeout=900, volumes={"/runs": runs}, max_containers=40)
def prepare_episode(item):
    """Pick the moves and save just their frames. Returns None if the episode has too few."""
    import av
    import h5py
    import numpy as np
    import requests
    import torch
    from scipy.spatial.transform import Rotation

    uuid, entry = item
    out = ROOT / "episodes" / f"{uuid}.npz"
    base = DROID + entry["relative_path"] + "/"

    def fetch(name, path):
        reply = requests.get(base + requests.utils.quote(name), timeout=300)
        reply.raise_for_status()
        Path(path).write_bytes(reply.content)

    try:
        fetch(f"metadata_{uuid}.json", "/tmp/meta.json")
        fetch("trajectory.h5", "/tmp/t.h5")
        meta = json.loads(Path("/tmp/meta.json").read_text())
        for side in ("left", "right"):
            fetch("recordings/MP4/" + meta[f"{side}_mp4_path"].split("/")[-1], f"/tmp/{side}.mp4")
    except requests.HTTPError as error:
        return {"uuid": uuid, "skipped": f"download: {error.response.status_code}"}

    with h5py.File("/tmp/t.h5") as f:
        robot = f["observation"]["robot_state"]
        gripper = np.array(robot["gripper_position"])[:, None]
        states = np.concatenate([np.array(robot["cartesian_position"]), gripper], 1)
    lengths, rates = [], []
    for side in ("left", "right"):
        with av.open(f"/tmp/{side}.mp4") as video:
            stream = video.streams.video[0]
            lengths.append(stream.frames)
            rates.append(float(stream.average_rate))
    stride = math.ceil(rates[0] / 4)  # as in Meta's loader: 4 fps by the file's own frame rate
    usable = min(len(states), *lengths)

    moves, start = [], 0
    while start + stride < usable:
        delta = states[start + stride] - states[start]
        if np.hypot(*delta[:2]) >= MIN_MOVE and np.abs(delta[:3]).max() <= MAX_COMPONENT:
            moves.append((start, start + stride))
            start += stride  # moves never overlap
        else:
            start += 3
    if len(moves) < CALIBRATION + MIN_HELD_OUT:
        return {"uuid": uuid, "skipped": f"only {len(moves)} moves", "rate": rates[0], "frames": lengths,
                "states": len(states)}
    later = moves[CALIBRATION:]
    keep = np.unique(np.linspace(0, len(later) - 1, min(HELD_OUT, len(later))).round().astype(int))
    moves = moves[:CALIBRATION] + [later[i] for i in keep]

    needed, frames, azimuths = sorted({i for m in moves for i in m}), {}, {}
    for side in ("left", "right"):
        found = {}
        with av.open(f"/tmp/{side}.mp4") as video:
            for i, frame in enumerate(video.decode(video=0)):
                if i in needed:
                    x = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)[None].float()
                    height, width = x.shape[-2:]
                    # Meta's transform always ends in this central crop, squeezed to a square.
                    crop = min(width, round(height * 1.35))
                    left = (width - crop) // 2
                    x = torch.nn.functional.interpolate(x[..., left : left + crop], size=(256, 256), mode="bilinear",
                                                        align_corners=False)
                    found[i] = x[0].round().byte().numpy()
                if i >= needed[-1]:
                    break
        frames[side] = np.stack([found[i] for i in needed])
        pose = entry[meta[f"{side}_mp4_path"].split("/")[-1].split(".")[0]]
        look = Rotation.from_euler("xyz", pose[3:]).as_matrix()[:, 2]
        # 0: looking out from behind the robot; 90: from its left; -90: from its right.
        azimuths[side] = -math.degrees(math.atan2(look[1], look[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, states=states[needed].astype(np.float32), left=frames["left"], right=frames["right"],
             moves=np.searchsorted(needed, np.array(moves)), azimuth=[azimuths["left"], azimuths["right"]])
    runs.commit()
    return {"uuid": uuid, "moves": len(moves), "rate": rates[0], "frames": lengths, "states": len(states),
            "stride": stride, "azimuth": azimuths}


@app.cls(gpu="H100", cpu=4, memory=16384, timeout=1800, volumes={"/runs": runs}, max_containers=24)
class Model:
    @modal.enter()
    def load(self):
        import sys

        sys.path[:0] = ["/meta", "/project"]
        import torch
        from src.models.ac_predictor import vit_ac_predictor
        from src.models.vision_transformer import vit_giant_xformers

        size = dict(img_size=(256, 256), patch_size=16, num_frames=64, tubelet_size=2)
        with torch.device("cuda"):
            self.encoder = vit_giant_xformers(use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
                                              use_rope=True, **size)
            self.predictor = vit_ac_predictor(embed_dim=self.encoder.embed_dim, **size)
        weights = torch.load(ROOT / "vjepa2-ac-vitg-slim.pt", map_location="cuda", weights_only=True)
        print("encoder keys:", self.encoder.load_state_dict(weights["encoder"], strict=False))
        self.predictor.load_state_dict(weights["predictor"])
        self.encoder.eval(), self.predictor.eval()

    def encode(self, frames):
        import torch
        import torch.nn.functional as F

        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(3, 1, 1) * 255
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(3, 1, 1) * 255
        out = []
        for chunk in torch.from_numpy(frames).split(16):
            x = ((chunk.cuda().float() - mean) / std).unsqueeze(2).repeat(1, 1, 2, 1, 1)
            out.append(F.layer_norm(self.encoder(x).float(), (self.encoder.embed_dim,)))
        return torch.cat(out)

    def infer(self, now, goal, state, action, samples, elites, iterations):
        """CEM over (x, y, z). The recorded rotation and gripper change are given to the model."""
        import torch
        import torch.nn.functional as F

        mean, std = torch.zeros(3, device="cuda"), torch.full((3,), 0.05, device="cuda")
        now, states = now.expand(samples, -1, -1), state.expand(samples, 1, -1)
        for _ in range(iterations):
            actions = action.repeat(samples, 1)
            actions[:, :3] = (mean + std * torch.randn(samples, 3, device="cuda")).clamp(-SEARCH_BOUND, SEARCH_BOUND)
            predicted = self.predictor(now, actions[:, None], states).float()
            cost = (F.layer_norm(predicted, (predicted.size(-1),)) - goal).abs().mean(dim=(1, 2))
            best = actions[cost.topk(elites, largest=False).indices, :3]
            mean, std = best.mean(0), best.std(0)
        return mean

    @modal.method()
    def episode(self, uuid, sides=("left", "right"), samples=96, elites=10, iterations=6):
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation

        runs.reload()
        data = np.load(ROOT / "episodes" / f"{uuid}.npz")
        states, result = data["states"], {"uuid": uuid, "azimuth": data["azimuth"].tolist()}
        executed = []
        for a, b in data["moves"]:
            turn = (Rotation.from_euler("xyz", states[b, 3:6]) * Rotation.from_euler("xyz", states[a, 3:6]).inv())
            executed.append(np.concatenate([states[b, :3] - states[a, :3], turn.as_euler("xyz"),
                                            states[b, 6:] - states[a, 6:]]))
        executed = torch.tensor(np.stack(executed), dtype=torch.float32, device="cuda")
        poses = torch.from_numpy(states).cuda()
        result["executed"] = executed[:, :3].tolist()
        for side in sides:
            torch.manual_seed(0)
            frames, signs = data[side.split()[0]], torch.ones(7, device="cuda")
            if side.endswith("mirrored"):
                frames, signs = frames[..., ::-1].copy(), torch.tensor(MIRROR, device="cuda").float()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.encode(frames)
                result[side] = [(self.infer(z[a : a + 1], z[b : b + 1], poses[a] * signs, move * signs, samples,
                                            elites, iterations) * signs[:3]).tolist()
                                for (a, b), move in zip(data["moves"], executed)]
        return result


@app.function(cpu=2, volumes={"/runs": runs})
def analyse(name, results=None):
    import sys

    sys.path.insert(0, "/project")
    import numpy as np
    import torch
    from vjepa2.planning import fit_rotation

    path = ROOT / f"{name}.json"
    if results is None:
        results = json.loads(path.read_text())
    else:
        path.write_text(json.dumps(results))
        runs.commit()

    def degrees(rotation):
        return math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))

    def turn(angle):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        return np.array([[c, -s], [s, c]])

    def fit(a, b):
        return fit_rotation(torch.from_numpy(a), torch.from_numpy(b)).numpy()

    def errors(inferred, executed):
        """Mean direction error in degrees; mean distance error relative to the mean move."""
        cross = inferred[:, 0] * executed[:, 1] - inferred[:, 1] * executed[:, 0]
        angle = np.degrees(np.abs(np.arctan2(cross, (inferred * executed).sum(1))))
        size = np.linalg.norm(inferred - executed, axis=1).mean() / np.linalg.norm(executed, axis=1).mean()
        return angle.mean(), size

    def interval(x):
        rng = np.random.default_rng(0)
        means = rng.choice(x, (10000, len(x))).mean(1)
        return f"{x.mean():6.1f} [{np.quantile(means, 0.025):6.1f}, {np.quantile(means, 0.975):6.1f}]"

    lines = [f"{len(results)} episodes, {np.mean([len(r['executed']) for r in results]):.1f} moves each"]
    k, scores = CALIBRATION, {}
    for side in [s for s in ("left", "right", "left mirrored", "right mirrored") if s in results[0]]:
        moves = [(np.array(r[side])[:, :2], np.array(r["executed"])[:, :2]) for r in results]
        azimuth = np.array([r["azimuth"][side.startswith("right")] for r in results])
        per_episode = np.array([degrees(fit(a, b)) for a, b in moves])  # all moves: the axis error
        table = {}
        for i, (a, b) in enumerate(moves):
            # One shared rotation, from the other episodes only: does each camera need its own?
            others = [m for j, m in enumerate(moves) if j != i]
            shared = fit(np.concatenate([m[0][:k] for m in others]), np.concatenate([m[1][:k] for m in others]))
            fixes = {"no fix": np.eye(2), "rotation": fit(a[:k], b[:k]), "shared rotation": shared,
                     "linear map": np.linalg.lstsq(a[:k], b[:k], rcond=None)[0], "best possible": fit(a[k:], b[k:])}
            for n in (1, 2, 4):
                fixes[f"rotation, {n} moves"] = fit(a[:n], b[:n])
            for label, w in fixes.items():
                table.setdefault(label, []).append(errors(a[k:] @ w, b[k:]))
        lines.append(f"\n{side.upper()} cameras: azimuth {azimuth.min():.0f} to {azimuth.max():.0f}, axis error median "
                     f"{np.median(per_episode):.1f}, spread (10-90%) {np.quantile(per_episode, 0.1):.0f} to "
                     f"{np.quantile(per_episode, 0.9):.0f}, median size {np.median(np.abs(per_episode)):.1f}")
        base = np.array(table["no fix"])
        scores[side] = {label: np.array(values)[:, 0] for label, values in table.items()}
        for label, values in table.items():
            v = np.array(values)
            gain = base[:, 0] - v[:, 0]
            lines.append(f"  {label:18s} direction error {interval(v[:, 0])}  improvement {interval(gain)}"
                         f"  better in {np.mean(gain > 0):4.0%}  move error {np.median(v[:, 1]):.2f}")
        slope, offset = np.polyfit(azimuth, per_episode, 1)
        lines.append(f"  axis error vs camera azimuth: slope {slope:.2f}, correlation "
                     f"{np.corrcoef(azimuth, per_episode)[0, 1]:.2f}")
    if "right mirrored" in scores:
        lines.append("\nMirrored right cameras, no fitting, compared by episode (positive: mirroring is better)")
        mirrored = scores["right mirrored"]["no fix"]
        for side, label in (("right", "no fix"), ("right", "rotation"), ("right", "shared rotation"),
                            ("right", "best possible"), ("left", "no fix")):
            gain = scores[side][label] - mirrored
            lines.append(f"  against {side}, {label:15s} {interval(gain)}  better in {np.mean(gain > 0):4.0%}")
        lines.append("\nChoosing between mirrored and plain from the first moves, without knowing the camera's side")
        for n in (1, 2, 4, 8):
            correct, chosen = [], []
            for side in ("left", "right"):
                for i, r in enumerate(results):
                    plain, flipped = (errors(np.array(r[s])[:n, :2], np.array(r["executed"])[:n, :2])[1]
                                      for s in (side, side + " mirrored"))
                    mirror = bool(flipped < plain)
                    correct.append(mirror == (side == "right"))
                    chosen.append(scores[side + " mirrored" * mirror]["no fix"][i])
            half = len(results)
            lines.append(f"  {n} moves: right choice in {np.mean(correct):4.0%}; direction error left "
                         f"{np.mean(chosen[:half]):.1f}, right {np.mean(chosen[half:]):.1f}")
    return "\n".join(lines)


@app.function(volumes={"/runs": runs})
def saved(name, value=None):
    path = ROOT / name
    if value is not None:
        path.write_text(json.dumps(value))
        runs.commit()
    return json.loads(path.read_text())


@app.local_entrypoint()
def main(stage: str = "main", samples: int = 96, iterations: int = 6, mirror: bool = False):
    if stage == "prepare":
        weights = prepare_weights.spawn()
        reports = list(prepare_episode.map(choose_episodes.remote(260)))
        ready = [r["uuid"] for r in reports if "moves" in r]
        for r in reports[:6] + [r for r in reports if "skipped" in r][:8]:
            print(r)
        print(weights.get())
        print(f"{len(ready)} usable of {len(reports)}")
        saved.remote("episodes.json", {"dev": ready[:DEV], "main": ready[DEV : DEV + MAIN]})
        return
    name = f"{'dev' if stage == 'dev' else 'main'}_{samples}x{iterations}"
    if stage == "analyse":
        print(analyse.remote(name + "_mirrored" * mirror))
        return
    if stage not in ("dev", "main"):
        raise SystemExit(__doc__)
    uuids = saved.remote("episodes.json")[stage]
    sides = ("left mirrored", "right mirrored") if mirror else ("left", "right")
    # One job per episode and side, so no container holds up the rest.
    jobs = [(uuid, (side,), samples, 10, iterations) for uuid in uuids for side in sides]
    results = {r["uuid"]: r for r in saved.remote(f"{name}.json")} if mirror else {}
    for part in Model().episode.starmap(jobs):
        results.setdefault(part["uuid"], {}).update(part)
    print(analyse.remote(name + "_mirrored" * mirror, [results[uuid] for uuid in uuids]))
