"""Video clips from files, robot trajectories from .npz, and synthetic stand-ins for both."""

import math
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


def to_clip(frames):
    """uint8 [T, H, W, 3] -> normalised float [3, T, H, W]."""
    clip = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).float() / 255
    return (clip - MEAN) / STD


def _resize(clip, size):
    clip = F.interpolate(clip.transpose(0, 1), size=size, mode="bilinear", antialias=True, align_corners=False)
    return clip.transpose(0, 1)


class TrainTransform:
    """One random resized crop and flip, applied identically to every frame."""

    def __init__(self, size, scale=(0.3, 1.0), ratio=(0.75, 1.35), flip=True):
        self.size, self.scale, self.ratio, self.flip = size, scale, ratio, flip

    def __call__(self, clip):
        height, width = clip.shape[-2:]
        h = w = min(height, width)  # fallback: the largest square
        for _ in range(10):
            area = height * width * random.uniform(*self.scale)
            ratio = math.exp(random.uniform(math.log(self.ratio[0]), math.log(self.ratio[1])))
            new_h, new_w = round(math.sqrt(area / ratio)), round(math.sqrt(area * ratio))
            if 0 < new_h <= height and 0 < new_w <= width:
                h, w = new_h, new_w
                break
        top, left = random.randint(0, height - h), random.randint(0, width - w)
        clip = _resize(clip[..., top : top + h, left : left + w], (self.size, self.size))
        return clip.flip(-1) if self.flip and random.random() < 0.5 else clip


class EvalTransform:
    """Resize the short side, then centre crop."""

    def __init__(self, size):
        self.size = size

    def __call__(self, clip):
        height, width = clip.shape[-2:]
        scale = self.size / min(height, width)
        clip = _resize(clip, (max(self.size, round(height * scale)), max(self.size, round(width * scale))))
        top, left = (clip.size(-2) - self.size) // 2, (clip.size(-1) - self.size) // 2
        return clip[..., top : top + self.size, left : left + self.size]


def read_clip(path, num_frames, fps, random_start=True):
    """Decode num_frames at the given rate. Short videos repeat their last frame."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        else:
            duration = (container.duration or 0) / av.time_base
        origin = float((stream.start_time or 0) * stream.time_base)
        slack = max(0.0, duration - num_frames / fps)
        start = origin + slack * (random.random() if random_start else 0.5)
        if start > origin:
            container.seek(int(start / stream.time_base), stream=stream)  # to the keyframe before
        times = [start + i / fps for i in range(num_frames)]
        frames, last = [], None
        for frame in container.decode(stream):
            # Emit the most recent frame for every requested time this one is past.
            while last is not None and len(frames) < num_frames and frame.time > times[len(frames)] + 1e-6:
                frames.append(last.to_ndarray(format="rgb24"))
            last = frame
            if len(frames) == num_frames:
                break
        if last is None:
            raise ValueError(f"no frames decoded from {path}")
        if len(frames) < num_frames:
            frames += [last.to_ndarray(format="rgb24")] * (num_frames - len(frames))
    return np.stack(frames)


class VideoDataset(Dataset):
    """Reads a text file with one `path label` per line (the label is optional)."""

    def __init__(self, list_file, num_frames, fps, transform, random_start=True):
        self.samples = []
        for line in Path(list_file).read_text().splitlines():
            line = line.strip()
            if line:
                path, _, label = line.rpartition(" ")
                has_label = bool(path) and label.lstrip("-").isdigit()
                self.samples.append((path, int(label)) if has_label else (line, 0))
        if not self.samples:
            raise ValueError(f"{list_file} lists no videos")
        self.num_frames, self.fps = num_frames, fps
        self.transform, self.random_start = transform, random_start

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        for attempt in range(10):
            path, label = self.samples[index]
            try:
                frames = read_clip(path, self.num_frames, self.fps, self.random_start)
                return self.transform(to_clip(frames)), label
            except (OSError, ValueError) as error:  # av errors subclass these
                warnings.warn(f"skipping unreadable video {path}: {error}")
                index = random.randrange(len(self))
        raise RuntimeError("10 unreadable videos in a row; check the paths in the list file")


def draw_disc(canvas, x, y, radius, colour):
    """Draw an anti-aliased disc in place on a float [H, W, 3] canvas; coordinates in [0, 1]."""
    size = canvas.shape[0]
    grid = (np.arange(size) + 0.5) / size
    distance = np.hypot(grid[None, :] - x, grid[:, None] - y)
    alpha = np.clip((radius - distance) * size + 0.5, 0, 1)[..., None]
    canvas[:] = canvas * (1 - alpha) + np.asarray(colour) * alpha


class MovingDiscs(Dataset):
    """Synthetic clips of a drifting disc. The label is its direction (8 classes), so it can
    only be read from motion, never from a single frame."""

    num_classes = 8

    def __init__(self, length, num_frames, size, transform=None, seed=0):
        self.length, self.num_frames, self.size = length, num_frames, size
        self.transform, self.seed = transform, seed

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng((self.seed, index))
        label = int(rng.integers(self.num_classes))
        angle = 2 * math.pi * label / self.num_classes
        travel = rng.uniform(0.3, 0.5) * np.array([math.cos(angle), math.sin(angle)])
        centre = rng.uniform(0.35, 0.65, 2)
        radius, colour = rng.uniform(0.1, 0.18), rng.uniform(100, 255, 3)
        background = np.full((self.size, self.size, 3), rng.uniform(0, 80, 3))
        for _ in range(3):  # static distractors
            draw_disc(background, *rng.uniform(0, 1, 2), rng.uniform(0.05, 0.12), rng.uniform(0, 160, 3))
        frames = []
        for t in np.linspace(-0.5, 0.5, self.num_frames):
            frame = background.copy()
            draw_disc(frame, *(centre + t * travel), radius, colour)
            frames.append(frame)
        clip = to_clip(np.stack(frames).astype(np.uint8))
        return (self.transform(clip) if self.transform else clip), label


class ReachingDiscs(Dataset):
    """Synthetic robot stand-in: a disc whose (x, y) state moves by the commanded action.

    The camera can be turned about the centre of the scene. States and actions always stay in
    the robot's own axes, so a turned camera changes what the same action looks like.
    camera_range: each clip is seen from one angle drawn from +-camera_range degrees. The angle
    is not returned: like V-JEPA 2-AC, the model is never told where the camera is.
    """

    ACTION_DIM = 7
    MAX_ACTION = 0.15

    def __init__(self, length, num_frames, size, seed=0, camera_range=0.0):
        self.length, self.num_frames, self.size, self.seed = length, num_frames, size, seed
        self.camera_range = camera_range

    def __len__(self):
        return self.length

    @staticmethod
    def render(position, size, angle=0.0):
        """angle: camera angle in degrees; the scene appears turned by it about the centre."""
        cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        x, y = position[0] - 0.5, position[1] - 0.5
        frame = np.full((size, size, 3), 40.0)
        draw_disc(frame, 0.5 + cos * x - sin * y, 0.5 + sin * x + cos * y, 0.12, (240, 120, 60))
        return frame.astype(np.uint8)

    def __getitem__(self, index):
        rng = np.random.default_rng((self.seed, index))
        states = np.zeros((self.num_frames, self.ACTION_DIM), np.float32)
        states[0, :2] = rng.uniform(0.15, 0.85, 2)
        for t in range(1, self.num_frames):
            move = rng.uniform(-self.MAX_ACTION, self.MAX_ACTION, 2)
            states[t, :2] = np.clip(states[t - 1, :2] + move, 0.1, 0.9)
        actions = np.diff(states, axis=0)  # as in V-JEPA 2-AC, actions are state changes
        angle = rng.uniform(-self.camera_range, self.camera_range)
        clip = to_clip(np.stack([self.render(s[:2], self.size, angle) for s in states]))
        return clip, torch.from_numpy(actions), torch.from_numpy(states)


class TrajectoryDataset(Dataset):
    """Robot data: a folder of .npz files holding `frames` (uint8 [T, H, W, 3]) and `states`
    ([T, A]). Subsample to the control rate beforehand (4 fps in the paper).

    Actions are plain state differences. If the state holds Euler angles, wrap or compose
    them first, or store `actions` ([T - 1, A]) in the file and those are used instead.
    """

    def __init__(self, folder, num_frames, size):
        self.paths = sorted(Path(folder).glob("*.npz"))
        if not self.paths:
            raise ValueError(f"no .npz files in {folder}")
        self.num_frames, self.transform = num_frames, EvalTransform(size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index]) as data:
            frames, states = data["frames"], data["states"].astype(np.float32)
            actions = data["actions"].astype(np.float32) if "actions" in data else np.diff(states, axis=0)
        if len(frames) < self.num_frames:
            raise ValueError(f"{self.paths[index]} has {len(frames)} frames, need {self.num_frames}")
        start = random.randint(0, len(frames) - self.num_frames)
        stop = start + self.num_frames
        clip = self.transform(to_clip(frames[start:stop]))
        return clip, torch.from_numpy(actions[start : stop - 1]), torch.from_numpy(states[start:stop])
