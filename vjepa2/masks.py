"""Multi-block 3D masking.

Each strategy hides the union of several spatial blocks, extended through time. The
encoder sees what is left; the predictor fills in what was hidden.
"""

import math
from multiprocessing import Value

import torch
from torch.utils.data import default_collate


class MaskGenerator:
    def __init__(self, grid, num_blocks, spatial_scale, temporal_scale=(1.0, 1.0), aspect_ratio=(0.75, 1.5)):
        """grid: (time, height, width) in tokens."""
        self.grid = tuple(grid)
        self.num_blocks = num_blocks
        self.spatial_scale = spatial_scale
        self.temporal_scale = temporal_scale
        self.aspect_ratio = aspect_ratio

    def _block_size(self, generator):
        def uniform(bounds):
            return bounds[0] + torch.rand(1, generator=generator).item() * (bounds[1] - bounds[0])

        time, height, width = self.grid
        t = max(1, int(time * uniform(self.temporal_scale)))
        area = int(height * width * uniform(self.spatial_scale))
        ratio = uniform(self.aspect_ratio)
        h = min(height, max(1, round(math.sqrt(area * ratio))))
        w = min(width, max(1, round(math.sqrt(area / ratio))))
        return t, h, w

    def _visible(self, size):
        visible = torch.ones(self.grid, dtype=torch.bool)
        for _ in range(self.num_blocks):
            t0, h0, w0 = (int(torch.randint(0, g - s + 1, (1,))) for g, s in zip(self.grid, size))
            visible[t0 : t0 + size[0], h0 : h0 + size[1], w0 : w0 + size[2]] = False
        return visible.flatten()

    def __call__(self, batch_size, seed):
        """Returns (context ids [B, K], target ids [B, M])."""
        generator = torch.Generator().manual_seed(seed)
        contexts, targets = [], []
        # The block size is shared by the batch so that sequence lengths are similar.
        for _ in range(100):
            size = self._block_size(generator)
            for _ in range(20 * batch_size):
                visible = self._visible(size)
                if visible.any():
                    contexts.append(visible.nonzero().squeeze(1))
                    targets.append((~visible).nonzero().squeeze(1))
                if len(contexts) == batch_size:
                    # Trim to the shortest sample so the ids stack into a tensor.
                    k, m = min(map(len, contexts)), min(map(len, targets))
                    return torch.stack([c[:k] for c in contexts]), torch.stack([t[:m] for t in targets])
            contexts, targets = [], []
        raise RuntimeError(f"Masks hide the whole {self.grid} token grid; lower spatial_scale or num_blocks")


class MaskCollator:
    """Collates samples and draws one (context, target) mask pair per strategy."""

    def __init__(self, generators, start_step=0, seed=0):
        self.generators = generators
        self.seed = seed
        self.counter = Value("q", start_step)  # shared by the data-loading workers

    def __call__(self, samples):
        with self.counter.get_lock():
            step = self.counter.value
            self.counter.value += 1
        masks = [g(len(samples), seed=self.seed + step) for g in self.generators]
        return default_collate(samples), masks
