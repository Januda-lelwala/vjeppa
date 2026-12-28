"""V-JEPA 2-AC: action-conditioned, frame-causal latent world model."""

import torch
import torch.nn as nn

from .layers import Block, build_rope, init_weights, make_norm, rescale_blocks, run_blocks, token_positions


class ACPredictor(nn.Module):
    COND_TOKENS = 2  # action, state

    def __init__(self, grid_size, embed_dim, predictor_embed_dim=1024, depth=24, num_heads=16, action_dim=7,
                 checkpointing=False):
        super().__init__()
        self.grid_size = tuple(grid_size)
        self.head_dim = predictor_embed_dim // num_heads
        self.checkpointing = checkpointing
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        self.action_encoder = nn.Linear(action_dim, predictor_embed_dim)
        self.state_encoder = nn.Linear(action_dim, predictor_embed_dim)
        self.predictor_blocks = nn.ModuleList(Block(predictor_embed_dim, num_heads) for _ in range(depth))
        self.predictor_norm = make_norm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim)
        self.apply(init_weights)
        rescale_blocks(self.predictor_blocks)

    def _positions(self, steps, device):
        """Condition tokens sit at (t, 0, 0): zero angles mean they are rotated in time only."""
        height, width = self.grid_size
        frame = token_positions(torch.arange(height * width, device=device), height, width)
        frame = torch.cat([frame.new_zeros(self.COND_TOKENS, 3), frame])
        positions = frame.repeat(steps, 1)
        positions[:, 0] = torch.arange(steps, device=device).repeat_interleave(len(frame))
        return positions

    def forward(self, x, actions, states):
        """
        x: [B, T * H * W, embed_dim] frame features; actions, states: [B, T, action_dim].
        Output tokens at step t predict the features of frame t + 1.
        """
        batch, steps = actions.shape[:2]
        x = self.predictor_embed(x).unflatten(1, (steps, -1))
        action = self.action_encoder(actions).unsqueeze(2)
        state = self.state_encoder(states).unsqueeze(2)
        x = torch.cat([action, state, x], dim=2).flatten(1, 2)

        positions = self._positions(steps, x.device)
        rope = build_rope(positions[None, None], self.head_dim)
        # Each token attends to every token of its own and earlier time steps.
        time = positions[:, 0]
        causal = time[:, None] >= time[None, :]
        x = run_blocks(self.predictor_blocks, x, rope, causal, checkpointing=self.checkpointing)

        x = x.unflatten(1, (steps, -1))[:, :, self.COND_TOKENS :].flatten(1, 2)
        return self.predictor_proj(self.predictor_norm(x))
