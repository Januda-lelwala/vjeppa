"""Mask-denoising predictor used for self-supervised pretraining."""

import torch
import torch.nn as nn

from .layers import Block, build_rope, gather_tokens, init_weights, make_norm, rescale_blocks, run_blocks, token_positions


class Predictor(nn.Module):
    def __init__(self, grid_size, embed_dim, predictor_embed_dim=384, depth=12, num_heads=12, num_mask_tokens=2,
                 checkpointing=False):
        """grid_size: (height, width) of the token grid."""
        super().__init__()
        self.grid_size = tuple(grid_size)
        self.head_dim = predictor_embed_dim // num_heads
        self.checkpointing = checkpointing
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        # One learned (zero-initialised) token per masking strategy.
        self.mask_tokens = nn.ParameterList(
            nn.Parameter(torch.zeros(1, 1, predictor_embed_dim)) for _ in range(num_mask_tokens)
        )
        self.predictor_blocks = nn.ModuleList(Block(predictor_embed_dim, num_heads) for _ in range(depth))
        self.predictor_norm = make_norm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim)
        self.apply(init_weights)
        rescale_blocks(self.predictor_blocks)

    def forward(self, context, mask_context, mask_target, mask_index=0):
        """
        context: [B, K, embed_dim] encoded visible tokens, at ids mask_context [B, K].
        mask_target: [B, M] ids to predict.
        Returns predictions [B, M, embed_dim].
        """
        context = self.predictor_embed(context)
        mask_token = self.mask_tokens[mask_index % len(self.mask_tokens)]
        targets = mask_token.expand(*mask_target.shape, -1).to(context.dtype)
        x = torch.cat([context, targets], dim=1)
        # Attention is order independent and RoPE carries position, so no sorting is needed.
        ids = torch.cat([mask_context, mask_target], dim=1)
        rope = build_rope(token_positions(ids, *self.grid_size).unsqueeze(1), self.head_dim)
        x = run_blocks(self.predictor_blocks, x, rope, checkpointing=self.checkpointing)
        return self.predictor_proj(self.predictor_norm(x[:, context.size(1) :]))
