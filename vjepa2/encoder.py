"""V-JEPA 2 video encoder: a ViT over space-time tubelets with 3D RoPE."""

import torch
import torch.nn as nn

from .layers import Block, build_rope, gather_tokens, init_weights, make_norm, rescale_blocks, run_blocks, token_positions

ENCODERS = {
    "vit_tiny": dict(embed_dim=192, depth=12, num_heads=3),
    "vit_small": dict(embed_dim=384, depth=12, num_heads=6),
    "vit_base": dict(embed_dim=768, depth=12, num_heads=12),
    "vit_large": dict(embed_dim=1024, depth=24, num_heads=16),
    "vit_huge": dict(embed_dim=1280, depth=32, num_heads=16),
    "vit_giant": dict(embed_dim=1408, depth=40, num_heads=22, mlp_ratio=48 / 11),
}


class PatchEmbed3D(nn.Module):
    def __init__(self, patch_size, tubelet_size, embed_dim):
        super().__init__()
        size = (tubelet_size, patch_size, patch_size)
        self.proj = nn.Conv3d(3, embed_dim, kernel_size=size, stride=size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    def __init__(self, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4.0, patch_size=16, tubelet_size=2,
                 checkpointing=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.checkpointing = checkpointing
        self.patch_embed = PatchEmbed3D(patch_size, tubelet_size, embed_dim)
        self.blocks = nn.ModuleList(Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = make_norm(embed_dim)
        self.apply(init_weights)
        rescale_blocks(self.blocks)

    def forward(self, x, mask=None):
        """
        x: video [B, 3, T, H, W], or images [B, 3, H, W] (treated as static clips).
        mask: optional [B, K] ids of the tokens to keep; the rest are dropped, not zeroed.
        Returns [B, K or N, embed_dim].
        """
        if x.ndim == 4:
            x = x.unsqueeze(2).expand(-1, -1, self.tubelet_size, -1, -1)
        height, width = x.size(-2) // self.patch_size, x.size(-1) // self.patch_size
        x = self.patch_embed(x)
        if mask is None:
            ids = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        else:
            ids = mask
            x = gather_tokens(x, mask)
        rope = build_rope(token_positions(ids, height, width).unsqueeze(1), self.head_dim)
        return self.norm(run_blocks(self.blocks, x, rope, checkpointing=self.checkpointing))


def build_encoder(name, **overrides):
    return VisionTransformer(**{**ENCODERS[name], **overrides})
