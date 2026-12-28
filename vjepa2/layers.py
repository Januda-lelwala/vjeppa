"""Transformer layers shared by the encoder, predictors and probe.

Parameter names match facebookresearch/vjepa2 so its checkpoints load directly.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(dim):
    return nn.LayerNorm(dim, eps=1e-6)


def init_weights(module, std=0.02):
    if isinstance(module, (nn.Linear, nn.Conv3d)):
        nn.init.trunc_normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


@torch.no_grad()
def rescale_blocks(blocks):
    """Scale each residual output layer by 1/sqrt(2 * layer index)."""
    for i, block in enumerate(blocks, start=1):
        block.attn.proj.weight.div_(math.sqrt(2.0 * i))
        block.mlp.fc2.weight.div_(math.sqrt(2.0 * i))


def gather_tokens(x, idx):
    """Select tokens. x: [B, N, D], idx: [B, K] -> [B, K, D]."""
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def token_positions(ids, height, width):
    """Flat token ids -> (t, h, w) grid coordinates, stacked on the last dim."""
    t = ids // (height * width)
    rest = ids % (height * width)
    return torch.stack([t, rest // width, rest % width], dim=-1)


def build_rope(positions, head_dim):
    """3D rotary embedding: a third of each head for each of time, height, width.

    positions: [..., N, 3]. Returns (cos, sin), each [..., N, R], where R <= head_dim is
    the number of rotated channels; any remaining channels are left alone.

    The frequencies are tiled (f0, f1, .., f0, f1, ..) although channels are rotated in
    adjacent pairs. Strictly this isn't a pure rotation, but the released V-JEPA 2
    weights were trained this way, so it must stay for them to work.
    """
    axis_dim = 2 * ((head_dim // 3) // 2)
    half = axis_dim // 2
    omega = 10000.0 ** (-torch.arange(half, device=positions.device, dtype=torch.float32) / half)
    angles = positions.float().unsqueeze(-1) * omega  # [..., N, 3, half]
    angles = torch.cat([angles, angles], dim=-1).flatten(-2)
    return angles.cos(), angles.sin()


def apply_rope(x, rope):
    """x: [B, heads, N, head_dim]; rope: (cos, sin), each [B or 1, 1, N, R]."""
    cos, sin = (r.to(x.dtype) for r in rope)
    rotated, rest = x[..., : cos.size(-1)], x[..., cos.size(-1) :]
    even, odd = rotated.unflatten(-1, (-1, 2)).unbind(-1)
    turned = torch.stack([-odd, even], dim=-1).flatten(-2)
    return torch.cat([rotated * cos + turned * sin, rest], dim=-1)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} is not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope=None, attn_mask=None):
        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each [B, heads, N, head_dim]
        if rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(x.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = make_norm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = make_norm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x, rope=None, attn_mask=None):
        x = x + self.attn(self.norm1(x), rope, attn_mask)
        return x + self.mlp(self.norm2(x))


def run_blocks(blocks, x, rope=None, attn_mask=None, checkpointing=False):
    for block in blocks:
        if checkpointing and torch.is_grad_enabled():
            x = torch.utils.checkpoint.checkpoint(block, x, rope, attn_mask, use_reentrant=False)
        else:
            x = block(x, rope, attn_mask)
    return x


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)

    def forward(self, query, x):
        q = self.q(query).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        k, v = self.kv(x).unflatten(-1, (2, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        # The official implementation has no output projection here.
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = make_norm(dim)
        self.xattn = CrossAttention(dim, num_heads)
        self.norm2 = make_norm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, query, x):
        query = query + self.xattn(query, self.norm1(x))
        return query + self.mlp(self.norm2(query))
