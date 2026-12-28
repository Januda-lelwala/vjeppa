"""Attentive probe for evaluating frozen features."""

import torch
import torch.nn as nn

from .layers import Block, CrossAttentionBlock, init_weights, rescale_blocks


class AttentivePooler(nn.Module):
    def __init__(self, embed_dim, num_heads=16, depth=4, num_queries=1):
        """depth counts the self-attention blocks plus the final cross-attention block."""
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        self.blocks = nn.ModuleList(Block(embed_dim, num_heads) for _ in range(depth - 1))
        self.cross_attention_block = CrossAttentionBlock(embed_dim, num_heads)
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        self.apply(init_weights)
        rescale_blocks(self.blocks)
        with torch.no_grad():
            self.cross_attention_block.mlp.fc2.weight.div_((2.0 * max(1, depth - 1)) ** 0.5)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.cross_attention_block(self.query_tokens.expand(len(x), -1, -1), x)


class AttentiveClassifier(nn.Module):
    def __init__(self, embed_dim, num_classes, num_heads=16, depth=4):
        super().__init__()
        self.pooler = AttentivePooler(embed_dim, num_heads, depth)
        self.linear = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        return self.linear(self.pooler(x).squeeze(1))
