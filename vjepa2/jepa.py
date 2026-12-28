"""Training objectives for pretraining (VJEPA2) and the world model (ACWorldModel)."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import gather_tokens


def normalize(x):
    return F.layer_norm(x, (x.size(-1),))


class VJEPA2(nn.Module):
    """Predict EMA-encoder features of hidden tokens from the visible ones, with an L1 loss."""

    def __init__(self, encoder, predictor):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.target_encoder = copy.deepcopy(encoder).requires_grad_(False)

    def forward(self, clips, masks):
        """masks: list of (context ids, target ids), one pair per masking strategy."""
        with torch.no_grad():
            target = normalize(self.target_encoder(clips))
        losses = []
        for i, (mask_context, mask_target) in enumerate(masks):
            context = self.encoder(clips, mask_context)
            pred = self.predictor(context, mask_context, mask_target, mask_index=i)
            losses.append(F.l1_loss(pred, gather_tokens(target, mask_target)))
        # Spread between clips at the same token position. Near zero means collapse. Pooling
        # over positions instead would miss features that encode only where a token is.
        feature_std = target.float().std(dim=0).mean()
        return torch.stack(losses).mean(), feature_std

    @torch.no_grad()
    def update_target(self, momentum):
        target, online = list(self.target_encoder.parameters()), list(self.encoder.parameters())
        torch._foreach_mul_(target, momentum)
        torch._foreach_add_(target, online, alpha=1 - momentum)


class ACWorldModel(nn.Module):
    """Frozen V-JEPA 2 encoder plus an action-conditioned predictor."""

    def __init__(self, encoder, predictor):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.predictor = predictor

    @torch.no_grad()
    def encode(self, clips):
        """Encode each frame of [B, 3, T, H, W] on its own -> [B, T * tokens, D]."""
        frames = clips.transpose(1, 2)
        return normalize(self.encoder(frames.flatten(0, 1))).unflatten(0, frames.shape[:2]).flatten(1, 2)

    def step(self, z, actions, states):
        return normalize(self.predictor(z, actions, states))

    def rollout(self, z, actions, states):
        """Feed predictions back in. z: features of the first frame; actions, states: [B, T, A]."""
        tokens = z.size(1)
        for t in range(1, actions.size(1) + 1):
            z = torch.cat([z, self.step(z, actions[:, :t], states[:, :t])[:, -tokens:]], dim=1)
        return z[:, tokens:]

    def forward(self, clips, actions, states, rollout_steps=2):
        """clips: T frames; actions: [B, T - 1, A]; states: [B, T, A] (T - 1 also accepted)."""
        z = self.encode(clips)
        steps = actions.size(1)
        tokens = z.size(1) // (steps + 1)
        states = states[:, :steps]
        target = z[:, tokens:]
        teacher_forced = F.l1_loss(self.step(z[:, :-tokens], actions, states), target)
        n = min(rollout_steps, steps)
        rolled = self.rollout(z[:, :tokens], actions[:, :n], states[:, :n])
        return teacher_forced, F.l1_loss(rolled, target[:, : n * tokens])
