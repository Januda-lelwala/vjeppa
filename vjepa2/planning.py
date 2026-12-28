"""Goal-image planning with the cross-entropy method (CEM)."""

import torch


@torch.no_grad()
def plan(world_model, frame, goal, state, horizon=1, samples=400, elites=10, iterations=10, max_action=0.05,
         action_dims=None, transition=torch.add):
    """
    Find actions whose predicted final features are closest (L1) to the goal image's.

    frame, goal: [3, H, W] normalised images. state: [A] current state.
    max_action: bound on each action component. action_dims: components to optimise; the
    others stay zero. transition(state, action) gives the next state. The default adds
    them; real end-effector rotations should compose properly instead.
    Returns [horizon, A]. Execute the first action, observe, and plan again.
    """
    z = world_model.encode(torch.stack([frame, goal], dim=1).unsqueeze(0))
    current, target = z.chunk(2, dim=1)
    active = torch.zeros_like(state)
    active[list(action_dims) if action_dims is not None else slice(None)] = 1.0
    mean = torch.zeros(horizon, len(state), device=state.device)
    std = torch.full_like(mean, max_action)

    for _ in range(iterations):
        actions = mean + std * torch.randn(samples, *mean.shape, device=state.device)
        actions = actions.clamp(-max_action, max_action) * active
        states = [state.expand(samples, -1)]
        for t in range(horizon - 1):
            states.append(transition(states[-1], actions[:, t]))
        rolled = world_model.rollout(current.expand(samples, -1, -1), actions, torch.stack(states, dim=1))
        cost = (rolled[:, -current.size(1) :] - target).abs().mean(dim=(1, 2))
        best = actions[cost.topk(elites, largest=False).indices]
        mean, std = best.mean(dim=0), best.std(dim=0)
    return mean
