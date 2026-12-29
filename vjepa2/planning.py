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


def fit_rotation(inferred, executed):
    """
    Calibrate a world model to a new camera from a few executed moves, as suggested (but not
    tested) in appendix B.4 of the V-JEPA 2 paper.

    inferred: [N, 2] horizontal actions the model plans between consecutive observed frames.
    executed: [N, 2] actions the robot really took. Returns the rotation W that minimises
    ||inferred @ W - executed||. Multiply later planned actions by it before executing them.
    """
    u, _, vt = torch.linalg.svd(inferred.T @ executed)
    signs = torch.ones(2, dtype=u.dtype, device=u.device)
    signs[1] = torch.sign(torch.linalg.det(u @ vt))  # a rotation, never a reflection
    return u @ torch.diag(signs) @ vt
