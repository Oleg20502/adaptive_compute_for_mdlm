"""Exact arbitrary-mask token marginals for the known Markov target.

This is a diagnostic reference, not a replacement neural model with equal FLOPs.
Forward/backward messages exploit uniform-plus-permutation transitions, O(B L n).
"""

import torch
from torch import nn
from torch.nn import functional as F


@torch.inference_mode()
def posterior(target, x, observed):
    if observed.ndim != 2 or observed.shape[1] != target.length:
        raise ValueError("Invalid observed sequence shape")
    if torch.any((observed < 0) | (observed > target.n)) or torch.any((x < 0) | (x > 1)):
        raise ValueError("Invalid tokens or conditions")
    n, length = target.n, target.length
    dtype = torch.float64
    rho = x.to(dtype)[:, None] * (1.0 if target.mode == "board" else target.rho_max)
    perms = torch.as_tensor(target.permutations, device=observed.device)
    inverse = perms.argsort(dim=-1)
    emission = torch.where((observed == n)[..., None],
                           torch.ones((*observed.shape, n), dtype=dtype, device=observed.device),
                           F.one_hot(observed.clamp_max(n - 1), n).to(dtype))

    def normalize(values):
        total = values.sum(dim=-1, keepdim=True)
        if torch.any(total <= 0):
            raise ValueError("Observed state has zero target probability")
        return values / total

    forward = [normalize(emission[:, 0] / n)]
    for j in range(1, length):
        previous = forward[-1]
        transition = (1 - rho) * previous.sum(dim=-1, keepdim=True) / n + rho * previous[:, inverse[j - 1]]
        forward.append(normalize(transition * emission[:, j]))
    backward = [None] * length
    backward[-1] = torch.ones_like(forward[-1])
    for j in range(length - 2, -1, -1):
        following = emission[:, j + 1] * backward[j + 1]
        backward[j] = normalize((1 - rho) * following.sum(dim=-1, keepdim=True) / n + rho * following[:, perms[j]])
    return torch.stack([normalize(a * b) for a, b in zip(forward, backward)], dim=1)


class ExactDenoiser(nn.Module):
    """Same token interface as Denoiser; calls are exact-conditioning rounds."""
    def __init__(self, target):
        super().__init__()
        self.target, self.n, self.length = target, target.n, target.length

    def forward(self, y, sigma, x):
        # Fully visible states need only carry-through, even if an approximate
        # parallel reveal produced an impossible board endpoint state.
        probs = F.one_hot(y.clamp_max(self.n - 1), self.n).to(torch.float64)
        active = (y == self.n).any(dim=1)
        if torch.any(active):
            probs[active] = posterior(self.target, x[active], y[active])
        return probs.to(torch.float32).log()
