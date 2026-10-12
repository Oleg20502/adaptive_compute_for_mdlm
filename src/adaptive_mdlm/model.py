"""Small bidirectional conditional Transformer and continuous-time SUBS loss.

Mathematical reference: kuleshov-group/mdlm at
c112c526d193436838c98d81455ee51f90309470, diffusion.py and noise_schedule.py.
Implemented for categorical toy outputs without the upstream language-model stack.
"""

import torch
from torch import nn
from torch.nn import functional as F


def noise(t, eps):
    sigma = -torch.log1p(-(1 - eps) * t)
    derivative = (1 - eps) / (1 - (1 - eps) * t)
    return sigma, derivative


class Denoiser(nn.Module):
    def __init__(self, n, length, width=128, depth=4, heads=4, ff_multiplier=4, dropout=0.0):
        super().__init__()
        self.n, self.length = n, length
        self.tokens = nn.Embedding(n + 1, width)
        self.positions = nn.Parameter(torch.randn(length, width) * 0.02)
        self.condition = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, width * ff_multiplier, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n))

    def forward(self, y, sigma, x):
        context = self.condition(torch.stack([x, sigma], dim=-1))
        h = self.tokens(y) + self.positions + context[:, None, :]
        logits = self.output(self.encoder(h))
        log_probs = F.log_softmax(logits, dim=-1)
        # SUBS carries through visible tokens with probability one.
        visible = y != self.n
        carried = torch.full_like(log_probs, -torch.inf)
        carried.scatter_(-1, y.clamp_max(self.n - 1)[..., None], 0.0)
        return torch.where(visible[..., None], carried, log_probs)


def denoising_loss(model, clean, x, generator, noise_eps=1e-3, time_eps=1e-5):
    # Continuous-time reference weight sigma'(t)/(exp(sigma(t))-1).
    t = time_eps + (1 - time_eps) * torch.rand(len(clean), device=clean.device, generator=generator)
    sigma, derivative = noise(t, noise_eps)
    masked = torch.rand(clean.shape, device=clean.device, generator=generator) < (-torch.expm1(-sigma))[:, None]
    noisy = torch.where(masked, model.n, clean)
    log_probs = model(noisy, sigma, x)
    nll = -log_probs.gather(-1, clean[..., None]).squeeze(-1)
    weight = derivative / torch.expm1(sigma)
    # Normalize by all output positions, not by the randomly realized mask count.
    return (nll * weight[:, None]).mean()
