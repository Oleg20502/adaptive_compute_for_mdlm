"""Uncached ancestral MDLM and controlled conditional-reveal decoding."""

from dataclasses import dataclass
import time

import torch

from .model import noise


def separator_levels(length):
    levels, intervals = [], [(0, length)]
    while intervals:
        mids, children = [], []
        for lo, hi in intervals:
            mid = (lo + hi - 1) // 2
            mids.append(mid)
            if lo < mid:
                children.append((lo, mid))
            if mid + 1 < hi:
                children.append((mid + 1, hi))
        levels.append(mids)
        intervals = children
    return levels


def reveal_groups(mode, length, k):
    if k < 1:
        raise ValueError("K must be positive")
    levels = [[0], [1]] if mode == "board" else separator_levels(length)
    groups = [levels[i] if i < len(levels) else [] for i in range(k - 1)]
    used = {j for group in groups for j in group}
    groups.append([j for j in range(length) if j not in used])
    return groups


@dataclass
class SampleResult:
    samples: torch.Tensor
    nfe: int
    latency_seconds: float
    revealed_per_pass: list


@torch.inference_mode()
def sample(model, x, k, sampler, generator, noise_eps=1e-3):
    if k < 1 or sampler not in {"standard", "controlled"}:
        raise ValueError("Invalid budget or sampler")
    model.eval()
    y = torch.full((len(x), model.length), model.n, dtype=torch.long, device=x.device)
    groups = reveal_groups("board" if model.length == 2 else "chain", model.length, k)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    started, trajectory = time.perf_counter(), []
    for step in range(k):
        t = torch.full_like(x, 1 - step / k)
        s = torch.full_like(x, 1 - (step + 1) / k)
        sigma, _ = noise(t, noise_eps)
        probs = model(y, sigma, x).exp()
        candidate = torch.multinomial(probs.reshape(-1, model.n), 1, generator=generator).reshape_as(y)
        masked = y == model.n
        if sampler == "standard":
            # Reference DDPM kernel: reveal probability (m_t-m_s)/m_t.
            # The last transition ends at s=0, so no extra cleanup NFE is needed.
            m_t = -torch.expm1(-sigma)
            m_s = -torch.expm1(-noise(s, noise_eps)[0])
            chance = ((m_t - m_s) / m_t)[:, None]
            reveal = masked & (torch.rand(y.shape, device=x.device, generator=generator) < chance)
        else:
            reveal = torch.zeros_like(masked)
            reveal[:, groups[step]] = True
            reveal &= masked
        y = torch.where(reveal, candidate, y)
        trajectory.append(reveal.sum(dim=1).cpu().tolist())
    if torch.any(y == model.n):
        raise RuntimeError("Sampler left MASK tokens at termination")
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return SampleResult(y, k, time.perf_counter() - started, trajectory)
