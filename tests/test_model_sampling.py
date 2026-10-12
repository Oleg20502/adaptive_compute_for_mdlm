import numpy as np
import pytest
import torch
from torch import nn

from adaptive_mdlm.metrics import measure
from adaptive_mdlm.model import Denoiser, denoising_loss, noise
from adaptive_mdlm.sampling import reveal_groups, sample, separator_levels
from adaptive_mdlm.targets import Target


class IdealBoard(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.n, self.length, self.calls = n, 2, []

    def forward(self, y, sigma, x):
        self.calls.append(y.clone())
        probs = torch.full((*y.shape, self.n), 1 / self.n, device=y.device)
        for j in range(2):
            other = 1 - j
            visible = y[:, j] != self.n
            probs[visible, j] = torch.nn.functional.one_hot(y[visible, j], self.n).float()
            conditional = (~visible) & (y[:, other] != self.n)
            probs[conditional, j] = (1 - x[conditional, None]) / self.n + x[conditional, None] * torch.nn.functional.one_hot(y[conditional, other], self.n)
        return probs.log()


@pytest.mark.parametrize("sampler", ["standard", "controlled"])
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_nfe_clean_termination_visible_carry(sampler, k):
    model = IdealBoard()
    result = sample(model, torch.full((128,), 0.7), k, sampler, torch.Generator().manual_seed(5))
    assert len(model.calls) == result.nfe == k
    assert torch.all(result.samples < model.n)
    assert np.all(np.array(result.revealed_per_pass).sum(axis=0) == 2)
    for before, after in zip(model.calls, model.calls[1:] + [result.samples]):
        visible = before < model.n
        assert torch.equal(before[visible], after[visible])
    if k == 1:
        assert np.all(np.array(result.revealed_per_pass) == 2)


def test_controlled_ideal_board_and_standard_schedule_reference():
    t = Target("board", 3, 2, 0.9, np.arange(3)[None, :])
    for sampler, k, expected in [("controlled", 1, 0.8 * 2 / 3),
                                  ("controlled", 2, 0), ("standard", 2, 0.4 * 2 / 3)]:
        model = IdealBoard()
        result = sample(model, torch.full((40000,), 0.8), k, sampler, torch.Generator().manual_seed(1))
        score, _ = measure(t, 0.8, result.samples.numpy(), [1], [1])
        assert abs(score["D"] - expected) < 0.015


def test_balanced_order_and_empty_charged_passes():
    assert separator_levels(7) == [[3], [1, 5], [0, 2, 4, 6]]
    for length in [2, 5, 16]:
        for k in [1, 2, 4, 8]:
            groups = reveal_groups("chain", length, k)
            assert len(groups) == k
            assert sorted(j for group in groups for j in group) == list(range(length))
    assert reveal_groups("board", 2, 8)[-1] == []


def test_subs_and_loss_reference_weight():
    model = Denoiser(3, 2, width=8, depth=1, heads=2)
    y = torch.tensor([[0, 3], [3, 2]])
    out = model(y, torch.ones(2), torch.zeros(2)).exp()
    assert torch.allclose(out.sum(dim=-1), torch.ones(2, 2))
    assert out[0, 0, 0] == 1 and out[1, 1, 2] == 1
    eps = 0.001
    t = torch.tensor([0.1, 0.5, 1.0])
    sigma, derivative = noise(t, eps)
    assert torch.allclose(-torch.expm1(-sigma), (1 - eps) * t)
    assert torch.allclose(derivative / torch.expm1(sigma), 1 / t)
    clean, x = torch.tensor([[0, 1], [2, 0]]), torch.tensor([0.3, 0.9])
    seed = 31
    reference_rng = torch.Generator().manual_seed(seed)
    times = 1e-5 + (1 - 1e-5) * torch.rand(2, generator=reference_rng)
    sig, deriv = noise(times, eps)
    mask = torch.rand(clean.shape, generator=reference_rng) < (-torch.expm1(-sig))[:, None]
    noisy = torch.where(mask, 3, clean)
    expected_loss = (-model(noisy, sig, x).gather(-1, clean[..., None]).squeeze(-1) * (deriv / torch.expm1(sig))[:, None]).mean()
    loss = denoising_loss(model, clean, x, torch.Generator().manual_seed(seed))
    assert torch.allclose(loss, expected_loss)
    loss.backward()
    assert all(p.grad is None or torch.all(torch.isfinite(p.grad)) for p in model.parameters())
