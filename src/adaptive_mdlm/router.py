"""Ex-ante curve prediction and deployable, exactly calibrated price policies."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
import torch
from torch import nn

from .sampling import sample


class CurveRouter(nn.Module):
    def __init__(self, actions, hidden=(32, 32), offset=None, scale=1.0):
        super().__init__()
        dimensions = [1, *hidden, actions]
        layers = []
        for i, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(dimensions) - 2:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)
        self.register_buffer("offset", torch.tensor(np.zeros(actions) if offset is None else offset, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(float(scale), dtype=torch.float32))

    def forward(self, x):
        return self.offset + self.scale * self.net(2 * x.reshape(-1, 1) - 1)

    @torch.inference_mode()
    def predict(self, x):
        parameter = next(self.parameters())
        return self(torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device)).cpu().numpy().astype(float)


def interpolate(xs, values, query):
    xs, values, query = np.asarray(xs), np.asarray(values), np.asarray(query)
    if query.min() < xs[0] or query.max() > xs[-1]:
        raise ValueError("Interpolation outside training x range is not supported")
    return np.stack([np.interp(query, xs, values[:, j]) for j in range(values.shape[1])], axis=1)


@dataclass
class PricePolicy:
    costs: np.ndarray
    price: float
    tie_probability: float
    tolerance: float = 1e-8

    def probabilities(self, predictions):
        scores = np.asarray(predictions) + self.price * self.costs
        ties = scores <= scores.min(axis=1, keepdims=True) + self.tolerance
        low = ties.argmax(axis=1)
        high = len(self.costs) - 1 - ties[:, ::-1].argmax(axis=1)
        result = np.zeros_like(scores)
        rows = np.arange(len(scores))
        result[rows, low] += 1 - self.tie_probability
        result[rows, high] += self.tie_probability
        return result

    def as_dict(self):
        return {"costs": self.costs.tolist(), "price": self.price,
                "tie_probability": self.tie_probability, "tolerance": self.tolerance}

    @classmethod
    def from_dict(cls, data):
        return cls(np.asarray(data["costs"], float), data["price"], data["tie_probability"], data["tolerance"])


def calibrate(predictions, costs, budget, weights):
    """Calibrate using predicted curves and unlabeled population x only.

    Cost equality matches existing frontiers. Its dual price is allowed to be
    negative when a forced high budget would otherwise be unused. A shared
    randomization at exact price ties attains the requested expected cost.
    """
    predictions, costs, weights = map(lambda a: np.asarray(a, float), (predictions, costs, weights))
    nx, nk = predictions.shape
    if (costs.shape != (nk,) or weights.shape != (nx,) or not np.isfinite(predictions).all()
            or np.any(np.diff(costs) <= 0) or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
            or not costs[0] <= budget <= costs[-1]):
        raise ValueError("Invalid router calibration arrays/budget")
    eq = np.zeros((nx + 1, nx * nk))
    for i in range(nx):
        eq[i, i*nk:(i+1)*nk] = 1
    eq[-1] = (weights[:, None] * costs).ravel()
    result = linprog((weights[:, None] * predictions).ravel(), A_eq=eq,
                     b_eq=np.r_[np.ones(nx), budget], bounds=(0, 1), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    price = float(-result.eqlin.marginals[-1])
    # HiGHS active-set precision and float32 predictor outputs need an explicit
    # tolerance; retain the chosen value in the deployable policy artifact.
    for tolerance in [1e-10, 1e-9, 1e-8, 1e-7]:
        policy = PricePolicy(costs, price, 0.0, tolerance)
        low = float(weights @ policy.probabilities(predictions) @ costs)
        policy.tie_probability = 1.0
        high = float(weights @ policy.probabilities(predictions) @ costs)
        if low - 1e-8 <= budget <= high + 1e-8:
            policy.tie_probability = float(np.clip((budget-low)/(high-low), 0, 1)) if high-low > 1e-12 else 0.0
            actual = weights @ policy.probabilities(predictions) @ costs
            if not np.isclose(actual, budget, atol=1e-7, rtol=0):
                continue
            return policy
    raise RuntimeError("Could not realize the LP budget using dual-price ties")


def recovered_gap(router_d, oracle_d, independent_d, tolerance=1e-8):
    gap = independent_d - oracle_d
    return None if gap <= tolerance else float((independent_d-router_d)/gap)


@torch.inference_mode()
def sample_routed(model, x, predictions, policy, generator, routing_rng, sampler="standard", noise_eps=1e-3):
    """Choose each sequence's K before diffusion, group equal K, preserve order.

    RNG for choosing K is separate from diffusion sampling. Each sequence is
    charged its own K; grouping calls do not define a wall-clock speedup.
    """
    if len(x) != len(predictions) or len(x) == 0:
        raise ValueError("Nonempty x and predictions must have equal lengths")
    if np.any(policy.costs < 1) or np.any(policy.costs != np.floor(policy.costs)):
        raise ValueError("Routed diffusion requires positive integer K")
    probabilities = policy.probabilities(predictions)
    uniforms = routing_rng.random(len(x))
    indices = (uniforms[:, None] > probabilities.cumsum(axis=1)).sum(axis=1)
    indices = np.minimum(indices, len(policy.costs)-1)
    budgets = policy.costs[indices].astype(int)
    output, latency = None, 0.0
    for k in np.unique(budgets):
        positions = torch.as_tensor(np.flatnonzero(budgets == k), device=x.device)
        result = sample(model, x[positions], int(k), sampler, generator, noise_eps)
        if output is None:
            output = torch.empty((len(x), result.samples.shape[1]), dtype=result.samples.dtype, device=x.device)
        output[positions] = result.samples
        latency += result.latency_seconds
    return {"samples": output, "budgets": budgets, "mean_cost": float(budgets.mean()),
            "expected_mean_cost": float(np.mean(probabilities @ policy.costs)),
            "denoising_latency_seconds": latency}
