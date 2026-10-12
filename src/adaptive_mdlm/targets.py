"""Exact permutation targets from docs/toy_experiment.md."""

from dataclasses import dataclass
import itertools

import numpy as np


@dataclass
class Target:
    mode: str
    n: int
    length: int
    rho_max: float
    permutations: np.ndarray

    def __post_init__(self):
        if self.mode not in {"board", "chain"} or self.n < 2 or self.length < 2:
            raise ValueError("Invalid target mode, alphabet size or length")
        if self.mode == "board" and self.length != 2:
            raise ValueError("Board has exactly two output positions")
        if self.mode == "chain" and not 0 < self.rho_max < 1:
            raise ValueError("Stochastic chain requires 0 < rho_max < 1")
        self.permutations = np.asarray(self.permutations, dtype=np.int64)
        if self.permutations.shape != (self.length - 1, self.n):
            raise ValueError("One permutation required per edge")
        if not np.all(np.sort(self.permutations, axis=1) == np.arange(self.n)):
            raise ValueError("Invalid permutations")

    @classmethod
    def create(cls, cfg):
        rng = np.random.default_rng(cfg["permutation_seed"])
        n, length = cfg["n"], cfg["length"]
        kind = cfg["permutation_kind"]
        if kind not in {"identity", "random"}:
            raise ValueError("permutation_kind must be identity or random")
        perms = np.stack([
            np.arange(n) if kind == "identity" else rng.permutation(n)
            for _ in range(length - 1)
        ])
        return cls(cfg["mode"], n, length, cfg["rho_max"], perms)

    def strength(self, x):
        x = np.asarray(x, dtype=float)
        if np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1)):
            raise ValueError("Condition x must lie in [0,1]")
        return x if self.mode == "board" else self.rho_max * x

    def sample(self, x, rng, count=None):
        x = np.asarray(x, dtype=float)
        if x.ndim == 0:
            if count is None or count < 1:
                raise ValueError("Positive count required for scalar x")
            x = np.full(count, float(x))
        if x.ndim != 1 or len(x) == 0:
            raise ValueError("Expected nonempty scalar/vector conditions")
        rho = self.strength(x)
        y = rng.integers(self.n, size=(len(x), self.length))
        for j in range(1, self.length):
            copy = rng.random(len(x)) < rho
            y[copy, j] = self.permutations[j - 1, y[copy, j - 1]]
        return y

    def composition(self, start, lag):
        if start < 0 or lag < 1 or start + lag >= self.length:
            raise ValueError("Invalid pair positions")
        out = np.arange(self.n)
        for edge in range(start, start + lag):
            out = self.permutations[edge, out]
        return out

    def pair_pmf(self, x, start=0, lag=1):
        rho = float(self.strength(x)) ** lag
        pmf = np.full((self.n, self.n), (1 - rho) / self.n**2)
        pmf[np.arange(self.n), self.composition(start, lag)] += rho / self.n
        return pmf

    def hit_rate(self, x, lag=1):
        return 1 / self.n + self.strength(x)**lag * (1 - 1 / self.n)

    def window_pmf(self, x, start, size):
        if size < 1 or start < 0 or start + size > self.length:
            raise ValueError("Invalid window")
        rho = float(self.strength(x))
        coords = np.indices((self.n,) * size)
        pmf = np.full((self.n,) * size, 1 / self.n)
        for j in range(1, size):
            hit = coords[j] == self.permutations[start + j - 1, coords[j - 1]]
            pmf *= (1 - rho) / self.n + rho * hit
        return pmf

    def log_prob(self, x, y):
        y = np.asarray(y)
        if y.ndim != 2 or y.shape[1] != self.length or np.any((y < 0) | (y >= self.n)):
            raise ValueError("Invalid clean sequences")
        rho = self.strength(x)
        if rho.ndim:
            rho = rho[:, None]
        hits = np.stack([
            y[:, j] == self.permutations[j - 1, y[:, j - 1]]
            for j in range(1, self.length)
        ], axis=1)
        with np.errstate(divide="ignore"):
            return -np.log(self.n) + np.log((1 - rho) / self.n + rho * hits).sum(axis=1)

    def enumerate_joint(self, x, max_states=65536):
        if self.n**self.length > max_states:
            raise ValueError("Joint enumeration exceeds max_states")
        states = np.array(list(itertools.product(range(self.n), repeat=self.length)))
        return states, np.exp(self.log_prob(x, states))
