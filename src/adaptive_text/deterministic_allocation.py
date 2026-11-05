"""Exact binary-outcome oracle and small input-independent mixtures.

Binary rewards reduce the oracle to fractional upgrades ordered by extra NFE:
each baseline failure can gain exactly one success, at its cheapest correct K.
Joint outcome-pattern counts are sufficient for a paired question bootstrap.
"""

import numpy as np


def validate(rewards, costs):
    r, c = np.asarray(rewards), np.asarray(costs, float)
    if (r.ndim != 2 or not r.size or c.shape != (r.shape[1],) or
            not np.all((r == 0) | (r == 1)) or not np.all(np.isfinite(c)) or
            np.any(c <= 0) or np.any(np.diff(c) <= 0)):
        raise ValueError('Binary oracle requires nonempty binary rewards and increasing positive costs')
    return r.astype(np.int8), c


def oracle_stats(patterns, probabilities, costs, budgets):
    """Return accuracy, cost, allocations for each probability row/budget."""
    r, c = validate(patterns, costs)
    w = np.atleast_2d(np.asarray(probabilities, float))
    b = np.asarray(budgets, float)
    b = np.broadcast_to(b, (len(w), b.shape[-1]))
    if (w.shape[1] != len(r) or np.any(w < 0) or not np.allclose(w.sum(1), 1)
            or not np.all(np.isfinite(b)) or np.any(b < c[0]-1e-9)):
        raise ValueError('Invalid binary oracle weights/budgets')
    accuracy = np.broadcast_to((w @ r[:, 0])[:, None], b.shape).copy()
    mean_cost = np.full(b.shape, c[0])
    allocation = np.zeros((*b.shape, len(c))); allocation[..., 0] = 1
    remaining = np.maximum(b-c[0], 0)
    first = np.argmax(r, axis=1)
    eligible = (r[:, 0] == 0) & np.any(r, axis=1)
    for j in range(1, len(c)):
        mass = w[:, eligible & (first == j)].sum(1)
        take = np.minimum(mass[:, None], remaining/(c[j]-c[0]))
        accuracy += take
        spent = take*(c[j]-c[0])
        mean_cost += spent; remaining = np.maximum(remaining-spent, 0)
        allocation[..., j] = take; allocation[..., 0] -= take
    return accuracy, mean_cost, allocation


def oracle_policy(rewards, costs, budget):
    r, c = validate(rewards, costs)
    if not np.isfinite(budget) or budget < c[0]-1e-9:
        raise ValueError('Infeasible binary oracle budget')
    policy = np.zeros(r.shape); policy[:, 0] = 1
    first = np.argmax(r, axis=1)
    eligible = (r[:, 0] == 0) & np.any(r, axis=1)
    remaining = max(budget-c[0], 0)
    for j in range(1, len(c)):
        rows = eligible & (first == j)
        mass = rows.mean()
        fraction = min(1., remaining/(mass*(c[j]-c[0]))) if mass else 0.
        policy[rows, j] = fraction; policy[rows, 0] = 1-fraction
        remaining = max(0, remaining-mass*fraction*(c[j]-c[0]))
    return policy


def independent_stats(means, costs, budgets):
    """Enumerate fixed actions and two-action mixtures, including nonadjacent K."""
    u, c = np.atleast_2d(np.asarray(means, float)), np.asarray(costs, float)
    b = np.asarray(budgets, float)
    b = np.broadcast_to(b, (len(u), b.shape[-1]))
    if (c.ndim != 1 or not c.size or u.shape[1] != len(c) or not np.all(np.isfinite(c))
            or not np.all(np.isfinite(u)) or np.any(np.diff(c) <= 0)
            or np.any(c <= 0) or not np.all(np.isfinite(b)) or np.any(b < c[0]-1e-9)):
        raise ValueError('Invalid independent means/costs/budgets')
    best = np.full(b.shape, -np.inf); actual = np.full(b.shape, np.inf)
    allocation = np.zeros((*b.shape, len(c)))
    def admit(value, cost, allowed, i, j=None, q=None):
        better = allowed & ((value > best+1e-12) | ((np.abs(value-best) <= 1e-12) & (cost < actual-1e-10)))
        best[better] = np.broadcast_to(value, b.shape)[better]
        actual[better] = np.broadcast_to(cost, b.shape)[better]
        allocation[better] = 0
        allocation[..., i][better] = 1 if j is None else (1-q)[better]
        if j is not None:
            allocation[..., j][better] = q[better]
    for j in range(len(c)):
        admit(u[:, j, None], c[j], b >= c[j]-1e-10, j)
    for i in range(len(c)):
        for j in range(i+1, len(c)):
            q = np.clip((b-c[i])/(c[j]-c[i]), 0, 1)
            value = (1-q)*u[:, i, None]+q*u[:, j, None]
            admit(value, b, (b >= c[i]) & (b <= c[j]), i, j, q)
    return best, actual, allocation


def minimum_stats(patterns, probabilities, costs, targets):
    """Exact inverse frontiers; unreachable targets are NaN, never extrapolated."""
    r, c = validate(patterns, costs)
    w = np.atleast_2d(np.asarray(probabilities, float))
    targets = np.asarray(targets, float)[None, :]
    if (w.shape[1] != len(r) or not np.all(np.isfinite(w)) or np.any(w < 0)
            or not np.allclose(w.sum(1), 1) or not np.all(np.isfinite(targets))):
        raise ValueError('Invalid inverse weights/targets')
    means = w @ r
    independent = np.full((len(w), targets.shape[1]), np.inf)
    for j in range(len(c)):
        independent = np.minimum(independent, np.where(targets <= means[:, j, None]+1e-12, c[j], np.inf))
    for i in range(len(c)):
        for j in range(i+1, len(c)):
            difference = means[:, j, None]-means[:, i, None]
            q = np.divide(targets-means[:, i, None], difference,
                          out=np.zeros_like(independent), where=difference > 1e-12)
            valid = (difference > 1e-12) & (q >= 0) & (q <= 1+1e-12)
            independent = np.minimum(independent, np.where(valid, c[i]+np.clip(q, 0, 1)*(c[j]-c[i]), np.inf))
    independent[~np.isfinite(independent)] = np.nan
    remaining = np.maximum(targets-means[:, 0, None], 0)
    oracle = np.full(independent.shape, c[0])
    first = r.argmax(1)
    eligible = (r[:, 0] == 0) & r.any(1)
    for j in range(1, len(c)):
        mass = w[:, eligible & (first == j)].sum(1)[:, None]
        take = np.minimum(mass, remaining)
        oracle += take*(c[j]-c[0]); remaining = np.maximum(remaining-take, 0)
    oracle[remaining > 1e-10] = np.nan
    return independent, oracle
