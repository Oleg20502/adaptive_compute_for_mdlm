"""Linear-program allocation. Policies are selected only on selection scores."""

import numpy as np
from scipy.optimize import linprog


def optimize(errors, costs, budget, kind="oracle", weights=None, exact=True):
    errors, costs = np.asarray(errors, float), np.asarray(costs, float)
    nx, nk = errors.shape
    weights = np.full(nx, 1 / nx) if weights is None else np.asarray(weights, float)
    if (costs.shape != (nk,) or np.any(np.diff(costs) <= 0)
            or not np.all(np.isfinite(errors)) or weights.shape != (nx,)
            or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
            or not costs[0] <= budget <= costs[-1]):
        raise ValueError("Invalid errors, sorted costs, weights or budget")
    if kind not in {"oracle", "independent", "monotone"}:
        raise ValueError("Unknown policy family")
    if kind == "independent":
        objective = weights @ errors
        eq = [np.ones(nk)]
        rhs = [1.0]
        cost_row = costs
    else:
        objective = (weights[:, None] * errors).ravel()
        eq = np.zeros((nx, nx * nk))
        for i in range(nx):
            eq[i, i * nk:(i + 1) * nk] = 1
        eq, rhs = list(eq), [1.0] * nx
        cost_row = (weights[:, None] * np.broadcast_to(costs, errors.shape)).ravel()
    ub, ub_rhs = [], []
    if kind == "monotone":
        # Ordered CDFs admit a common-uniform coupling into monotone step policies.
        for i in range(nx - 1):
            for k in range(nk - 1):
                row = np.zeros(nx * nk)
                row[i * nk:i * nk + k + 1] = -1
                row[(i + 1) * nk:(i + 1) * nk + k + 1] = 1
                ub.append(row)
                ub_rhs.append(0.0)
    if exact:
        eq.append(cost_row)
        rhs.append(budget)
    else:
        ub.append(cost_row)
        ub_rhs.append(budget)
    result = linprog(objective, A_eq=np.asarray(eq), b_eq=rhs,
                     A_ub=np.asarray(ub) if ub else None, b_ub=ub_rhs if ub else None,
                     bounds=(0, 1), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    policy = (np.broadcast_to(result.x, (nx, nk)).copy() if kind == "independent"
              else result.x.reshape(nx, nk))
    policy = np.clip(policy, 0, 1)
    policy /= policy.sum(axis=1, keepdims=True)
    return policy


def lagrangian(errors, costs, lambdas):
    # Sorted costs and np.argmin give the lower K on a tie.
    return np.array([np.argmin(errors + lam * np.asarray(costs)[None, :], axis=1)
                     for lam in lambdas])


def expected(errors, policy, weights=None):
    nx = policy.shape[0]
    weights = np.full(nx, 1 / nx) if weights is None else np.asarray(weights)
    return float(np.sum(weights[:, None] * policy * errors))
