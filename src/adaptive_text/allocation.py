"""Standalone sparse LPs: maximize selection utility under an expected cost cap."""

import numpy as np
from scipy.optimize import linprog
from scipy import sparse


def optimize(utilities, costs, budget, kind="oracle"):
    utilities, costs = np.asarray(utilities, float), np.asarray(costs, float)
    if (utilities.ndim != 2 or utilities.size == 0 or costs.shape != (utilities.shape[1],)
            or not np.all(np.isfinite(utilities)) or not np.all(np.isfinite(costs))
            or np.any(costs <= 0) or not np.isfinite(budget) or budget < min(costs) - 1e-9):
        raise ValueError("Invalid utilities, costs or infeasible cost cap")
    n, m = utilities.shape
    if kind == "independent":
        objective = -utilities.mean(axis=0)
        eq = np.ones((1, m))
        cost_row = costs[None, :]
        rhs = np.ones(1)
    elif kind == "oracle":
        objective = -utilities.ravel() / n
        eq = sparse.kron(sparse.eye(n, format="csr"), np.ones((1, m)), format="csr")
        cost_row = sparse.csr_matrix(np.tile(costs, n)[None, :] / n)
        rhs = np.ones(n)
    else:
        raise ValueError("kind must be independent or oracle")
    result = linprog(objective, A_ub=cost_row, b_ub=[budget], A_eq=eq, b_eq=rhs,
                     bounds=(0, 1), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    # Lexicographic tie-break: among selection-optimal policies prefer the
    # cheapest. This matters when many noisy Bernoulli utility estimates tie.
    secondary_cost = cost_row.toarray().ravel() if sparse.issparse(cost_row) else cost_row.ravel()
    constraints = sparse.vstack([sparse.csr_matrix(cost_row), sparse.csr_matrix(objective[None, :])])
    cheapest = linprog(secondary_cost, A_ub=constraints, b_ub=[budget, result.fun + 1e-10],
                       A_eq=eq, b_eq=rhs, bounds=(0, 1), method="highs")
    if not cheapest.success:
        raise RuntimeError(cheapest.message)
    result = cheapest
    policy = (np.tile(result.x, (n, 1)) if kind == "independent" else result.x.reshape(n, m))
    policy = np.maximum(policy, 0)
    policy /= policy.sum(axis=1, keepdims=True)
    if np.mean(policy @ costs) > budget + 1e-6:
        raise RuntimeError("Optimizer violated the compute constraint")
    return policy


def evaluate(policy, utilities, costs):
    per_question = np.sum(policy * utilities, axis=1)
    return {"accuracy": float(per_question.mean()), "mean_nfe": float(np.mean(policy @ costs)),
            "allocation": policy.mean(axis=0).tolist()}, per_question


def minimum_compute(points, accuracy):
    """Minimum cost in the convex hull of measured frozen policy outcomes.

    Mixing is allowed, but no extrapolation and no re-fitting on test labels.
    This is a descriptive eval envelope, not a deployable policy selection rule.
    """
    if not points or accuracy > max(p["accuracy"] for p in points) + 1e-10:
        return None
    result = linprog([p["mean_nfe"] for p in points],
                     A_ub=[[-p["accuracy"] for p in points]], b_ub=[-accuracy],
                     A_eq=[np.ones(len(points))], b_eq=[1.0], bounds=(0, 1), method="highs")
    return float(result.fun) if result.success else None
