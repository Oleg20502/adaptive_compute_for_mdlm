import itertools

import numpy as np
import pytest

from adaptive_mdlm.allocation import expected, lagrangian, optimize


def test_two_budget_ideal_oracle_matches_monotone_and_beats_random():
    x = np.linspace(0, 1, 21)
    errors = np.stack([x * 0.8, np.zeros(len(x))], axis=1)
    oracle = optimize(errors, [1, 2], 1.5)
    monotone = optimize(errors, [1, 2], 1.5, "monotone")
    independent = optimize(errors, [1, 2], 1.5, "independent")
    assert expected(errors, oracle) == pytest.approx(expected(errors, monotone))
    assert expected(errors, oracle) < expected(errors, independent)
    assert np.mean(oracle @ [1, 2]) == pytest.approx(1.5)
    assert np.allclose(independent, [0.5, 0.5])


def test_oracle_lp_matches_enumerated_policy_mixture():
    errors = np.array([[0.1, 0.5, 0.2], [0.8, 0.4, 0.7], [0.5, 0.6, 0.2]])
    costs, weights = np.array([1, 2, 4]), np.array([0.2, 0.3, 0.5])
    points = []
    for choices in itertools.product(range(3), repeat=3):
        choices = np.array(choices)
        points.append((weights @ costs[choices], weights @ errors[np.arange(3), choices]))
    budget = 2.3
    candidates = [d for b, d in points if np.isclose(b, budget)]
    for (b1, d1), (b2, d2) in itertools.combinations(points, 2):
        if min(b1, b2) <= budget <= max(b1, b2) and b1 != b2:
            ratio = (budget - b1) / (b2 - b1)
            candidates.append(d1 + ratio * (d2 - d1))
    policy = optimize(errors, costs, budget, weights=weights)
    assert expected(errors, policy, weights) == pytest.approx(min(candidates))
    assert weights @ policy @ costs == pytest.approx(budget)


def test_monotone_fractional_policy_is_ordered_and_optimal_over_enumeration():
    errors = np.array([[0.2, 0.8, 0.1], [0.7, 0.3, 0.2], [0.5, 0.8, 0.4]])
    costs = np.array([1, 2, 4])
    budget = 2.5
    points = [(np.mean(costs[list(c)]), np.mean(errors[np.arange(3), list(c)]))
              for c in itertools.combinations_with_replacement(range(3), 3)]
    candidates = []
    for (b1, d1), (b2, d2) in itertools.combinations(points, 2):
        if min(b1, b2) <= budget <= max(b1, b2) and b1 != b2:
            ratio = (budget - b1) / (b2 - b1)
            candidates.append(d1 + ratio * (d2 - d1))
    policy = optimize(errors, costs, budget, "monotone")
    assert np.all(np.diff(policy.cumsum(axis=1), axis=0) <= 1e-8)
    assert expected(errors, policy) == pytest.approx(min(candidates))


def test_negative_gains_cap_and_exact_cost_are_distinct():
    errors = np.array([[0.1, 0.5], [0.2, 0.6]])
    cap = optimize(errors, [1, 2], 1.75, exact=False)
    exact = optimize(errors, [1, 2], 1.75)
    assert expected(errors, cap) < expected(errors, exact)
    assert np.mean(cap @ [1, 2]) == pytest.approx(1)
    assert np.mean(exact @ [1, 2]) == pytest.approx(1.75)
    assert np.array_equal(lagrangian([[0.2, 0.2]], [1, 2], [0])[0], [0])
