import numpy as np
import pytest

from adaptive_text.allocation import minimum_compute, optimize
from adaptive_text.deterministic_allocation import independent_stats, minimum_stats, oracle_policy, oracle_stats
from adaptive_text.deterministic_analysis import cohort_report


def test_known_fractional_optimum_and_no_forced_spending():
    rewards = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 0]])
    costs = np.array([1, 3, 9])
    policy = oracle_policy(rewards, costs, 2)
    # Upgrade first question completely (mean cost .5), second by.25 (.5).
    assert np.allclose(policy, [[0, 1, 0], [.75, 0, .25], [1, 0, 0], [1, 0, 0]])
    assert (policy @ costs).mean() == 2
    assert np.mean(np.sum(policy*rewards, 1)) == .5625
    saturated = oracle_policy(rewards, costs, 9)
    assert (saturated @ costs).mean() == 3.5
    assert np.mean(np.sum(saturated*rewards, 1)) == .75


def test_random_nonmonotone_policies_and_inverse_match_scipy_lp():
    rng = np.random.default_rng(290)
    for _ in range(20):
        rewards = rng.integers(0, 2, (13, 4));costs = np.array([2., 5, 12, 25])
        cap = float(rng.uniform(2, 25))
        policy = oracle_policy(rewards, costs, cap)
        lp = optimize(rewards, costs, cap)
        assert np.mean(np.sum(policy*rewards, 1)) == pytest.approx(np.mean(np.sum(lp*rewards, 1)), abs=1e-8)
        assert (policy @ costs).mean() == pytest.approx((lp @ costs).mean(), abs=1e-7)
        accuracy, actual, mixture = independent_stats(rewards.mean(0), costs, [cap])
        lp = optimize(rewards, costs, cap, 'independent')
        assert accuracy[0, 0] == pytest.approx(np.mean(np.sum(lp*rewards, 1)), abs=1e-8)
        assert actual[0, 0] == pytest.approx((lp @ costs).mean(), abs=1e-7)
        patterns, counts = np.unique(rewards, axis=0, return_counts=True)
        a, c, _ = oracle_stats(patterns, counts/len(rewards), costs, [cap])
        assert a[0, 0] == pytest.approx(np.mean(np.sum(policy*rewards, 1)))
        assert c[0, 0] == pytest.approx((policy @ costs).mean())
        targets = [.2, .5, .9]
        ind, ora = minimum_stats(patterns, counts/len(rewards), costs, targets)
        points = [{'mean_nfe': float(c), 'accuracy': float(a)} for c, a in zip(costs, rewards.mean(0))]
        for j, target in enumerate(targets):
            reference = minimum_compute(points, target)
            assert (reference is None and np.isnan(ind[0, j])) or ind[0, j] == pytest.approx(reference)
            if np.isfinite(ora[0, j]):
                solved = oracle_policy(rewards, costs, ora[0, j])
                assert np.mean(np.sum(solved*rewards, 1)) >= target-1e-9


def test_refitted_pattern_bootstrap_is_paired_and_reproducible():
    rewards = np.array([[0, 1, 0], [0, 1, 1], [1, 0, 0], [0, 0, 0], [0, 1, 1]])
    costs, caps = np.array([1., 3, 9]), np.array([1., 2, 4, 9])
    report, policies = cohort_report(rewards, costs, caps, 200, 6101)
    again, _ = cohort_report(rewards, costs, caps, 200, 6101)
    assert report == again
    for point in report['frontiers']['oracle']:
        assert point['mean_nfe'] <= point['budget_cap']+1e-9
        _, _, mix = independent_stats(rewards.mean(0), costs, [point['mean_nfe']])
        assert point['accuracy_gain'] == pytest.approx(point['accuracy']-np.sum(mix[0, 0]*rewards.mean(0)))
    assert any(p['bootstrap_joint_attainment'] < 1 for p in report['compute_for_accuracy'])
    assert report['transitions'][0]['correct_to_wrong'] == 1
    with pytest.raises(ValueError, match='binary rewards'):
        oracle_policy([[.5, 1]], [1, 2], 1.5)
