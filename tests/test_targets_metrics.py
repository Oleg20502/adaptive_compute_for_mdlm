import numpy as np
import pytest

from adaptive_mdlm.metrics import histogram, measure, mixture_score, tv
from adaptive_mdlm.targets import Target


def target(mode="chain", n=3, length=4, rho=0.9):
    return Target.create({"mode": mode, "n": n, "length": length, "rho_max": rho,
                          "permutation_seed": 13, "permutation_kind": "random"})


@pytest.mark.parametrize("x", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("mode,length", [("board", 2), ("chain", 4)])
def test_exact_joint_marginals_pairs_windows(x, mode, length):
    t = target(mode, length=length)
    states, pmf = t.enumerate_joint(x)
    assert pmf.sum() == pytest.approx(1)
    for j in range(length):
        assert np.allclose(np.bincount(states[:, j], weights=pmf, minlength=t.n), 1 / t.n)
    for lag in range(1, length):
        for j in range(length - lag):
            codes = states[:, j] * t.n + states[:, j + lag]
            pair = np.bincount(codes, weights=pmf, minlength=t.n**2).reshape(t.n, t.n)
            assert np.allclose(pair, t.pair_pmf(x, j, lag))
            assert pair[np.arange(t.n), t.composition(j, lag)].sum() == pytest.approx(t.hit_rate(x, lag))
    width = min(3, length)
    for j in range(length - width + 1):
        codes = np.ravel_multi_index(states[:, j:j + width].T, (t.n,) * width)
        window = np.bincount(codes, weights=pmf, minlength=t.n**width).reshape((t.n,) * width)
        assert np.allclose(window, t.window_pmf(x, j, width))


def test_board_ideal_tv_and_endpoints():
    t = target("board", n=5, length=2)
    for x in [0, 0.2, 0.8, 1]:
        assert tv(t.pair_pmf(x), np.full((5, 5), 1 / 25)) == pytest.approx(x * 0.8)
    y = t.sample(1, np.random.default_rng(42), 1000)
    assert np.all(y[:, 1] == t.permutations[0, y[:, 0]])
    impossible = np.array([[0, (int(t.permutations[0, 0]) + 1) % 5]])
    assert np.isneginf(t.log_prob(1, impossible)[0])


def test_empirical_target_and_fixed_permutations():
    t = target()
    original = t.permutations.copy()
    for x in [0, 0.5, 1]:
        y = t.sample(x, np.random.default_rng(7), 60000)
        scores, _ = measure(t, x, y, [1, 2], [0.5, 0.5])
        assert scores["D"] < 0.02
        assert scores["window_tv_mean"] < 0.025
        assert scores["marginal_max"] < 0.01
    assert np.array_equal(original, t.permutations)


def test_board_and_chain_differ_at_same_x():
    a, b = target("board", length=2), target("chain", length=2)
    assert not np.allclose(a.pair_pmf(1), b.pair_pmf(1))
    for rho in [0, 1, 1.1]:
        with pytest.raises(ValueError):
            target(rho=rho)


def test_higher_order_diagnostic_detects_pairwise_invisible_error():
    t = target(n=2, length=3)
    # Even parity distribution: every pair is independent uniform, joint isn't.
    y = np.tile([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], (100, 1))
    scores, _ = measure(t, 0, y, [1, 2], [0.5, 0.5])
    assert scores["D"] == 0
    assert scores["marginal_max"] == 0
    assert scores["window_tv_mean"] == pytest.approx(0.5)


def test_mode_collapse_is_not_good_distribution_quality():
    t = target("board", length=2)
    y = np.tile([0, t.permutations[0, 0]], (1000, 1))
    scores, counts = measure(t, 1, y, [1], [1])
    assert scores["hit_1"] == 1
    assert scores["D"] == pytest.approx(1 - 1 / t.n)
    assert counts["pair_1"].sum() == len(y)


def test_mixture_distance_is_not_expected_distance():
    t = target("board", n=2, length=2)
    first = np.tile([0, 0], (100, 1))
    second = np.tile([[0, 1], [1, 0], [1, 1]], (100, 1))
    score_a, counts_a = measure(t, 0, first, [1], [1])
    score_b, counts_b = measure(t, 0, second, [1], [1])
    mixed = mixture_score(t, 0, [counts_a, counts_b], [0.25, 0.75], [1], [1])
    assert mixed["D"] == pytest.approx(0)
    assert 0.25 * score_a["D"] + 0.75 * score_b["D"] > 0


@pytest.mark.parametrize("y", [np.array([[0, 3]]), np.array([[0.0, 1.0]]), np.empty((0, 2), dtype=int)])
def test_invalid_samples_rejected(y):
    with pytest.raises(ValueError):
        measure(target("board", length=2), 0.5, y, [1], [1])
