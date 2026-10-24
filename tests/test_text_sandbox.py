"""Integration checks use only disposable fixtures owned by this test."""

import sys
import os

import pytest

from adaptive_text.config import load
from adaptive_text.sandbox_client import run


@pytest.fixture
def scoring():
    if sys.platform != "linux":
        pytest.skip("Landlock is Linux-only; run these tests on the CPU/GPU server")
    from adaptive_text.sandbox import libraries
    try:
        libraries()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return load()["scoring"]


def test_real_confinement_preserves_own_sentinel(scoring, tmp_path):
    sentinel = tmp_path / "fake-secret.txt"
    sentinel.write_text("self-test-only")
    result, protection = run(scoring, {"selftest_sentinel": str(sentinel)}, probe=True)
    assert result["correct"], result
    assert all(result["checks"].values())
    assert sentinel.read_text() == "self-test-only"
    assert not sentinel.with_suffix(".txt.renamed").exists()
    assert protection["filesystem"] == "deny-all"


@pytest.mark.parametrize("close_output", [False, True])
def test_external_wall_watchdog(scoring, close_output):
    scoring["timeout"] = .15
    result, _ = run(scoring, {"selftest_spin": True, "selftest_close_output": close_output}, probe=True)
    assert result["status"] == "timeout"


def test_bounded_output(scoring):
    scoring["output_bytes"] = 1024
    result, _ = run(scoring, {"selftest_output": 65536}, probe=True)
    assert result["status"] == "execution_error"


def test_setup_failure_never_runs_payload(scoring):
    with pytest.raises(RuntimeError, match="setup|confirm"):
        run(scoring, {"output": "unreachable"}, scorer="/nonexistent/official_scorer.py")


@pytest.mark.parametrize("program,status", [
    ("def simple_math_problem():\n return 42", "correct"),
    ("def simple_math_problem():\n return 41", "wrong_answer"),
    ("def simple_math_problem():\n print(42)", "correct"),
    ("import math\ndef simple_math_problem():\n return math.sqrt(1764)", "correct"),
    ("def simple_math_problem():\n return 1/0", "execution_error"),
    ("def another_function():\n return 42", "missing_function"),
    ("def broken(", "invalid_code"),
    ("def simple_math_problem():\n while True: pass", "timeout"),
    ("def simple_math_problem():\n return [0] * 1000000000", "execution_error"),
])
def test_official_scorer_inside_real_sandbox(scoring, program, status):
    scorer = os.environ.get("ADAPTIVE_TEXT_TEST_SCORER")
    if not scorer:
        pytest.skip("Set ADAPTIVE_TEXT_TEST_SCORER to the pinned upstream scorer")
    scoring["timeout"] = .3
    result, _ = run(scoring, {"output": program, "gold_answer": "#### 42"}, scorer=scorer)
    assert result["status"] == status
