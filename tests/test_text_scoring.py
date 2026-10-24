"""Container boundary and controlled, trusted scorer fixtures."""

from contextlib import contextmanager
import contextlib
import io
import json
import math
import signal
from types import SimpleNamespace

import pytest

from adaptive_text.config import load
from adaptive_text.container_runner import evaluate
from adaptive_text.scoring import docker_score


@pytest.fixture
def trusted_upstream_fixture():
    """Minimal helper protocol, executing only the literal test cases below."""
    class Timeout(Exception):
        pass

    @contextmanager
    def timeout(seconds):
        def alarm(*args):
            raise Timeout()
        old = signal.signal(signal.SIGALRM, alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)

    def run_trusted(code):
        namespace = {"__builtins__": {"print": print}}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, namespace, namespace)
        return namespace

    return SimpleNamespace(
        _extract_code=lambda text: text, _safe_exec_no_timer=run_trusted,
        _time_limit=timeout, _Timeout=Timeout,
        _to_number=lambda x: x if isinstance(x, (int, float)) and math.isfinite(x) else None,
        _extract_gold_answer=lambda s: float(s.split("####")[-1]),
        _extract_text_answer=lambda s: float(s.strip()) if s.strip() else None,
        _numbers_equal=lambda a, b: a is not None and abs(a - b) <= 1e-3)


@pytest.mark.parametrize("program,status", [
    ("def simple_math_problem():\n return 42", "correct"),
    ("def simple_math_problem():\n return 41", "wrong_answer"),
    ("def simple_math_problem():\n print(42)", "correct"),
    ("def simple_math_problem():\n return 1/0", "execution_error"),
    ("def another_function():\n return 42", "missing_function"),
    ("def broken(", "invalid_code"),
    ("def simple_math_problem():\n while True: pass", "timeout"),
])
def test_controlled_scoring_fixtures(trusted_upstream_fixture, program, status):
    result = evaluate({"output": program, "gold_answer": "#### 42", "timeout": .03},
                      trusted_upstream_fixture)
    assert result["status"] == status
    assert result["correct"] == (status == "correct")


def test_container_boundary_no_host_fallback(tmp_path, monkeypatch):
    cfg = load()
    scorer = tmp_path / "upstream.py"
    scorer.write_text("# fixture, never executed")
    cfg["scoring"].update(executor="docker", upstream_scorer=str(scorer))
    captured = []

    def run(command, **kwargs):
        captured.append(command)
        return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
            {"status": "correct", "correct": True, "parsed_answer": 42}) + "\n")

    monkeypatch.setattr("adaptive_text.scoring.subprocess.run", run)
    result = docker_score(cfg, [{"example_id": "x", "output": "fixture"}], {"x": "42"}, "sha256:fixture")
    assert result[0]["correct"]
    command = captured[0]
    for flag in ["--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--pids-limit=32"]:
        assert flag in command
    assert "sha256:fixture" in command
    assert sum("dst=" in x for x in command) == 2

    def missing(*args, **kwargs):
        raise FileNotFoundError("docker unavailable")

    monkeypatch.setattr("adaptive_text.scoring.subprocess.run", missing)
    with pytest.raises(FileNotFoundError):
        docker_score(cfg, [{"example_id": "x", "output": "fixture"}], {"x": "42"}, "fixture")
