"""Executed ONLY inside the constrained scorer container. No host fallback.

Uses helpers from the mounted upstream sandbox_gsm8k.py rather than vendoring it.
Each completion runs in a separate child, so timeout/C-level crashes cannot
poison the next completion. The parent never imports or executes generated code.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile


def evaluate(request, upstream):
    import contextlib
    import io
    code = upstream._extract_code(request["output"])
    try:
        compile(code, "<sample>", "exec")
    except (SyntaxError, ValueError):
        return {"status": "invalid_code", "correct": False, "parsed_answer": None}
    try:
        with upstream._time_limit(request["timeout"]):
            namespace = upstream._safe_exec_no_timer(code)
            fn = namespace.get("simple_math_problem")
            if fn is None:
                return {"status": "missing_function", "correct": False, "parsed_answer": None}
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                value = fn()
    except upstream._Timeout:
        return {"status": "timeout", "correct": False, "parsed_answer": None}
    except Exception:
        return {"status": "execution_error", "correct": False, "parsed_answer": None}
    answer = upstream._to_number(value)
    if answer is None:
        answer = upstream._extract_text_answer(stdout.getvalue())
    correct = upstream._numbers_equal(answer, upstream._extract_gold_answer(request["gold_answer"]))
    return {"status": "correct" if correct else "wrong_answer", "correct": bool(correct),
            "parsed_answer": answer}


def child_limits():
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def main():
    if os.environ.get("ADAPTIVE_TEXT_CONTAINER") != "1":
        raise RuntimeError("Execution scorer must run inside its constrained container")
    if "--child" in sys.argv:
        spec = importlib.util.spec_from_file_location("upstream_scorer", "/opt/upstream_scorer.py")
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        result = evaluate(json.load(sys.stdin), upstream)
        print(json.dumps(result, allow_nan=False))
        return
    for line in sys.stdin:
        request = json.loads(line)
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            try:
                proc = subprocess.run([sys.executable, __file__, "--child"],
                                      input=json.dumps(request).encode(), stdout=stdout, stderr=stderr,
                                      timeout=request["timeout"] + 3, preexec_fn=child_limits)
                stdout.seek(0)
                value = stdout.read(1024 * 1024).decode(errors="replace")
                if proc.returncode:
                    result = {"status": "execution_error", "correct": False, "parsed_answer": None}
                else:
                    result = json.loads(value)
            except subprocess.TimeoutExpired:
                result = {"status": "timeout", "correct": False, "parsed_answer": None}
            except (ValueError, UnicodeError):
                result = {"status": "execution_error", "correct": False, "parsed_answer": None}
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
