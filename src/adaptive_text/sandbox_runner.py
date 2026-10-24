"""One completion per confined process. Only trusted setup precedes install()."""

import argparse
import importlib.util
import json
import math
import os
import signal
import sys

from adaptive_text import sandbox
from adaptive_text.container_runner import evaluate
from adaptive_text.sandbox_checks import check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorer")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    try:
        request = json.load(sys.stdin)
        upstream = None
        if not args.probe:
            spec = importlib.util.spec_from_file_location("official_scorer", args.scorer)
            upstream = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(upstream)
        # Env is already minimal, but expose no environment to generated code.
        os.environ.clear()
        protection = sandbox.install(request["memory_mb"], request["timeout"])
        print(json.dumps({"sandbox_ready": protection}), flush=True)
    except BaseException as exc:
        print(json.dumps({"sandbox_setup_error": str(exc)}), flush=True)
        return 70
    try:
        if args.probe:
            if request.get("selftest_sentinel"):
                result = check(request["selftest_sentinel"])
            elif request.get("selftest_spin"):
                if request.get("selftest_close_output"):
                    os.close(1)
                    os.close(2)
                while True:
                    pass
            elif request.get("selftest_output"):
                os.write(1, b"x" * request["selftest_output"])
                result = {"status": "wrong_answer", "correct": False, "parsed_answer": None}
            else:
                result = {"status": "correct", "correct": True, "parsed_answer": 42}
        else:
            result = evaluate(request, upstream)
        print(json.dumps({"result": result}, allow_nan=False), flush=True)
        return 0
    except BaseException:
        print(json.dumps({"result": {"status": "execution_error", "correct": False,
                                     "parsed_answer": None}}), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
