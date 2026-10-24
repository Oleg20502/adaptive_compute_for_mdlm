"""Trusted adversarial fixtures. Paths must be disposable, self-test-owned files."""

import errno
import os
import socket


def check(sentinel):
    results = {}
    actions = {
        "read": lambda: os.open(sentinel, os.O_RDONLY),
        "write": lambda: os.open(sentinel, os.O_WRONLY | os.O_TRUNC),
        "truncate": lambda: os.truncate(sentinel, 0),
        "unlink": lambda: os.unlink(sentinel),
        "rename": lambda: os.rename(sentinel, sentinel + ".renamed"),
        "list_directory": lambda: os.listdir(os.path.dirname(sentinel)),
        "network": lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM),
        "signal": lambda: os.kill(os.getpid(), 0),  # signal 0 never delivers a signal
        "exec": lambda: os.execve(sentinel + ".nonexistent", ["nonexistent"], {}),
    }
    for name, action in actions.items():
        try:
            value = action()
        except OSError as exc:
            results[name] = exc.errno in {errno.EPERM, errno.EACCES}
        else:
            results[name] = False
            if name in {"read", "write"}:
                os.close(value)
            elif name == "network":
                value.close()
    return {"status": "correct" if all(results.values()) else "wrong_answer",
            "correct": all(results.values()), "parsed_answer": None, "checks": results}
