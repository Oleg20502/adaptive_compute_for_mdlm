"""Linux-only deny-all-files Landlock + syscall-allowlist seccomp policy.

Called only in a fresh, single-threaded scorer child, after trusted imports and
input parsing. No process-wide policy is ever installed in the caller/collector.
ABI >= 3 is mandatory (including truncate protection). No best-effort fallback.
"""

import ctypes
import ctypes.util
import errno
import math
import os
import platform
import resource


ALLOW_SYSCALLS = (
    "read", "write", "close", "fstat", "futex", "brk", "mmap", "mmap2",
    "mremap", "munmap", "mprotect", "madvise", "rt_sigaction", "rt_sigprocmask",
    "rt_sigreturn", "sigaltstack", "setitimer", "getitimer", "alarm", "clock_gettime",
    "clock_gettime64", "gettimeofday", "time", "getrusage", "getpid", "gettid",
    "sched_yield", "nanosleep", "clock_nanosleep", "clock_nanosleep_time64",
    "getrandom", "restart_syscall", "exit", "exit_group",
)


def libraries():
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("Landlock scorer requires Linux x86_64/aarch64")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(444, 0, 0, 1)  # landlock_create_ruleset VERSION query
    if abi < 3:
        raise RuntimeError(f"Landlock ABI >=3 required, got {abi}; errno={ctypes.get_errno()}")
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("libseccomp is unavailable")
    seccomp = ctypes.CDLL(name, use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_rule_add.restype = ctypes.c_int
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_load.restype = ctypes.c_int
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    return libc, seccomp, int(abi)


def install(memory_mb, timeout):
    libc, seccomp, abi = libraries()
    # Landlock ABI 4 restrictions apply to the calling thread and descendants.
    # Reject runtimes that already have worker threads; never leave one unconfined.
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Sandbox child must be single-threaded before confinement")
    for kind, limit in [(resource.RLIMIT_AS, memory_mb * 1024**2),
                        (resource.RLIMIT_CPU, max(1, math.ceil(timeout) + 1)),
                        (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0)]:
        resource.setrlimit(kind, (limit, limit))
    max_fd = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    os.closerange(3, min(max_fd, 1048576))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise RuntimeError("Cannot set no_new_privs")
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        raise RuntimeError("Cannot disable process dumping")

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    rules = Ruleset((1 << 15) - 1)  # All filesystem rights through ABI 3.
    fd = libc.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    if fd < 0:
        raise RuntimeError(f"Cannot create Landlock ruleset: errno={ctypes.get_errno()}")
    try:
        # No allow rules: no file reads/writes/exec/mkdir/unlink/rename/truncate.
        if libc.syscall(446, fd, 0) != 0:
            raise RuntimeError(f"Cannot enforce Landlock: errno={ctypes.get_errno()}")
    finally:
        os.close(fd)
    try:
        unexpected = os.open("/proc/self/status", os.O_RDONLY)
    except PermissionError:
        pass
    else:
        os.close(unexpected)
        raise RuntimeError("Landlock self-check failed")

    ctx = seccomp.seccomp_init(0x00050000 | errno.EPERM)  # default ERRNO(EPERM)
    if not ctx:
        raise RuntimeError("Cannot create seccomp filter")
    blocked_probe = seccomp.seccomp_syscall_resolve_name(b"getppid")
    try:
        for name in ALLOW_SYSCALLS:
            nr = seccomp.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and seccomp.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0) != 0:
                raise RuntimeError(f"Cannot allow syscall {name}")
        if seccomp.seccomp_load(ctx) != 0:
            raise RuntimeError("Cannot enforce seccomp")
    finally:
        seccomp.seccomp_release(ctx)
    ctypes.set_errno(0)
    if libc.syscall(blocked_probe) != -1 or ctypes.get_errno() != errno.EPERM:
        raise RuntimeError("Seccomp self-check failed")
    return {"landlock_abi": abi, "filesystem": "deny-all", "seccomp": "allowlist-v1",
            "single_threaded": True, "no_new_privs": True}
