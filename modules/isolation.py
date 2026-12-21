"""Linux worker boundary. Require Landlock ABI 3+ and libseccomp."""
import ctypes as c
import errno
import os
from pathlib import Path
import platform


def check(rc):
    if rc < 0:
        raise OSError(c.get_errno() if rc == -1 else -rc, "Worker isolation failed")
    return rc


def restrict(analysis):
    if platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("Unsupported sandbox architecture")
    libc = c.CDLL(None, use_errno=True)
    sec = c.CDLL("libseccomp.so.2", use_errno=True)
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    # landlock_create_ruleset, landlock_add_rule, landlock_restrict_self
    abi = check(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Landlock ABI 3 required")
    handled = c.c_uint64((1 << 15) - 1)
    rules = check(libc.syscall(444, c.byref(handled), c.sizeof(handled), 0))

    class PathRule(c.Structure):
        _pack_ = 1
        _fields_ = [("access", c.c_uint64), ("fd", c.c_int)]

    def allow(path, mask):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            check(libc.syscall(445, rules, 1, c.byref(PathRule(mask, fd)), 0))
        finally:
            os.close(fd)

    read = (1 << 2) | (1 << 3)
    for path in ["/usr", "/lib", "/lib64", "/etc/fonts", "/var/cache/fontconfig",
                 str(Path(__file__).parent)]:
        if os.path.isdir(path):
            allow(path, read | (0 if analysis else 1))
    for path in ["/etc/ld.so.cache", "/etc/localtime", "/dev/urandom"]:
        if os.path.exists(path):
            allow(path, 1 << 2)
    allow("/dev/null", 6)
    # Only this job's scratch directory is writable.
    if not analysis:
        allow(os.getcwd(), read | sum(1 << i for i in (1, 4, 5, 7, 8, 13, 14)))
    check(libc.syscall(446, rules, 0))
    os.close(rules)

    # Default deny. No sockets, process inspection, signals to other processes,
    # namespace operations or async I/O interfaces.
    sec.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(sec.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("Cannot initialize seccomp")
    calls = """
        read write readv writev pread64 pwrite64 close close_range lseek fcntl
        fstat stat lstat newfstatat statx statfs fstatfs open openat getdents64
        access faccessat faccessat2 readlink readlinkat getcwd chdir
        mkdir mkdirat unlink unlinkat rmdir rename renameat renameat2
        ftruncate truncate flock fsync fdatasync dup dup2 dup3 pipe pipe2
        mmap mremap munmap mprotect madvise brk futex futex_waitv
        clock_gettime clock_getres clock_nanosleep nanosleep gettimeofday time
        getpid getppid gettid getuid geteuid getgid getegid getgroups getrandom
        getrusage getrlimit times sysinfo uname sched_getaffinity sched_yield
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack restart_syscall
        poll ppoll select pselect6 exit exit_group
    """
    if not analysis:  # Tesseract OCR inherits both filters.
        calls += """ execve vfork clone wait4 waitid set_tid_address set_robust_list
                     rseq arch_prctl prlimit64 prctl ioctl """
    for name in calls.split():
        number = sec.seccomp_syscall_resolve_name(name.encode())
        if number >= 0:
            check(sec.seccomp_rule_add(ctx, 0x7fff0000, number, 0))
    check(sec.seccomp_load(ctx))
    sec.seccomp_release(ctx)
