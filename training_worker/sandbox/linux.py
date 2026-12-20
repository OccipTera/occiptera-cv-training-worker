"""The Linux sandbox of an external runner: resource limits, Landlock and a seccomp filter, through ``ctypes``.

Standard library only and no import from the rest of the worker: the launcher (``launch.py``) loads this file by path
and applies it inside the process that is about to ``execve`` the runner. Every function either applies its
restriction or raises :class:`SandboxError`; nothing here falls back to a weaker setting.

Minimum Landlock ABI is 3 (kernel 6.2, truncation covered). From ABI 4 TCP bind and connect are handled with no rule
(all denied); from ABI 5 device ioctls are handled and granted only on the policy's ``devices``; from ABI 6 abstract unix
sockets and signals are scoped to the sandbox. The seccomp filter blocks every non-unix socket on any kernel.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys

MIN_LANDLOCK_ABI = 3

SYS_LANDLOCK_CREATE_RULESET = 444  # the same number on every architecture
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_REFER = 1 << 13  # ABI 2
FS_TRUNCATE = 1 << 14  # ABI 3
FS_IOCTL_DEV = 1 << 15  # ABI 5
NET_BIND_TCP = 1 << 0  # ABI 4
NET_CONNECT_TCP = 1 << 1
SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0  # ABI 6
SCOPE_SIGNAL = 1 << 1

READ = FS_READ_FILE | FS_READ_DIR
READ_EXEC = READ | FS_EXECUTE
READ_WRITE = (
    READ | FS_WRITE_FILE | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_DIR | FS_MAKE_REG | FS_MAKE_SOCK | FS_MAKE_FIFO
    | FS_TRUNCATE  # no MAKE_SYM and no REFER: no symlink, and no hard link or rename from one folder to another (/dev/shm to model-out)
)
# What a rule on a file (not a folder) may carry: the kernel refuses a folder-only right on a file.
FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV

# Resource limits (decision 5). No RLIMIT_NPROC (it counts the worker's own uid) and no RLIMIT_AS (CUDA maps far more than it uses).
RLIMIT_NOFILE_VALUE = 8192
RLIMIT_FSIZE_VALUE = 32 * 1024**3

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000
AF_UNIX = 1
SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
EPERM = 1
ENOSYS = 38

NR_SOCKET = 41
NR_CLONE = 56
NR_SOCKETPAIR = 53
NR_CLONE3 = 435
NR_IO_URING = (425, 426, 427)  # setup, enter, register
# ptrace, process_vm_readv, process_vm_writev, bpf, perf_event_open, userfaultfd, keyctl, add_key, request_key, unshare, setns,
# mount, umount2, pivot_root, chroot
# Also refused: setsid and setpgid, so the runner and everything it starts stay in one process group that the worker can kill whole;
# the other mount-family calls and the file-handle calls (all need privilege or a user namespace today; defence in depth).
EPERM_SYSCALLS = (
    101, 310, 311, 321, 298, 323, 250, 248, 249, 272, 308, 165, 166, 155, 161,
    112, 109,  # setsid, setpgid
    # Landlock does not mediate these: chmod, fchmodat, fchmodat2, chown, lchown, fchownat, setxattr, lsetxattr, removexattr,
    # lremovexattr by path, and by descriptor
    90, 268, 452, 92, 94, 260, 188, 189, 197, 198,
    91, 93, 190, 199,  # and the descriptor variants (fchmod, fchown, fsetxattr, fremovexattr): they could change the cached weights
    304, 303,  # open_by_handle_at, name_to_handle_at
    430, 431, 432, 433, 428, 429, 442,  # fsopen, fsconfig, fsmount, fspick, open_tree, move_mount, mount_setattr
)
CLONE_NEW_MASK = (
    0x00020000  # CLONE_NEWNS
    | 0x02000000  # CLONE_NEWCGROUP
    | 0x04000000  # CLONE_NEWUTS
    | 0x08000000  # CLONE_NEWIPC
    | 0x10000000  # CLONE_NEWUSER
    | 0x20000000  # CLONE_NEWPID
    | 0x40000000  # CLONE_NEWNET
    | 0x00000080  # CLONE_NEWTIME
)


class SandboxError(Exception):
    """The sandbox could not be applied; the runner must not start."""


_libc = None


def _lib():
    global _libc
    if _libc is None:
        if not sys.platform.startswith("linux"):
            raise SandboxError("not a Linux host")
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.syscall.restype = ctypes.c_long
        _libc.prctl.restype = ctypes.c_int
    return _libc


def _errno_text() -> str:
    number = ctypes.get_errno()
    return os.strerror(number) if number else "unknown error"


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64), ("scoped", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def landlock_abi() -> int:
    """The Landlock ABI version the running kernel offers; 0 when Landlock is unavailable (disabled, too old, blocked)."""
    libc = _lib()
    result = libc.syscall(
        ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET), None, ctypes.c_size_t(0), ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION)
    )
    return int(result) if result > 0 else 0


def unavailable_reason() -> str | None:
    """Why this host cannot sandbox a runner, or None when it can. Applies nothing."""
    if not sys.platform.startswith("linux"):
        return "not a Linux host"
    if platform.machine() not in ("x86_64", "AMD64"):
        return "only x86_64 is supported"
    abi = landlock_abi()
    if abi < MIN_LANDLOCK_ABI:
        return f"Landlock ABI {abi} is below the required {MIN_LANDLOCK_ABI}"
    return None


def _handled_fs(abi: int) -> int:
    mask = (1 << 13) - 1  # ABI 1: EXECUTE .. MAKE_SYM
    if abi >= 2:
        mask |= FS_REFER
    if abi >= 3:
        mask |= FS_TRUNCATE
    if abi >= 5:
        mask |= FS_IOCTL_DEV
    return mask


def apply_rlimits() -> None:
    import resource  # POSIX only

    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        for kind, wanted in ((resource.RLIMIT_NOFILE, RLIMIT_NOFILE_VALUE), (resource.RLIMIT_FSIZE, RLIMIT_FSIZE_VALUE)):
            _, hard = resource.getrlimit(kind)
            value = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
            resource.setrlimit(kind, (value, value))
    except (OSError, ValueError) as exc:
        raise SandboxError(f"resource limits: {exc}") from exc


def set_no_new_privs() -> None:
    if _lib().prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise SandboxError(f"no_new_privs: {_errno_text()}")


def apply_landlock(read_exec=(), read=(), read_write=(), devices=()) -> tuple[int, str]:
    """Restrict this process to the given paths. Returns (abi, net) where net names the network layers in force.

    A path that does not exist is skipped (it grants nothing, which is the safe direction); everything else that goes
    wrong raises, so the runner never starts without the restriction.
    """
    libc = _lib()
    abi = landlock_abi()
    if abi < MIN_LANDLOCK_ABI:
        raise SandboxError(f"Landlock ABI {abi} is below the required {MIN_LANDLOCK_ABI}")
    handled_fs = _handled_fs(abi)
    attr = _RulesetAttr(handled_fs, NET_BIND_TCP | NET_CONNECT_TCP if abi >= 4 else 0,
                        (SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL) if abi >= 6 else 0)
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8
    ruleset = libc.syscall(ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET), ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        raise SandboxError(f"create ruleset: {_errno_text()}")
    try:
        grants = (
            [(path, READ_EXEC) for path in read_exec]
            + [(path, READ) for path in read]
            + [(path, READ_WRITE) for path in read_write]
            + [(path, READ_WRITE | FS_IOCTL_DEV) for path in devices]
        )
        for path, access in grants:
            _add_path_rule(libc, ruleset, str(path), access & handled_fs)
        if libc.syscall(ctypes.c_long(SYS_LANDLOCK_RESTRICT_SELF), ctypes.c_int(ruleset), ctypes.c_uint32(0)) != 0:
            raise SandboxError(f"restrict self: {_errno_text()}")
    finally:
        os.close(ruleset)
    return abi, "seccomp+landlock" if abi >= 4 else "seccomp"


def _add_path_rule(libc, ruleset: int, path: str, access: int) -> None:
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SandboxError(f"open a granted path: {exc.strerror}") from exc
    try:
        if not os.path.isdir(f"/proc/self/fd/{fd}"):
            access &= FILE_RIGHTS
        if access == 0:
            return
        rule = _PathBeneathAttr(access, fd)
        if libc.syscall(ctypes.c_long(SYS_LANDLOCK_ADD_RULE), ctypes.c_int(ruleset), ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                        ctypes.byref(rule), ctypes.c_uint32(0)) != 0:
            raise SandboxError(f"add a rule: {_errno_text()}")
    finally:
        os.close(fd)


def build_seccomp_program() -> list[tuple[int, int, int, int]]:
    """The classic-BPF program of decision 4 as (code, jt, jf, k) rows. A pure function, so a test can read it."""
    ld, jeq, jset, ret = 0x20, 0x15, 0x45, 0x06
    rows: list = []  # ("label", name) | ("ins", code, k, true_label, false_label)

    def load(offset: int) -> None:
        rows.append(("ins", ld, offset, None, None))

    def jump(code: int, k: int, true_label: str | None, false_label: str | None = None) -> None:
        rows.append(("ins", code, k, true_label, false_label))

    def label(name: str) -> None:
        rows.append(("label", name))

    load(4)  # architecture
    jump(jeq, AUDIT_ARCH_X86_64, None, "kill")
    load(0)  # system call number
    jump(jset, X32_SYSCALL_BIT, "kill")
    for number in (NR_SOCKET, NR_SOCKETPAIR):
        jump(jeq, number, "socket")
    for number in NR_IO_URING:
        jump(jeq, number, "enosys")
    jump(jeq, NR_CLONE3, "enosys")
    jump(jeq, NR_CLONE, "clone")
    for number in EPERM_SYSCALLS:
        jump(jeq, number, "eperm")
    rows.append(("ins", ret, SECCOMP_RET_ALLOW, None, None))
    label("socket")
    load(16)  # low word of the first argument: the address family
    jump(jeq, AF_UNIX, "allow", "eperm")
    label("clone")
    load(16)  # the flags
    jump(jset, CLONE_NEW_MASK, "eperm", "allow")
    label("eperm")
    rows.append(("ins", ret, SECCOMP_RET_ERRNO | EPERM, None, None))
    label("enosys")
    rows.append(("ins", ret, SECCOMP_RET_ERRNO | ENOSYS, None, None))
    label("allow")
    rows.append(("ins", ret, SECCOMP_RET_ALLOW, None, None))
    label("kill")
    rows.append(("ins", ret, SECCOMP_RET_KILL_PROCESS, None, None))

    positions: dict[str, int] = {}
    count = 0
    for row in rows:
        if row[0] == "label":
            positions[row[1]] = count
        else:
            count += 1
    program = []
    index = 0
    for row in rows:
        if row[0] == "label":
            continue
        _, code, k, true_label, false_label = row
        jt = positions[true_label] - index - 1 if true_label else 0
        jf = positions[false_label] - index - 1 if false_label else 0
        if not (0 <= jt <= 255 and 0 <= jf <= 255):
            raise SandboxError("the seccomp program is too long for its jumps")
        program.append((code, jt, jf, k))
        index += 1
    return program


def apply_seccomp() -> None:
    program = build_seccomp_program()
    filters = (_SockFilter * len(program))(*(_SockFilter(*row) for row in program))
    fprog = _SockFprog(len(program), filters)
    if _lib().prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) != 0:
        raise SandboxError(f"seccomp: {_errno_text()}")


def apply(policy: dict) -> dict:
    """Apply every restriction, in the order of decision 2, and return {"abi": n, "net": ...}. Raises :class:`SandboxError`."""
    reason = unavailable_reason()
    if reason:
        raise SandboxError(reason)
    apply_rlimits()
    set_no_new_privs()
    abi, net = apply_landlock(
        read_exec=policy.get("read_exec", ()), read=policy.get("read", ()),
        read_write=policy.get("read_write", ()), devices=policy.get("devices", ()),
    )
    apply_seccomp()
    return {"abi": abi, "net": net}
