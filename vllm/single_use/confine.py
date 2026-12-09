"""Kernel confinement for a single-use request worker."""

import ctypes
import errno
import os
import platform
import resource
import socket
import struct

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long
_libc.prctl.restype = ctypes.c_int
_libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4

PR_SET_PDEATHSIG = 1
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SYS_SECCOMP = 317
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_NEW_LISTENER = 1 << 3  # Linux 5.0
PR_SET_MDWE = 65  # Linux 6.3
PR_MDWE_REFUSE_EXEC_GAIN = 1
SECCOMP_MODE_FILTER = 2

SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
# Device ioctls are only refused from this Landlock version on.
MINIMUM_LANDLOCK_ABI = 5

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13
FS_TRUNCATE = 1 << 14
FS_IOCTL_DEV = 1 << 15
NET_BIND_TCP = 1 << 0  # Landlock ABI 4
NET_CONNECT_TCP = 1 << 1
SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0  # Landlock ABI 6
SCOPE_SIGNAL = 1 << 1
WRITABLE_FILES = ("/dev/null",)
# What every worker may read: programs and libraries, the system's settings,
# and the few kernel files that describe the machine and the worker itself.
READABLE_PATHS = (
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/opt",
    "/etc",
    "/sys/devices/system/cpu",
    "/proc/self",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/stat",
    "/dev/null",
    "/dev/urandom",
    "/dev/random",
)

AUDIT_ARCH_X86_64 = 0xC000003E
SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_USER_NOTIF = 0x7FC00000  # Linux 5.0
SECCOMP_RET_ALLOW = 0x7FFF0000
X32_SYSCALL_BIT = 0x40000000
CLONE_THREAD = 0x00010000
SYS_CLONE, SYS_FORK, SYS_VFORK, SYS_CLONE3 = 56, 57, 58, 435
# x86-64 system calls a worker loses outright.
DENIED_SYSCALLS = {
    "shmget": 29,
    "shmat": 30,
    "shmctl": 31,
    "socket": 41,
    "connect": 42,
    "bind": 49,
    "listen": 50,
    "execve": 59,
    "chmod": 90,
    "fchmod": 91,
    "chown": 92,
    "fchown": 93,
    "lchown": 94,
    "utime": 132,
    "semget": 64,
    "semop": 65,
    "semctl": 66,
    "msgget": 68,
    "msgsnd": 69,
    "msgrcv": 70,
    "msgctl": 71,
    "ptrace": 101,
    "personality": 135,
    "setpriority": 141,
    "chroot": 161,
    "mount": 165,
    "setxattr": 188,
    "lsetxattr": 189,
    "fsetxattr": 190,
    "removexattr": 197,
    "lremovexattr": 198,
    "fremovexattr": 199,
    "tkill": 200,
    "semtimedop": 220,
    "mq_open": 240,
    "mq_unlink": 241,
    "mq_timedsend": 242,
    "mq_timedreceive": 243,
    "mq_notify": 244,
    "mq_getsetattr": 245,
    "utimes": 235,
    "add_key": 248,
    "request_key": 249,
    "keyctl": 250,
    "ioprio_set": 251,
    "migrate_pages": 256,
    "fchownat": 260,
    "futimesat": 261,
    "fchmodat": 268,
    "unshare": 272,
    "move_pages": 279,
    "utimensat": 280,
    "perf_event_open": 298,
    "name_to_handle_at": 303,
    "open_by_handle_at": 304,
    "setns": 308,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "kcmp": 312,
    "memfd_create": 319,
    "bpf": 321,
    "execveat": 322,
    "userfaultfd": 323,
    "pidfd_send_signal": 424,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
    "pidfd_open": 434,
    "pidfd_getfd": 438,
    "process_madvise": 440,
    "memfd_secret": 447,
    "fchmodat2": 452,
}
# System calls that signal a process named by their first argument. A worker
# keeps them for itself only. Zero is refused too: it names a whole group.
SIGNAL_SYSCALLS = {"kill": 62, "rt_sigqueueinfo": 129, "tgkill": 234, "rt_tgsigqueueinfo": 297}
# System calls that change a process named by their first argument, where
# zero means the caller. A worker keeps them for itself only.
OWN_PROCESS_SYSCALLS = {
    "sched_setparam": 142,
    "sched_setscheduler": 144,
    "sched_setaffinity": 203,
    "prlimit64": 302,
    "sched_setattr": 314,
}
SYS_IOCTL, SYS_SENDTO, SYS_SOCKETPAIR, SYS_FCNTL = 16, 44, 53, 72
# Commands that make the kernel signal a chosen process when a descriptor has input.
DENIED_FCNTL_COMMANDS = {"F_SETOWN": 8, "F_SETSIG": 10, "F_SETOWN_EX": 15}
# The only ioctl requests a worker keeps: what the interpreter and the event
# loop ask of sockets, pipes and a terminal.
ALLOWED_IOCTL_REQUESTS = {
    "TCGETS": 0x5401,
    "FIONREAD": 0x541B,
    "FIONBIO": 0x5421,
    "FIONCLEX": 0x5450,
    "FIOCLEX": 0x5451,
}
# The one prctl a worker was seen to make: the name Python 3.14 gives each thread it starts.
# In learning mode it counts as a candidate, and the recorder is asked about prctl's other options.
SYS_PRCTL, PR_SET_NAME = 157, 15
# x86-64 system calls a filter that refuses by default would let through whatever their
# arguments, to be measured: in learning mode a recorder is asked about every other call no rule decides.
CANDIDATE_SYSCALLS = {
    # held descriptors
    "read": 0, "write": 1, "close": 3, "readv": 19, "writev": 20, "dup": 32, "accept": 43, "recvfrom": 45,
    "sendmsg": 46, "recvmsg": 47, "shutdown": 48, "getsockname": 51, "getpeername": 52, "setsockopt": 54,
    "getsockopt": 55, "accept4": 288, "dup3": 292,
    # event loop
    "poll": 7, "select": 23, "epoll_wait": 232, "epoll_ctl": 233, "pselect6": 270, "ppoll": 271, "epoll_pwait": 281,
    "eventfd2": 290, "epoll_create1": 291, "pipe2": 293,
    # memory
    "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12, "mremap": 25, "madvise": 28,
    # threads
    "rt_sigaction": 13, "rt_sigprocmask": 14, "rt_sigreturn": 15, "sched_yield": 24, "exit": 60, "sigaltstack": 131,
    "gettid": 186, "futex": 202, "sched_getaffinity": 204, "set_tid_address": 218, "restart_syscall": 219,
    "exit_group": 231, "set_robust_list": 273, "rseq": 334,
    # files, to read
    "open": 2, "stat": 4, "fstat": 5, "lstat": 6, "lseek": 8, "pread64": 17, "access": 21, "getcwd": 79,
    "readlink": 89, "getdents64": 217, "openat": 257, "newfstatat": 262, "readlinkat": 267, "faccessat": 269,
    "statx": 332, "faccessat2": 439,
    # time and identity
    "nanosleep": 35, "getpid": 39, "uname": 63, "gettimeofday": 96, "getrlimit": 97, "getrusage": 98, "sysinfo": 99,
    "getuid": 102, "getgid": 104, "geteuid": 107, "getegid": 108, "getppid": 110, "time": 201, "clock_gettime": 228,
    "clock_getres": 229, "clock_nanosleep": 230, "getrandom": 318,
}  # fmt: skip
SOCKET_TYPE_MASK = 0xF
SOCK_STREAM = 1
# The field of /proc/<pid>/statm that counts data and stack pages.
STATM_DATA_FIELD = 5

_BPF_LOAD_WORD, _BPF_JUMP_EQUAL, _BPF_JUMP_AT_LEAST, _BPF_JUMP_IF_SET, _BPF_RETURN = 0x20, 0x15, 0x35, 0x45, 0x06
_BPF_AND = 0x54
_BPF_JUMP = 0x05
_SECCOMP_ARCHITECTURE, _SECCOMP_NUMBER, _SECCOMP_FIRST_ARGUMENT, _SECCOMP_SECOND_ARGUMENT = 4, 0, 16, 24
# The two halves of the fifth argument, which is a pointer.
_SECCOMP_FIFTH_ARGUMENT = (48, 52)


class ConfinementError(RuntimeError):
    pass


def _check(result: int, what: str) -> int:
    if result < 0:
        code = ctypes.get_errno()
        raise ConfinementError(f"{what}: {errno.errorcode.get(code, code)}")
    return result


def die_with_parent(signal_number: int, parent: int) -> None:
    """Have the kernel send this process `signal_number` when `parent`, the process that forked it, ends."""
    _check(_libc.prctl(PR_SET_PDEATHSIG, signal_number, 0, 0, 0), "prctl(PR_SET_PDEATHSIG)")
    if os.getppid() != parent:
        os.kill(os.getpid(), signal_number)


def landlock_abi() -> int:
    """Landlock ABI version of the running kernel, 0 if unavailable."""
    version = _libc.syscall(SYS_LANDLOCK_CREATE_RULESET, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    return max(version, 0)


def _add_rule(ruleset: int, path: str, access: int) -> None:
    try:
        target = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except FileNotFoundError:
        return
    try:
        if not os.path.isdir(path):
            access &= ~FS_READ_DIR
        # struct landlock_path_beneath_attr is packed: u64 allowed_access, s32 parent_fd.
        rule = struct.pack("=Qi", access, target)
        _check(
            _libc.syscall(SYS_LANDLOCK_ADD_RULE, ruleset, LANDLOCK_RULE_PATH_BENEATH, rule, 0),
            f"landlock_add_rule {path}",
        )
    finally:
        os.close(target)


def _apply_landlock(readable: tuple[str, ...]) -> int:
    abi = landlock_abi()
    if abi < MINIMUM_LANDLOCK_ABI:
        raise ConfinementError(f"Landlock ABI {abi} is older than {MINIMUM_LANDLOCK_ABI}")
    handled_fs = (
        FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_READ_DIR | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_CHAR
        | FS_MAKE_DIR | FS_MAKE_REG | FS_MAKE_SOCK | FS_MAKE_FIFO | FS_MAKE_BLOCK | FS_MAKE_SYM | FS_REFER
        | FS_TRUNCATE | FS_IOCTL_DEV
    )  # fmt: skip
    handled_net = NET_BIND_TCP | NET_CONNECT_TCP
    scoped = SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL if abi >= 6 else 0
    # struct landlock_ruleset_attr grew with the ABI; pass only what the kernel knows.
    attribute = struct.pack("QQQ", handled_fs, handled_net, scoped)[: 16 if abi < 6 else 24]
    ruleset = _check(
        _libc.syscall(SYS_LANDLOCK_CREATE_RULESET, attribute, len(attribute), 0), "landlock_create_ruleset"
    )
    try:
        for path in (*READABLE_PATHS, *readable):
            _add_rule(ruleset, path, FS_READ_FILE | FS_READ_DIR)
        for path in WRITABLE_FILES:
            _add_rule(ruleset, path, FS_READ_FILE | FS_WRITE_FILE)
        _check(_libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset, 0), "landlock_restrict_self")
    finally:
        os.close(ruleset)
    return abi


def _filter_program(own_pid: int, learn: bool = False) -> list[tuple]:
    """The filter as (code, value, label if true, label if false) steps. A missing label means the next step."""
    program: list[tuple] = [
        (_BPF_LOAD_WORD, _SECCOMP_ARCHITECTURE, None, None),
        (_BPF_JUMP_EQUAL, AUDIT_ARCH_X86_64, "known_architecture", None),
        (_BPF_RETURN, SECCOMP_RET_KILL_PROCESS, None, None),
        ("label", "known_architecture"),
        (_BPF_LOAD_WORD, _SECCOMP_NUMBER, None, None),
        (_BPF_JUMP_AT_LEAST, X32_SYSCALL_BIT, "refuse", None),
        # Answered "not implemented": the C library falls back to clone, whose flags the filter reads.
        (_BPF_JUMP_EQUAL, SYS_CLONE3, "not_implemented", None),
        (_BPF_JUMP_EQUAL, SYS_FORK, "refuse", None),
        (_BPF_JUMP_EQUAL, SYS_VFORK, "refuse", None),
        (_BPF_JUMP_EQUAL, SYS_CLONE, None, "not_clone"),
        (_BPF_LOAD_WORD, _SECCOMP_FIRST_ARGUMENT, None, None),
        (_BPF_JUMP_IF_SET, CLONE_THREAD, "allow", "refuse"),
        ("label", "not_clone"),
    ]
    for number in sorted(SIGNAL_SYSCALLS.values()):
        program.append((_BPF_JUMP_EQUAL, number, "signal", None))
    for number in sorted(OWN_PROCESS_SYSCALLS.values()):
        program.append((_BPF_JUMP_EQUAL, number, "own_process", None))
    program.append((_BPF_JUMP_EQUAL, SYS_FCNTL, "fcntl", None))
    program.append((_BPF_JUMP_EQUAL, SYS_IOCTL, "ioctl", None))
    program.append((_BPF_JUMP_EQUAL, SYS_SOCKETPAIR, "socketpair", None))
    program.append((_BPF_JUMP_EQUAL, SYS_SENDTO, "sendto", None))
    for number in sorted(DENIED_SYSCALLS.values()):
        program.append((_BPF_JUMP_EQUAL, number, "refuse", None))
    program += [
        (_BPF_JUMP, None, "learn", None) if learn else (_BPF_RETURN, SECCOMP_RET_ALLOW, None, None),
        ("label", "fcntl"),
        (_BPF_LOAD_WORD, _SECCOMP_SECOND_ARGUMENT, None, None),
        *((_BPF_JUMP_EQUAL, command, "refuse", None) for command in sorted(DENIED_FCNTL_COMMANDS.values())),
        (_BPF_RETURN, SECCOMP_RET_ALLOW, None, None),
        ("label", "ioctl"),
        (_BPF_LOAD_WORD, _SECCOMP_SECOND_ARGUMENT, None, None),
        *((_BPF_JUMP_EQUAL, request, "allow", None) for request in sorted(ALLOWED_IOCTL_REQUESTS.values())),
        (_BPF_RETURN, SECCOMP_RET_ERRNO | errno.EPERM, None, None),
        # A pair of stream sockets only: a datagram socket can be sent to an address.
        ("label", "socketpair"),
        (_BPF_LOAD_WORD, _SECCOMP_SECOND_ARGUMENT, None, None),
        (_BPF_AND, SOCKET_TYPE_MASK, None, None),
        (_BPF_JUMP_EQUAL, SOCK_STREAM, "allow", "refuse"),
        # Sending is for the sockets the worker holds, to whoever they are
        # connected to: no destination address.
        ("label", "sendto"),
        (_BPF_LOAD_WORD, _SECCOMP_FIFTH_ARGUMENT[0], None, None),
        (_BPF_JUMP_EQUAL, 0, None, "refuse"),
        (_BPF_LOAD_WORD, _SECCOMP_FIFTH_ARGUMENT[1], None, None),
        (_BPF_JUMP_EQUAL, 0, "allow", "refuse"),
        ("label", "own_process"),
        (_BPF_LOAD_WORD, _SECCOMP_FIRST_ARGUMENT, None, None),
        (_BPF_JUMP_EQUAL, 0, "allow", None),
        ("label", "signal"),
        (_BPF_LOAD_WORD, _SECCOMP_FIRST_ARGUMENT, None, None),
        (_BPF_JUMP_EQUAL, own_pid, "allow", "refuse"),
        ("label", "allow"),
        (_BPF_RETURN, SECCOMP_RET_ALLOW, None, None),
        ("label", "refuse"),
        (_BPF_RETURN, SECCOMP_RET_ERRNO | errno.EPERM, None, None),
        ("label", "not_implemented"),
        (_BPF_RETURN, SECCOMP_RET_ERRNO | errno.ENOSYS, None, None),
    ]
    if learn:
        program.append(("label", "learn"))
        for number in sorted(CANDIDATE_SYSCALLS.values()):
            program.append((_BPF_JUMP_EQUAL, number, "candidate", None))
        program += [
            (_BPF_JUMP_EQUAL, SYS_PRCTL, None, "ask"),
            (_BPF_LOAD_WORD, _SECCOMP_FIRST_ARGUMENT, None, None),
            (_BPF_JUMP_EQUAL, PR_SET_NAME, "candidate", None),
            ("label", "ask"),
            (_BPF_RETURN, SECCOMP_RET_USER_NOTIF, None, None),
            ("label", "candidate"),
            (_BPF_RETURN, SECCOMP_RET_ALLOW, None, None),
        ]
    return program


def _assemble(program: list[tuple]) -> bytes:
    labels, position = {}, 0
    for step in program:
        if step[0] == "label":
            labels[step[1]] = position
        else:
            position += 1
    encoded, position = [], 0
    for step in program:
        if step[0] == "label":
            continue
        code, value, if_true, if_false = step
        offset_true = labels[if_true] - position - 1 if if_true else 0
        offset_false = labels[if_false] - position - 1 if if_false else 0
        if code == _BPF_JUMP:  # unconditional: the distance is its value
            value, offset_true = offset_true, 0
        encoded.append(struct.pack("HBBI", code, offset_true, offset_false, value))
        position += 1
    return b"".join(encoded)


def _apply_seccomp(recorder: socket.socket | None = None) -> None:
    if platform.machine() != "x86_64":
        raise ConfinementError("the system call filter is written for x86-64")
    encoded = _assemble(_filter_program(os.getpid(), learn=recorder is not None))
    instructions = ctypes.create_string_buffer(encoded)
    # struct sock_fprog { unsigned short len; struct sock_filter *filter; }
    filter_program = ctypes.create_string_buffer(
        struct.pack("HxxxxxxP", len(encoded) // 8, ctypes.addressof(instructions))
    )
    if recorder is None:
        _check(
            _libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(filter_program), 0, 0),
            "prctl(PR_SET_SECCOMP)",
        )
        return
    handed = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, bytearray(4))]
    named = [struct.pack("I", os.getpid())]
    listener = _check(
        _libc.syscall(SYS_SECCOMP, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_NEW_LISTENER, filter_program),
        "seccomp(SECCOMP_FILTER_FLAG_NEW_LISTENER)",
    )
    # Until the recorder holds the listener nobody answers for a call outside the candidate list:
    # the hand-over makes candidate calls only (sendmsg, close), or the worker would wait forever.
    struct.pack_into("i", handed[0][2], 0, listener)
    recorder.sendmsg(named, handed)
    os.close(listener)
    recorder.close()


def close_other_descriptors(keep: set[int]) -> None:
    """Close every descriptor the process inherited but does not need."""
    for name in os.listdir("/proc/self/fd"):
        descriptor = int(name)
        if descriptor not in keep:
            try:
                os.close(descriptor)
            except OSError:
                pass  # the descriptor that listed the directory


def limit(memory_growth: int, processor_seconds: int, open_files: int) -> None:
    """Bound what the process may use from here on. The memory bound is on growth of its data and stacks."""
    with open("/proc/self/statm") as statm:
        data_pages = int(statm.read().split()[STATM_DATA_FIELD])
    data = data_pages * resource.getpagesize() + memory_growth
    for name, value in (
        (resource.RLIMIT_DATA, data),
        (resource.RLIMIT_CPU, processor_seconds),
        (resource.RLIMIT_NOFILE, open_files),
        (resource.RLIMIT_CORE, 0),
    ):
        _, hard = resource.getrlimit(name)
        value = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(name, (value, value))


def _refuse_new_code() -> None:
    """Memory that is or was writable cannot become executable from here on."""
    _check(_libc.prctl(PR_SET_MDWE, PR_MDWE_REFUSE_EXEC_GAIN, 0, 0, 0), "prctl(PR_SET_MDWE)")


def lacking(readable: tuple[str, ...] = ()) -> list[str]:
    """What this kernel lacks of what `confine` needs, found by trying each step in a child process."""
    report_read, report_write = os.pipe()
    child = os.fork()
    if child == 0:
        code = 1
        try:
            os.close(report_read)
            steps = (
                ("the rule that no writable memory becomes code (Linux 6.3)", _refuse_new_code),
                (
                    f"Landlock version {MINIMUM_LANDLOCK_ABI} (it has version {landlock_abi()})",
                    lambda: _apply_landlock(readable),
                ),
                ("the system call filter", _apply_seccomp),
            )
            missing = []
            _check(_libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)")
            for name, step in steps:
                try:
                    step()
                except (ConfinementError, OSError):
                    missing.append(name)
            os.write(report_write, "\n".join(missing).encode())
            code = 0
        finally:
            os._exit(code)
    os.close(report_write)
    with os.fdopen(report_read) as report:
        missing = report.read().splitlines()
    _, status = os.waitpid(child, 0)
    if os.waitstatus_to_exitcode(status) != 0:
        return ["a process that survives being confined"]
    return missing


def confine(readable: tuple[str, ...] = (), recorder: socket.socket | None = None) -> int:
    """Confine the calling process for good and return the Landlock ABI used. `readable` adds readable paths.

    With `recorder`, the socket of learning mode's recorder (see learn.py), the system calls no rule decides
    and CANDIDATE_SYSCALLS does not list wait for the recorder, which lets them through and counts them.
    """
    _check(_libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)")
    _refuse_new_code()
    abi = _apply_landlock(readable)
    _apply_seccomp(recorder)
    return abi
