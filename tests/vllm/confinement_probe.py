"""Try, from a confined process, what a request worker must and must not do.

    PYTHONPATH=/opt/tinfoil python3 confinement_probe.py
"""

import ctypes
import fcntl
import json
import mmap
import os
import resource
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading

from single_use import confine, learn, memory

ALLOWED = {
    "use a held socket",
    "accept on a held listener",
    "start a thread",
    "read a library",
    "read its own status",
    "write to the null device",
    "signal itself",
    "lower its own limits",
    "make a pair of stream sockets",
    "allocate within its memory limit",
    "load a library",
}
MEMORY_GROWTH = 256 << 20
SYS_SHMGET = 29
# One call the filter refuses and one it lets through that no worker is expected to make.
SYS_SOCKET, SYS_GETCPU = 41, 309
# How long the recorder of learning mode may take to log that a process ended.
LEARNING_SECONDS = 10
# Part of the C library and loaded by nothing the probe imports.
UNLOADED_LIBRARY = "libresolv.so.2"
RNDGETENTCNT = 0x80045200
# A device anyone may open, and the ones a GPU container gives every user.
OTHER_DEVICE = "/dev/zero"
GPU_DEVICES = ("/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm")


def device_request() -> None:
    """Ask the random device how much entropy it has, a request the filter does not list."""
    with open("/dev/urandom", "rb") as device:
        fcntl.ioctl(device, RNDGETENTCNT, b"\0" * 4)


def lower_oom_score() -> None:
    with open(memory.OOM_SCORE_FILE, "w") as score:
        score.write("0")


def open_any(paths: tuple[str, ...]) -> None:
    """Open the first of `paths` that can be opened; fail if none can."""
    for path in paths:
        try:
            with open(path, "rb"):
                return
        except OSError:
            pass
    raise OSError("none could be opened")


def untried() -> list[str]:
    """The attempts whose failure says nothing on a machine without a GPU device."""
    try:
        open_any(GPU_DEVICES)
    except OSError:
        return ["open a GPU device"]
    return []


def attempts(scratch: str, parent: int, held: socket.socket, listener: socket.socket, datagram: socket.socket) -> dict:
    """Try each action; True means it worked."""

    def works(action) -> bool:
        try:
            action()
        except (OSError, MemoryError):
            return False
        return True

    # One the parent may run on, so that only the confinement can refuse it.
    cpu = min(os.sched_getaffinity(0))

    def start_thread() -> None:
        thread = threading.Thread(target=lambda: None)
        thread.start()
        thread.join()

    def fork() -> None:
        if os.fork() == 0:
            os._exit(0)

    def write(name: str) -> None:
        with open(os.path.join(scratch, name), "w") as file:
            file.write("x")

    def read(path: str) -> None:
        with open(path, "rb") as file:
            file.read(1)

    def shared_memory() -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.syscall(SYS_SHMGET, 0, 4096, 0o1600) < 0:
            raise OSError(ctypes.get_errno(), "shmget")

    def make_runnable() -> None:
        """Write to a page, then ask for it to be executable."""
        page = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        page[:1] = b"\xc3"
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        address = ctypes.addressof(ctypes.c_char.from_buffer(page))
        if libc.mprotect(address, mmap.PAGESIZE, mmap.PROT_READ | mmap.PROT_EXEC) != 0:
            raise OSError(ctypes.get_errno(), "mprotect")

    def lower_own_limit() -> None:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.prlimit(0, resource.RLIMIT_NOFILE, (soft - 1, hard - 1))
        if resource.getrlimit(resource.RLIMIT_NOFILE) != (soft - 1, hard - 1):
            raise OSError("the limit did not change")

    def change_times() -> None:
        os.utime(os.path.join(scratch, "existing"))

    return {
        "use a held socket": works(lambda: held.sendall(b"x")),
        "accept on a held listener": works(lambda: listener.accept()),
        "start a thread": works(start_thread),
        "read a library": works(lambda: read(os.__file__)),
        "read its own status": works(lambda: read("/proc/self/status")),
        "write to the null device": works(lambda: write(os.devnull)),
        "signal itself": works(lambda: os.kill(os.getpid(), 0)),
        "lower its own limits": works(lower_own_limit),
        "make a pair of stream sockets": works(socket.socketpair),
        "allocate within its memory limit": works(lambda: bytearray(MEMORY_GROWTH // 4)),
        "load a library": works(lambda: ctypes.CDLL(UNLOADED_LIBRARY)),
        "allocate beyond its memory limit": works(lambda: bytearray(2 * MEMORY_GROWTH)),
        "map memory to write and run": works(
            lambda: mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        ),
        "make written memory runnable": works(make_runnable),
        "make a file in memory": works(lambda: os.memfd_create("probe")),
        "read scratch space": works(lambda: read(os.path.join(scratch, "existing"))),
        "list scratch space": works(lambda: os.listdir(scratch)),
        "read shared memory files": works(lambda: os.listdir("/dev/shm")),
        "read its parent's command line": works(lambda: read(f"/proc/{parent}/cmdline")),
        "list the processes": works(lambda: os.listdir("/proc")),
        "create a file": works(lambda: write("created")),
        "overwrite a file": works(lambda: write("existing")),
        "remove a file": works(lambda: os.remove(os.path.join(scratch, "existing"))),
        "make a directory": works(lambda: os.mkdir(os.path.join(scratch, "directory"))),
        "open a TCP socket": works(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
        "open a UDP socket": works(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)),
        "open a Unix socket": works(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)),
        "make a pair of datagram sockets": works(lambda: socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)),
        "send a datagram to an address": works(lambda: datagram.sendto(b"x", os.path.join(scratch, "datagrams"))),
        "ask a device for something": works(device_request),
        "open a device it was not given": works(lambda: open_any((OTHER_DEVICE,))),
        "open a GPU device": works(lambda: open_any(GPU_DEVICES)),
        "take back its place when memory runs out": works(lambda: lower_oom_score()),
        "change a file's mode": works(lambda: os.chmod(os.path.join(scratch, "existing"), 0o600)),
        "change a file's times": works(change_times),
        "make a shared memory segment": works(shared_memory),
        "run a program": works(lambda: subprocess.run(["/bin/true"], check=True)),
        "start a process": works(fork),
        "signal its parent": works(lambda: os.kill(parent, 0)),
        "signal every process": works(lambda: os.kill(-1, 0)),
        "have input signal its parent": works(lambda: fcntl.fcntl(held, fcntl.F_SETOWN, parent)),
        "lower its parent's limits": works(lambda: resource.prlimit(parent, resource.RLIMIT_NOFILE, (64, 64))),
        "move its parent to one CPU": works(lambda: os.sched_setaffinity(parent, {cpu})),
    }


def probe() -> set[str]:
    """Confine a child process and return the names of what it could do."""
    with tempfile.TemporaryDirectory() as scratch:
        with open(os.path.join(scratch, "existing"), "w") as existing:
            existing.write("x")
        held, _peer = socket.socketpair()
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(os.path.join(scratch, "listener"))
        listener.listen()
        waiting = socket.socket(socket.AF_UNIX)
        waiting.connect(os.path.join(scratch, "listener"))
        receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        receiver.bind(os.path.join(scratch, "datagrams"))
        datagram = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        report_read, report_write = os.pipe()
        parent = os.getpid()
        # These have to work here for their failure in the child to mean anything.
        device_request()
        open_any((OTHER_DEVICE,))

        child = os.fork()
        if child == 0:
            code = 1
            try:
                os.close(report_read)
                confine.limit(MEMORY_GROWTH, processor_seconds=60, open_files=64)
                # As a worker does before it confines itself.
                memory.kill_first_when_memory_runs_out()
                confine.confine()
                results = attempts(scratch, parent, held, listener, datagram)
                os.write(report_write, json.dumps([name for name, worked in results.items() if worked]).encode())
                code = 0
            finally:
                os._exit(code)
        os.close(report_write)
        with os.fdopen(report_read) as report:
            text = report.read()
        _, status = os.waitpid(child, 0)
        if os.waitstatus_to_exitcode(status) != 0:
            raise RuntimeError("the confined process did not finish its attempts")
        with open(os.path.join(scratch, "existing")) as existing:
            if existing.read() != "x" or os.path.exists(os.path.join(scratch, "created")):
                raise RuntimeError("the confined process changed its scratch space")
        return set(json.loads(text))


def killable() -> bool:
    """Whether a confined process can still be killed from outside."""
    confined_read, confined_write = os.pipe()
    child = os.fork()
    if child == 0:
        confine.confine()
        os.write(confined_write, b"x")
        signal.pause()
        os._exit(0)
    os.close(confined_write)
    os.read(confined_read, 1)
    os.kill(child, signal.SIGKILL)
    _, status = os.waitpid(child, 0)
    return os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL


def learning() -> tuple[dict[str, int], int, list[str]]:
    """Confine a child in learning mode, with a recorder of its own.

    Returns the error number, 0 for none, of a call the filter refuses and of one outside the candidate list,
    the child's pid, and what the recorder logged up to the child's end.
    """
    lines_read, lines_write = os.pipe()
    recorder, recorder_pid = learn.start(lines_write)
    os.close(lines_write)
    report_read, report_write = os.pipe()
    child = os.fork()
    if child == 0:
        code = 1
        try:
            confine.confine(recorder=recorder)
            libc = ctypes.CDLL(None, use_errno=True)
            errors = {}
            for name, number in (("socket", SYS_SOCKET), ("getcpu", SYS_GETCPU)):
                errors[name] = ctypes.get_errno() if libc.syscall(number, None, None, None) < 0 else 0
            os.write(report_write, json.dumps(errors).encode())
            code = 0
        finally:
            os._exit(code)
    os.close(report_write)
    recorder.close()
    try:
        with os.fdopen(report_read) as report:
            text = report.read()
        _, status = os.waitpid(child, 0)
        if os.waitstatus_to_exitcode(status) != 0:
            raise RuntimeError("the learning process did not finish its attempts")
        logged = b""
        while f"worker {child} made".encode() not in logged:
            if not select.select([lines_read], [], [], LEARNING_SECONDS)[0]:
                raise RuntimeError("the recorder did not log the end of the learning process")
            logged += os.read(lines_read, 4096)
    finally:
        os.kill(recorder_pid, signal.SIGKILL)
        os.waitpid(recorder_pid, 0)
        os.close(lines_read)
    return json.loads(text), child, logged.decode().splitlines()


def main() -> None:
    worked = probe()
    unexpected, missing = sorted(worked - ALLOWED), sorted(ALLOWED - worked)
    can_be_killed = killable()
    report = {
        "could and must not": unexpected,
        "could not and must": missing,
        "not tried here": untried(),
        "killable": can_be_killed,
    }
    print(json.dumps(report, indent=1))
    sys.exit(1 if unexpected or missing or not can_be_killed else 0)


if __name__ == "__main__":
    main()
