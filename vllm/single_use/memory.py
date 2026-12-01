"""Keep the memory that request workers hold together under a budget."""

import ctypes
import os
import signal
import time
from pathlib import Path

PROC = Path("/proc")
CONTROL_GROUP = Path("/sys/fs/cgroup")
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
HUGE_PAGE_BYTES = 2 << 20
MADV_COLLAPSE = 25  # Linux 6.1
# The share of what the container can still use that workers may hold, when
# no budget is given.
WORKERS_SHARE = 0.5
# A budget below this would not even cover the workers that wait.
MINIMUM_BUDGET_BYTES = 1 << 30
# Where the kernel takes a process's place among those it kills first when
# memory runs out, and the place that means first.
OOM_SCORE_FILE = "/proc/self/oom_score_adj"
OOM_SCORE_FIRST = 1000
UNLIMITED = "max"
_STAT_PARENT, _STAT_MINOR_FAULTS = 1, 7  # fields after the command name
_STATM_RESIDENT, _STATM_SHARED = 1, 2


def kill_first_when_memory_runs_out() -> bool:
    """Make the calling process the kernel's first choice when memory runs out. Reports whether it worked."""
    try:
        with open(OOM_SCORE_FILE, "w") as score:
            score.write(str(OOM_SCORE_FIRST))
    except OSError:
        return False
    return True


def _number(path: Path) -> int | None:
    """A file holding one number, or None if it is absent or says there is no limit."""
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _file_cache_bytes(control_group: Path) -> int:
    """The container's cache of files on disk, which the kernel drops when the memory is needed."""
    counts = {}
    try:
        for line in (control_group / "memory.stat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if value.isdigit():
                counts[name] = int(value)
    except OSError:
        return 0
    # "file" counts memory-backed files too; those stay.
    return max(counts.get("file", 0) - counts.get("shmem", 0), 0)


def usable_bytes(proc: Path = PROC, control_group: Path = CONTROL_GROUP) -> int:
    """The room left under the container's limit or what the machine has available, whichever is less.

    The cache of files on disk does not take room: model files larger than the limit fill it with cache.
    """
    available = 0
    for line in (proc / "meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) << 10
    limit, used = _number(control_group / "memory.max"), _number(control_group / "memory.current")
    if limit is not None and used is not None:
        used = max(used - _file_cache_bytes(control_group), 0)
        available = min(available, max(limit - used, 0))
    return available


def resident_bytes(proc: Path = PROC) -> int:
    """The calling process's resident memory, or 0 where it cannot be read."""
    statm = _fields(proc / "self" / "statm")
    return 0 if statm is None else int(statm[_STATM_RESIDENT]) * PAGE_BYTES


def huge_page_bytes(proc: Path = PROC, control_group: Path = CONTROL_GROUP) -> tuple[int | None, int | None]:
    """Anonymous memory in huge pages, of the calling process and of the container; None where unknown."""
    own = None
    for name in ("smaps_rollup", "smaps"):
        try:
            lines = (proc / "self" / name).read_text().splitlines()
        except OSError:
            continue
        own = sum(int(line.split()[1]) << 10 for line in lines if line.startswith("AnonHugePages:"))
        break
    shared = None
    try:
        for line in (control_group / "memory.stat").read_text().splitlines():
            if line.startswith("anon_thp "):
                shared = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return own, shared


def return_free_memory() -> bool:
    """Have the C library give the kernel back the memory it holds free, and say whether it gave any."""
    try:
        return bool(ctypes.CDLL(None).malloc_trim(0))
    except (AttributeError, OSError):  # not this C library
        return False


def pack_into_huge_pages(seconds: float, proc: Path = PROC) -> tuple[int, int, float]:
    """Have the kernel move the calling process's anonymous memory into huge pages, for at most `seconds`."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    present = (ctypes.c_ubyte * (HUGE_PAGE_BYTES // PAGE_BYTES))()
    moved = refused = 0
    started = time.monotonic()
    for line in (proc / "self" / "maps").read_text().splitlines():
        span, access, _, _, _, *name = line.split()
        if not access.startswith("rw-p") or name not in ([], ["[heap]"]):
            continue
        first, last = (int(bound, 16) for bound in span.split("-"))
        first = -(-first // HUGE_PAGE_BYTES) * HUGE_PAGE_BYTES
        for address in range(first, last - HUGE_PAGE_BYTES + 1, HUGE_PAGE_BYTES):
            if time.monotonic() - started > seconds:
                return moved, refused, time.monotonic() - started
            if libc.mincore(address, HUGE_PAGE_BYTES, present) != 0 or 2 * sum(page & 1 for page in present) < len(
                present
            ):
                continue
            if libc.madvise(address, HUGE_PAGE_BYTES, MADV_COLLAPSE) == 0:
                moved += 1
            else:
                refused += 1
    return moved, refused, time.monotonic() - started


def default_budget(usable: int) -> int:
    return max(int(usable * WORKERS_SHARE), MINIMUM_BUDGET_BYTES)


def _fields(path: Path) -> list[str] | None:
    try:
        return path.read_text().split()
    except OSError:
        return None  # the process has ended


def _anonymous_pages(proc: Path, pid: int) -> int | None:
    statm = _fields(proc / str(pid) / "statm")
    return None if statm is None else int(statm[_STATM_RESIDENT]) - int(statm[_STATM_SHARED])


def _children(proc: Path, parents: list[int]) -> dict[int, int]:
    """Each child of `parents` with its count of minor page faults."""
    children = {}
    for entry in os.listdir(proc):
        if not entry.isdigit():
            continue
        try:
            # The command name may hold spaces; the fields follow its ")".
            stat = (proc / entry / "stat").read_text().rpartition(")")[2].split()
        except OSError:
            continue
        if int(stat[_STAT_PARENT]) in parents:
            children[int(entry)] = int(stat[_STAT_MINOR_FAULTS])
    return children


def held(proc: Path, forkers: list[int]) -> dict[int, int]:
    """An estimate, in bytes, of what each worker forked by `forkers` holds of its own."""
    inherited = max((_anonymous_pages(proc, forker) or 0 for forker in forkers), default=0)
    holdings = {}
    for worker, minor_faults in _children(proc, forkers).items():
        anonymous = _anonymous_pages(proc, worker)
        if anonymous is not None:
            holdings[worker] = (max(anonymous - inherited, 0) + minor_faults) * PAGE_BYTES
    return holdings


class Budget:
    """The most that workers may hold together, and its enforcement."""

    def __init__(self, forkers: list[int], limit: int, log, proc: Path = PROC, kill=os.kill) -> None:
        self.forkers, self.limit, self.log, self.proc, self.kill = forkers, limit, log, proc, kill
        # Workers that were killed and have not gone yet.
        self.killed: set[int] = set()

    def enforce(self) -> None:
        """Kill the worker that holds the most if the workers are over the budget, one per call."""
        holdings = held(self.proc, self.forkers)
        self.killed &= holdings.keys()
        for pid in self.killed:
            del holdings[pid]
        total = sum(holdings.values())
        if total <= self.limit:
            return
        largest = max(holdings, key=holdings.__getitem__)
        self.log(
            f"workers hold {total >> 20} MiB of a budget of {self.limit >> 20} MiB; "
            f"killing worker {largest}, which holds {holdings[largest] >> 20} MiB"
        )
        self.killed.add(largest)
        try:
            self.kill(largest, signal.SIGKILL)
        except ProcessLookupError:
            pass
