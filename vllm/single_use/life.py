"""Signs of life from the workers that have taken a request."""

import os
import time
from pathlib import Path

SIGN_OF_LIFE_SECONDS = 1.0
ASLEEP_SECONDS = 60.0
STUCK_SECONDS = 300.0
SIGN = b"."
PROC = Path("/proc")
# The fields of /proc/<pid>/stat after the command name that count the
# process's time in user and in kernel mode.
_STAT_USER_TIME, _STAT_SYSTEM_TIME = 11, 12
# More than a worker writes between two looks.
_PIPE_BYTES = 4096


def show(loop, descriptor: int) -> None:
    """Give a sign of life on `descriptor` now, and again every SIGN_OF_LIFE_SECONDS while `loop` turns."""
    os.set_blocking(descriptor, False)

    def sign() -> None:
        try:
            os.write(descriptor, SIGN)
        except OSError:
            # Nobody has read for a long time, or nobody is left to.
            pass
        loop.call_later(SIGN_OF_LIFE_SECONDS, sign)

    sign()


def processor_time(pid: int, proc: Path = PROC) -> int | None:
    """What a process has used of the processor so far, in clock ticks."""
    try:
        # The command name may hold spaces; the fields follow its ")".
        stat = (proc / str(pid) / "stat").read_text().rpartition(")")[2].split()
        return int(stat[_STAT_USER_TIME]) + int(stat[_STAT_SYSTEM_TIME])
    except (OSError, ValueError, IndexError):
        return None


class Watch:
    """The workers of one forker, and which of the taken ones are stuck."""

    def __init__(self, asleep: float, stuck: float, clock=time.monotonic, used=processor_time) -> None:
        self.asleep, self.limit, self.clock, self.used = asleep, stuck, clock, used
        # Where each worker's signs arrive.
        self.signs: dict[int, int] = {}
        # For each taken worker: when it last gave a sign, when it last gave
        # one or used the processor, and what it had used by then.
        self.heard: dict[int, float] = {}
        self.active: dict[int, float] = {}
        self.spent: dict[int, int | None] = {}

    def follow(self, pid: int, descriptor: int) -> None:
        """Remember where a new worker's signs will arrive."""
        os.set_blocking(descriptor, False)
        self.signs[pid] = descriptor

    def taken(self, pid: int) -> None:
        """A worker has taken a request: from now on it has to show life."""
        if pid in self.signs:
            self.heard[pid] = self.active[pid] = self.clock()
            self.spent[pid] = self.used(pid)

    def forget(self, pid: int) -> None:
        descriptor = self.signs.pop(pid, None)
        if descriptor is not None:
            os.close(descriptor)
        for kept in (self.heard, self.active, self.spent):
            kept.pop(pid, None)

    def stuck(self) -> list[tuple[int, str]]:
        """The taken workers that are stuck, each with how it shows."""
        now, found = self.clock(), []
        for pid in list(self.heard):
            try:
                sign = os.read(self.signs[pid], _PIPE_BYTES)
            except OSError:
                sign = b""
            if sign:
                self.heard[pid] = self.active[pid] = now
                continue
            spent = self.used(pid)
            if spent != self.spent[pid]:
                self.spent[pid], self.active[pid] = spent, now
            if now - self.heard[pid] > self.limit:
                found.append((pid, f"gave no sign of life for {now - self.heard[pid]:.0f} s"))
            elif now - self.active[pid] > self.asleep:
                found.append((pid, f"gave no sign of life and used no processor time for {now - self.active[pid]:.0f} s"))
        return found
