"""A user id of its own for every request worker.

The kernel decides by user id who may signal a process, read its environment, or change its limits, its
priority and the processors it runs on. Workers that share an id may do all of that to each other and to the
processes that fork them; a worker with an id of its own may do none of it.
"""

import collections
import os
import signal

from single_use import confine

# With this set to UNIQUE, every worker runs under a user id of its own. The container then starts as root, with
# NEEDED_CAPABILITIES and no other, and the owner of its home directory is who the engine runs as.
VARIABLE = "SIDECAR_WORKER_IDS"
UNIQUE = "unique"
HOME_VARIABLE = "HOME"
ROOT = 0
# The ids workers run under, each one its worker's group as well. They lie far above the ids that an image's
# user database and the ranges of subordinate ids name, and below 2**31, where an id still fits a signed number
# of 32 bits.
WORKER_IDS = range(0x70000000, 0x7FFF0000)
# What the supervisor needs to give a worker its ids and to end a worker that has them, each with its place in
# the kernel's capability sets.
NEEDED_CAPABILITIES = {"CAP_KILL": 5, "CAP_SETGID": 6, "CAP_SETUID": 7}
STATUS_FILE = "/proc/self/status"
EFFECTIVE_SET, PERMITTED_SET = "CapEff", "CapPrm"


class Exhausted(RuntimeError):
    """No id is left to give."""


class IdentityError(RuntimeError):
    """A process does not run as what it was to become."""


def wanted(environment=os.environ) -> bool:
    return environment.get(VARIABLE) == UNIQUE


def home_owner(environment=os.environ) -> tuple[int, int]:
    """The user and group that own the home directory: what the engine runs as."""
    home = os.stat(environment.get(HOME_VARIABLE, ""))
    return home.st_uid, home.st_gid


def capabilities(name: str, status: str | None = None) -> int:
    """One of the calling process's capability sets, read from the kernel's status of it."""
    if status is None:
        with open(STATUS_FILE) as file:
            status = file.read()
    for line in status.splitlines():
        field, _, value = line.partition(":")
        if field == name:
            return int(value, 16)
    raise ValueError(f"the process status names no {name}")


def lacking(users: tuple[int, ...], effective: int, permitted: int, owner: tuple[int, int]) -> list[str]:
    """Why a supervisor cannot run every worker under an id of its own; empty if it can.

    `users` are its real, effective and saved user ids, `effective` and `permitted` are its capability sets of
    those names (what is permitted becomes effective again each time the supervisor returns to root) and `owner`
    is who owns the home directory.
    """
    reasons = []
    if set(users) != {ROOT}:
        reasons.append(f"the supervisor runs with the user ids {', '.join(map(str, users))} and not as root")
    missing = [name for name, place in NEEDED_CAPABILITIES.items() if not effective >> place & 1]
    if missing:
        reasons.append(f"the supervisor lacks {', '.join(missing)}")
    needed = sum(1 << place for place in NEEDED_CAPABILITIES.values())
    for held, name in ((effective, "effective"), (permitted, "permitted")):
        if extra := held & ~needed:
            reasons.append(f"the supervisor holds capabilities it has no use for ({extra:#x} of its {name} set)")
    if ROOT in owner:
        reasons.append("the home directory belongs to root, and the engine is to run as its owner")
    elif owner[0] in WORKER_IDS or owner[1] in WORKER_IDS:
        reasons.append(f"the home directory's owner {owner[0]}:{owner[1]} is one of the ids workers run under")
    return reasons


def act_as(user: int, group: int) -> None:
    """Take `user` and `group` as the real and effective ids, with no other group, and keep root to return to.

    A root process without the capability that passes over file permissions reads and writes what belongs to
    another user only as that user.
    """
    os.setgroups([])
    os.setresgid(group, group, ROOT)
    os.setresuid(user, user, ROOT)


def act_as_root(user: int = ROOT, group: int = ROOT) -> None:
    """Return to root after `act_as`, with its capabilities. `user` and `group` stay the real ids.

    A process whose real user id is the engine's can still be signaled by the engine's user: that is how the
    sidecar ends the supervisor and its forkers.
    """
    os.setresuid(user, ROOT, ROOT)
    os.setresgid(group, ROOT, ROOT)


def become(identity: int, parent: int) -> None:
    """Run the calling process as user and group `identity`, in no other group, for good.

    The change takes every capability from the process, and the kernel marks it as one whose files under /proc
    belong to root; nothing a worker does needs them to be its own. `parent` is the process that forked it: the
    kernel also drops the request to die with that process, so it is made again.
    """
    os.setgroups([])
    os.setgid(identity)
    os.setuid(identity)
    confine.die_with_parent(signal.SIGKILL, parent)
    held = (os.getresuid(), os.getresgid(), os.getgroups(), capabilities(PERMITTED_SET))
    if held != ((identity,) * 3, (identity,) * 3, [], 0):
        raise IdentityError(f"a worker that was to run as {identity} runs as {held}")


class Pool:
    """The ids of one forker's workers. A worker holds its id from before it is forked until it is reaped."""

    def __init__(self, ids: range) -> None:
        self.free = collections.deque(ids)
        self.held: dict[int, int] = {}

    def take(self) -> int:
        """An id that no worker holds: of the free ones, the one that has been free the longest."""
        if not self.free:
            raise Exhausted(f"workers hold all {len(self.held)} ids of their forker")
        return self.free.popleft()

    def hold(self, pid: int, identity: int) -> None:
        self.held[pid] = identity

    def reaped(self, pid: int) -> None:
        """A worker has ended and was waited for: its id is free again."""
        identity = self.held.pop(pid, None)
        if identity is not None:
            self.free.append(identity)


class Slices:
    """Gives each forker a stretch of the workers' ids that no forker had before it."""

    def __init__(self, ids: range = WORKER_IDS) -> None:
        self.left = ids

    def pool(self, count: int) -> Pool:
        if count > len(self.left):
            raise Exhausted(f"{count} worker ids were asked for and {len(self.left)} are left")
        taken, self.left = self.left[:count], self.left[count:]
        return Pool(taken)
