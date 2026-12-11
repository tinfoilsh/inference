"""Check how each request worker gets a user id of its own."""

import ctypes
import json
import os
import select
import signal

import pytest
from single_use import confine, ids

NEEDED = sum(1 << place for place in ids.NEEDED_CAPABILITIES.values())
ROOT_USERS = (ids.ROOT,) * 3
# A user and a group that are neither root nor a worker's, as the engine's are.
ENGINE = (65534, 65533)
PR_GET_PDEATHSIG = 2
PR_SET_CHILD_SUBREAPER = 36
NO_NEW_PRIVILEGES_FIELD = "NoNewPrivs:"
# Longer than a process takes to end once its parent has.
ENDING_SECONDS = 10.0


def test_no_two_live_workers_of_a_forker_hold_one_id():
    pool = ids.Pool(range(500, 503))
    held = {pid: pool.take() for pid in (11, 12, 13)}
    for pid, identity in held.items():
        pool.hold(pid, identity)
    assert sorted(held.values()) == [500, 501, 502]
    with pytest.raises(ids.Exhausted):
        pool.take()
    # A worker that was killed and not yet waited for still holds its id.
    pool.reaped(12)
    assert pool.take() == held[12]
    with pytest.raises(ids.Exhausted):
        pool.take()


def test_a_free_id_waits_its_turn_behind_the_ones_freed_before_it():
    pool = ids.Pool(range(500, 503))
    held = {pid: pool.take() for pid in (11, 12, 13)}
    for pid, identity in held.items():
        pool.hold(pid, identity)
    for pid in (13, 11):
        pool.reaped(pid)
    # A process the forker never gave an id frees none.
    pool.reaped(99)
    assert [pool.take(), pool.take()] == [held[13], held[11]]
    with pytest.raises(ids.Exhausted):
        pool.take()


def test_forkers_get_stretches_of_ids_that_never_overlap():
    slices = ids.Slices(range(1000, 1010))
    first, second = slices.pool(4), slices.pool(3)
    # For a forker that takes the place of one that stopped.
    replacement = slices.pool(3)
    stretches = [sorted(pool.free) for pool in (first, second, replacement)]
    assert [len(stretch) for stretch in stretches] == [4, 3, 3]
    assert sorted(sum(stretches, [])) == list(range(1000, 1010))
    with pytest.raises(ids.Exhausted):
        slices.pool(1)


def test_a_stretch_that_does_not_fit_what_is_left_is_not_given_in_part():
    slices = ids.Slices(range(1000, 1004))
    with pytest.raises(ids.Exhausted):
        slices.pool(5)
    assert sorted(slices.pool(4).free) == [1000, 1001, 1002, 1003]


def test_the_ids_of_workers_are_no_id_of_a_user_database():
    assert ids.WORKER_IDS[0] > 0xFFFF and ids.WORKER_IDS[-1] < 1 << 31


def test_a_capability_set_is_read_from_the_status_of_the_process():
    status = "Name:\tpython3\nCapPrm:\t00000000a80425fb\nCapEff:\t00000000000000e0\nCapBnd:\t000001ffffffffff\n"
    assert ids.capabilities(ids.EFFECTIVE_SET, status) == NEEDED == 0xE0
    assert ids.capabilities(ids.PERMITTED_SET, status) == 0xA80425FB
    with pytest.raises(ValueError):
        ids.capabilities(ids.EFFECTIVE_SET, "Name:\tpython3\n")
    # The running kernel states the same sets in the same way.
    assert ids.capabilities(ids.EFFECTIVE_SET) & ~ids.capabilities(ids.PERMITTED_SET) == 0


def test_a_root_supervisor_with_exactly_the_capabilities_it_needs_lacks_nothing():
    assert ids.lacking(ROOT_USERS, NEEDED, NEEDED, ENGINE) == []


@pytest.mark.parametrize(
    "users,effective,permitted,owner,named",
    [
        ((65534, 65534, 65534), NEEDED, NEEDED, ENGINE, "not as root"),
        ((65534, 0, 0), NEEDED, NEEDED, ENGINE, "not as root"),
        (ROOT_USERS, 0, NEEDED, ENGINE, "lacks CAP_KILL, CAP_SETGID, CAP_SETUID"),
        *(
            (ROOT_USERS, NEEDED & ~(1 << place), NEEDED, ENGINE, f"lacks {name}")
            for name, place in ids.NEEDED_CAPABILITIES.items()
        ),
        # With the capability that passes over file permissions as well.
        (ROOT_USERS, NEEDED | 1 << 1, NEEDED, ENGINE, "no use for (0x2 of its effective"),
        # Permitted only: it would become effective again when the supervisor returns to root.
        (ROOT_USERS, NEEDED, NEEDED | 1 << 1, ENGINE, "no use for (0x2 of its permitted"),
        (ROOT_USERS, NEEDED, NEEDED, (ids.ROOT, ENGINE[1]), "belongs to root"),
        (ROOT_USERS, NEEDED, NEEDED, (ENGINE[0], ids.ROOT), "belongs to root"),
        (ROOT_USERS, NEEDED, NEEDED, (ids.WORKER_IDS[0], ENGINE[1]), "one of the ids workers run under"),
        (ROOT_USERS, NEEDED, NEEDED, (ENGINE[0], ids.WORKER_IDS[-1]), "one of the ids workers run under"),
    ],
)
def test_what_a_supervisor_lacks_to_give_workers_their_ids_is_named(users, effective, permitted, owner, named):
    lacking = ids.lacking(users, effective, permitted, owner)
    assert len(lacking) == 1 and named in lacking[0]


def test_who_the_engine_runs_as_is_who_owns_the_home_directory(tmp_path):
    home = os.stat(tmp_path)
    assert ids.home_owner({ids.HOME_VARIABLE: str(tmp_path)}) == (home.st_uid, home.st_gid)
    with pytest.raises(OSError):
        ids.home_owner({ids.HOME_VARIABLE: str(tmp_path / "absent")})
    with pytest.raises(OSError):
        ids.home_owner({})


def test_a_worker_changes_its_user_last_and_then_asks_again_to_die_with_its_forker(monkeypatch):
    identity, forker = ids.WORKER_IDS[5], 4242
    steps = []
    monkeypatch.setattr(os, "setgroups", lambda groups: steps.append(("groups", groups)))
    monkeypatch.setattr(os, "setgid", lambda group: steps.append(("group", group)))
    monkeypatch.setattr(os, "setuid", lambda user: steps.append(("user", user)))
    monkeypatch.setattr(confine, "die_with_parent", lambda number, parent: steps.append(("die with", number, parent)))
    # None of the changes was made, so the process is not what it was to become.
    with pytest.raises(ids.IdentityError):
        ids.become(identity, forker)
    assert steps == [("groups", []), ("group", identity), ("user", identity), ("die with", signal.SIGKILL, forker)]
    monkeypatch.setattr(os, "getresuid", lambda: (identity,) * 3)
    monkeypatch.setattr(os, "getresgid", lambda: (identity,) * 3)
    monkeypatch.setattr(os, "getgroups", lambda: [])
    for permitted in (NEEDED, 1 << ids.NEEDED_CAPABILITIES["CAP_KILL"]):
        monkeypatch.setattr(ids, "capabilities", lambda name, held=permitted: held)
        with pytest.raises(ids.IdentityError):
            ids.become(identity, forker)
    monkeypatch.setattr(ids, "capabilities", lambda name: 0)
    ids.become(identity, forker)


def mapped(identity: int) -> bool:
    """Whether the user namespace of this process has a place for a user and a group `identity`."""
    for table in ("uid_map", "gid_map"):
        with open(f"/proc/self/{table}") as file:
            spans = [(int(first), int(count)) for first, _, count in map(str.split, file)]
        if not any(first <= identity < first + count for first, count in spans):
            return False
    return True


def cannot_change_ids() -> str:
    """Why this process cannot give a child a worker's ids and end it afterwards; empty if it can."""
    if os.geteuid() != ids.ROOT:
        return "only root can give a process another user id"
    held = ids.capabilities(ids.EFFECTIVE_SET)
    if missing := [name for name, place in ids.NEEDED_CAPABILITIES.items() if not held >> place & 1]:
        return f"this root lacks {', '.join(missing)}"
    if not all(mapped(identity) for identity in (ids.WORKER_IDS[0], ids.WORKER_IDS[-1], *ENGINE)):
        return "the user namespace of this sandbox has no place for the workers' ids"
    return ""


needs_root = pytest.mark.skipif(bool(cannot_change_ids()), reason=cannot_change_ids())


def death_signal() -> int:
    """The signal the kernel sends the calling process when its parent ends; 0 for none."""
    number = ctypes.c_int(-1)
    ctypes.CDLL(None).prctl(PR_GET_PDEATHSIG, ctypes.byref(number), 0, 0, 0)
    return number.value


def refused(action) -> bool:
    try:
        action()
    except PermissionError:
        return True
    return False


def in_a_child(act) -> tuple[int, dict]:
    """Run `act` in a child, which then waits to be ended. Returns the child and what `act` returned."""
    report_read, report_write = os.pipe()
    child = os.fork()
    if child == 0:
        code = 1
        try:
            os.close(report_read)
            os.write(report_write, json.dumps(act()).encode())
            os.close(report_write)
            code = 0
            signal.pause()
        finally:
            os._exit(code)
    os.close(report_write)
    with os.fdopen(report_read) as report:
        return child, json.loads(report.read() or "{}")


def refuses_new_privileges() -> int:
    """Whether the kernel gives programs the calling process starts no more privilege than it has."""
    with open(ids.STATUS_FILE) as status:
        return next(int(line.split()[1]) for line in status if line.startswith(NO_NEW_PRIVILEGES_FIELD))


def test_a_process_that_refuses_new_privileges_is_marked_so_by_the_kernel():
    def act() -> dict:
        confine.refuse_new_privileges()
        return {"refuses": refuses_new_privileges()}

    child, seen = in_a_child(act)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    # A sandbox may have set it for the test process already, so only the state afterwards is told.
    assert seen == {"refuses": 1}


@needs_root
def test_a_worker_with_its_own_id_reaches_nobody_and_its_forker_still_ends_it():
    identity, forker = ids.WORKER_IDS[0], os.getpid()

    def become_a_worker() -> dict:
        ids.become(identity, forker)
        return {
            "users": os.getresuid(),
            "groups": os.getresgid(),
            "other groups": os.getgroups(),
            "capabilities": [ids.capabilities(name) for name in (ids.EFFECTIVE_SET, ids.PERMITTED_SET)],
            "dies with its forker on": death_signal(),
            "signals its forker": not refused(lambda: os.kill(forker, 0)),
            "reads its forker's environment": not refused(lambda: open(f"/proc/{forker}/environ", "rb").close()),
            "takes root back": not refused(lambda: os.setuid(ids.ROOT)),
            "takes another worker's id": not refused(lambda: os.setuid(identity + 1)),
        }

    worker, found = in_a_child(become_a_worker)
    os.kill(worker, signal.SIGKILL)
    _, status = os.waitpid(worker, 0)
    assert found == {
        "users": [identity] * 3,
        "groups": [identity] * 3,
        "other groups": [],
        "capabilities": [0, 0],
        "dies with its forker on": signal.SIGKILL,
        "signals its forker": False,
        "reads its forker's environment": False,
        "takes root back": False,
        "takes another worker's id": False,
    }
    assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL


@pytest.fixture
def adopts_orphans():
    """Have processes whose parent ends become children of the test process, for as long as the test runs."""
    libc = ctypes.CDLL(None)
    libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    yield
    libc.prctl(PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)


@needs_root
def test_a_worker_with_its_own_id_ends_when_its_forker_does(adopts_orphans):
    alive_read, alive_write = os.pipe()
    started_read, started_write = os.pipe()
    forker = os.fork()
    if forker == 0:
        code = 1
        try:
            os.close(alive_read)
            if os.fork() == 0:
                try:
                    os.close(started_read)
                    # A worker that is not ended with its forker ends by itself, after the test.
                    signal.alarm(int(2 * ENDING_SECONDS))
                    ids.become(ids.WORKER_IDS[1], os.getppid())
                    os.write(started_write, b".")
                    signal.pause()
                finally:
                    os._exit(1)
            os.close(started_write)
            # The forker ends once the worker has its id. Only the worker holds the other pipe open then.
            code = 0 if os.read(started_read, 1) else 1
        finally:
            os._exit(code)
    for descriptor in (alive_write, started_write, started_read):
        os.close(descriptor)
    _, status = os.waitpid(forker, 0)
    ended, _, _ = select.select([alive_read], [], [], ENDING_SECONDS)
    os.close(alive_read)
    # The worker became this process's child when its forker ended; it is waited for like one.
    _, worker_status = os.waitpid(-1, 0)
    assert os.waitstatus_to_exitcode(status) == 0 and ended
    assert os.waitstatus_to_exitcode(worker_status) == -signal.SIGKILL


@needs_root
def test_a_root_process_acts_as_the_engines_user_and_returns_to_root_with_its_capabilities():
    def act() -> dict:
        before = ids.capabilities(ids.EFFECTIVE_SET)
        ids.act_as(*ENGINE)
        acting = [os.getresuid(), os.getresgid(), os.getgroups(), ids.capabilities(ids.EFFECTIVE_SET)]
        ids.act_as_root(*ENGINE)
        real = [os.getresuid(), os.getresgid(), ids.capabilities(ids.EFFECTIVE_SET) == before]
        ids.act_as_root()
        return {"acting": acting, "root with the engine's real ids": real, "root": [os.getresuid(), os.getresgid()]}

    child, found = in_a_child(act)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    user, group = ENGINE
    assert found == {
        "acting": [[user, user, ids.ROOT], [group, group, ids.ROOT], [], 0],
        "root with the engine's real ids": [[user, ids.ROOT, ids.ROOT], [group, ids.ROOT, ids.ROOT], True],
        "root": [list(ROOT_USERS), list(ROOT_USERS)],
    }
