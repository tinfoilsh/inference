"""Check how a forker tells a stuck worker from one that is busy."""

import asyncio
import os
import select
import signal
import time

import pytest
from single_use import life

ASLEEP, STUCK = 60.0, 300.0
# How long a forked worker may take to start its loop in a test.
STARTED_SECONDS = 30.0


class Told:
    """A clock and a count of processor time that a test sets."""

    def __init__(self) -> None:
        self.now, self.spent = 1000.0, 0

    def watch(self) -> life.Watch:
        return life.Watch(ASLEEP, STUCK, clock=lambda: self.now, used=lambda pid: self.spent)


@pytest.fixture
def taken():
    """A watch with one taken worker, its clock and the worker's end of the pipe."""
    told = Told()
    watch = told.watch()
    signs, worker = os.pipe()
    watch.follow(7, signs)
    watch.taken(7)
    yield watch, told, worker
    os.close(worker)
    watch.forget(7)


def test_a_worker_that_gives_signs_is_not_stuck(taken):
    watch, told, worker = taken
    for _ in range(10):
        told.now += STUCK
        os.write(worker, life.SIGN)
        assert watch.stuck() == []


def test_a_silent_worker_that_uses_no_processor_time_is_stuck_soon(taken):
    watch, told, _ = taken
    told.now += ASLEEP
    assert watch.stuck() == []
    told.now += 1
    assert [pid for pid, _ in watch.stuck()] == [7]


def test_a_silent_worker_that_computes_is_given_longer(taken):
    watch, told, _ = taken
    while told.now + ASLEEP / 2 - 1000.0 <= STUCK:
        told.now += ASLEEP / 2
        told.spent += 100
        assert watch.stuck() == []
    told.now += ASLEEP / 2
    told.spent += 100
    (stuck,) = watch.stuck()
    assert stuck[0] == 7 and "no sign of life for" in stuck[1]


def test_a_worker_that_stops_computing_is_stuck_from_then(taken):
    watch, told, _ = taken
    told.now += 2 * ASLEEP
    told.spent += 100
    assert watch.stuck() == []
    told.now += ASLEEP + 1
    assert [pid for pid, _ in watch.stuck()] == [7]


def test_a_worker_is_watched_only_once_it_is_taken():
    told = Told()
    watch = told.watch()
    signs, worker = os.pipe()
    watch.follow(7, signs)
    told.now += 10 * STUCK
    assert watch.stuck() == []
    watch.taken(7)
    assert watch.stuck() == []
    watch.forget(7)
    told.now += 10 * STUCK
    assert watch.stuck() == []
    os.close(worker)


def as_a_taken_worker(sign: int, busy_seconds: float) -> None:
    """Show life from an event loop, keep the loop from turning for a while, then go on showing life."""

    async def request() -> None:
        life.show(asyncio.get_running_loop(), sign)
        await asyncio.sleep(0.2)
        until = time.monotonic() + busy_seconds
        while time.monotonic() < until:
            sum(range(10000))
        await asyncio.sleep(3600)

    asyncio.run(request())


def test_a_busy_worker_is_left_alone_and_a_stopped_one_is_found(monkeypatch):
    asleep, busy = 0.5, 1.5
    monkeypatch.setattr(life, "SIGN_OF_LIFE_SECONDS", 0.05)
    signs, sign = os.pipe()
    worker = os.fork()
    if worker == 0:
        try:
            os.close(signs)
            as_a_taken_worker(sign, busy)
        finally:
            os._exit(0)
    os.close(sign)
    # A worker is taken once its loop runs, so the watch starts at its first sign.
    assert select.select([signs], [], [], STARTED_SECONDS)[0]
    watch = life.Watch(asleep, stuck=30.0)
    watch.follow(worker, signs)
    watch.taken(worker)
    try:
        # Its loop does not turn for three times the silence an idle worker may keep, and it is not taken for stuck.
        ended = time.monotonic() + 0.2 + busy + 2 * asleep
        while time.monotonic() < ended:
            assert watch.stuck() == []
            time.sleep(0.05)
        os.kill(worker, signal.SIGSTOP)
        stopped = time.monotonic()
        while not (found := watch.stuck()):
            assert time.monotonic() - stopped < 10 * asleep
            time.sleep(0.05)
        assert found[0][0] == worker and "used no processor time" in found[0][1]
        assert time.monotonic() - stopped > asleep
    finally:
        os.kill(worker, signal.SIGKILL)
        os.waitpid(worker, 0)
        watch.forget(worker)
