"""Check what a confined request worker can still do."""

import os
import signal

import confinement_probe
import pytest
from single_use import confine

# An image build sandbox may not offer Landlock; the end-to-end test runs the same probe unskipped.
needs_landlock = pytest.mark.skipif(
    confine.landlock_abi() < confine.MINIMUM_LANDLOCK_ABI, reason="this sandbox does not offer Landlock"
)


@needs_landlock
def test_a_confined_process_keeps_only_what_a_worker_needs():
    assert confinement_probe.probe() == confinement_probe.ALLOWED


@needs_landlock
def test_a_confined_process_can_be_killed():
    assert confinement_probe.killable()


def ended(parent: int) -> int:
    """How a child ends that asks to die with `parent`."""
    child = os.fork()
    if child == 0:
        try:
            confine.die_with_parent(signal.SIGKILL, parent)
        finally:
            os._exit(0)
    _, status = os.waitpid(child, 0)
    return os.waitstatus_to_exitcode(status)


def test_a_process_whose_parent_has_already_ended_ends_too():
    assert ended(os.getpid()) == 0
    # Any process but the one that forks the child stands for a parent that ended before the child asked.
    assert ended(os.getppid()) == -signal.SIGKILL


@needs_landlock
def test_a_kernel_that_can_confine_a_worker_lacks_nothing():
    assert confine.lacking() == []


def test_what_a_kernel_lacks_is_named(monkeypatch):
    monkeypatch.setattr(confine, "landlock_abi", lambda: 0)
    lacking = confine.lacking()
    assert any(f"Landlock version {confine.MINIMUM_LANDLOCK_ABI}" in name and "version 0" in name for name in lacking)


def test_the_filter_only_jumps_forward():
    labels, position = {}, 0
    program = confine._filter_program(os.getpid())
    for step in program:
        if step[0] == "label":
            labels[step[1]] = position
        else:
            position += 1
    position = 0
    for step in program:
        if step[0] == "label":
            continue
        for target in step[2:]:
            assert target is None or labels[target] > position
        position += 1


def test_the_filter_fits_the_jump_range():
    # A conditional jump reaches at most 255 steps ahead.
    confine._assemble(confine._filter_program(os.getpid()))
