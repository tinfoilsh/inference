"""Check what a confined request worker can still do."""

import errno
import hashlib
import os
import signal
import struct
from pathlib import Path

import confinement_probe
import pytest
import seccomp_learn_report
from single_use import confine

# An image build sandbox may not offer Landlock; the end-to-end test runs the same probe unskipped.
needs_landlock = pytest.mark.skipif(
    confine.landlock_abi() < confine.MINIMUM_LANDLOCK_ABI, reason="this sandbox does not offer Landlock"
)
ACTIONS = Path("/proc/sys/kernel/seccomp/actions_avail")
needs_asking = pytest.mark.skipif(
    not ACTIONS.exists() or "user_notif" not in ACTIONS.read_text().split(),
    reason="this kernel asks nobody about a system call",
)
# The filter of process 1 without learning, which learning must leave as it is.
USUAL_FILTER_SHA256 = "320316b536b7f75000893acb76f480ad6124b4a7e5ef1f684f1316b1de0d46ac"
# Every x86-64 number is below the first one of x32.
SYSCALL_NUMBERS = range(512)
ALLOW, ASK, REFUSE = confine.SECCOMP_RET_ALLOW, confine.SECCOMP_RET_USER_NOTIF, confine.SECCOMP_RET_ERRNO | errno.EPERM
PR_SET_DUMPABLE = 4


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


@pytest.mark.parametrize("learn", [False, True])
def test_the_filter_only_jumps_forward(learn):
    labels, position = {}, 0
    program = confine._filter_program(os.getpid(), learn)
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


@pytest.mark.parametrize("learn", [False, True])
def test_the_filter_fits_the_jump_range(learn):
    # A conditional jump reaches at most 255 steps ahead.
    confine._assemble(confine._filter_program(os.getpid(), learn))


def verdict(program: bytes, number: int, arguments: tuple = ()) -> int:
    """What a filter answers to a system call, found by running its steps as the kernel does."""
    call = struct.pack("IIQ6Q", number, confine.AUDIT_ARCH_X86_64, 0, *arguments, *[0] * (6 - len(arguments)))
    steps = list(struct.iter_unpack("HBBI", program))
    position = held = 0
    while True:
        code, if_true, if_false, value = steps[position]
        position += 1
        if code == confine._BPF_RETURN:
            return value
        if code == confine._BPF_LOAD_WORD:
            (held,) = struct.unpack_from("I", call, value)
        elif code == confine._BPF_AND:
            held &= value
        elif code == confine._BPF_JUMP:
            position += value
        else:
            met = {
                confine._BPF_JUMP_EQUAL: held == value,
                confine._BPF_JUMP_AT_LEAST: held >= value,
                confine._BPF_JUMP_IF_SET: held & value != 0,
            }[code]
            position += if_true if met else if_false


def test_the_filter_without_learning_stays_the_same():
    assert hashlib.sha256(confine._assemble(confine._filter_program(1))).hexdigest() == USUAL_FILTER_SHA256


def test_learning_replaces_one_step_and_adds_the_rest_at_the_end():
    usual = list(struct.iter_unpack("HBBI", confine._assemble(confine._filter_program(1))))
    learning = list(struct.iter_unpack("HBBI", confine._assemble(confine._filter_program(1, learn=True))))
    changed = [position for position, step in enumerate(usual) if learning[position] != step]
    assert [usual[position] for position in changed] == [(confine._BPF_RETURN, 0, 0, ALLOW)]
    assert learning[changed[0]] == (confine._BPF_JUMP, 0, 0, len(usual) - changed[0] - 1)
    assert [(code, value) for code, _, _, value in learning[len(usual) :]] == [
        *((confine._BPF_JUMP_EQUAL, number) for number in sorted(confine.CANDIDATE_SYSCALLS.values())),
        (confine._BPF_JUMP_EQUAL, confine.SYS_PRCTL),
        (confine._BPF_LOAD_WORD, confine._SECCOMP_FIRST_ARGUMENT),
        (confine._BPF_JUMP_EQUAL, confine.PR_SET_NAME),
        (confine._BPF_RETURN, ASK),
        (confine._BPF_RETURN, ALLOW),
    ]


def test_learning_asks_about_calls_that_stay_allowed_and_refuses_the_rest_as_before():
    own = os.getpid()
    usual = confine._assemble(confine._filter_program(own))
    learning = confine._assemble(confine._filter_program(own, learn=True))
    candidates = list(confine.CANDIDATE_SYSCALLS.values())
    assert len(set(candidates)) == len(candidates)
    # Arguments on both sides of every rule: a process or flags, then a command, request or socket type, and an address.
    samples = [
        (),
        (own, confine.SOCK_STREAM),
        (own + 1, confine.DENIED_FCNTL_COMMANDS["F_SETOWN"], 0, 0, 1),
        (confine.CLONE_THREAD, confine.ALLOWED_IOCTL_REQUESTS["FIONBIO"], 0, 0, 1 << 32),
        (confine.PR_SET_NAME,),
    ]
    asked = set()
    for number in (*SYSCALL_NUMBERS, confine.X32_SYSCALL_BIT):
        for arguments in samples:
            before, after = verdict(usual, number, arguments), verdict(learning, number, arguments)
            if number in candidates:
                # Allowed whatever the arguments: no rule decides a candidate.
                assert before == after == ALLOW
            elif after == ASK:
                assert before == ALLOW
                asked.add(number)
            else:
                assert after == before
    assert all(verdict(learning, number) == REFUSE for number in confine.DENIED_SYSCALLS.values())
    assert confinement_probe.SYS_GETCPU in asked
    assert confine.SYS_PRCTL not in candidates and confine.SYS_PRCTL in asked
    assert verdict(learning, confine.SYS_PRCTL, (confine.PR_SET_NAME,)) == ALLOW
    assert verdict(learning, confine.SYS_PRCTL, (PR_SET_DUMPABLE,)) == ASK
    # What hands the filter's listener to the recorder is asked about by nobody: no one could answer yet.
    assert {"sendmsg", "close"} <= confine.CANDIDATE_SYSCALLS.keys()


def test_system_calls_have_the_numbers_of_the_kernels_header():
    names = seccomp_learn_report.header_names()
    if not names:
        pytest.skip("the kernel's header is not installed")
    numbers = {name: number for number, name in names.items()}
    listed = (
        confine.CANDIDATE_SYSCALLS | confine.DENIED_SYSCALLS | confine.SIGNAL_SYSCALLS | confine.OWN_PROCESS_SYSCALLS
    )
    # An older header does not know the newest calls.
    assert {name: numbers.get(name, number) for name, number in listed.items()} == listed
    built_in = seccomp_learn_report.built_in_names()
    assert {number: names.get(number, name) for number, name in built_in.items()} == built_in


def test_the_report_sums_what_the_recorders_counted():
    lines = [
        "2026-12-05T04:00:00.000000000Z [single-use 80] learning: system call 309 outside the candidate list, "
        "first made by worker 91 with arguments 0x0 0x0 0x0 0x0 0x0 0x0",
        "[single-use 80] learning: worker 91 made 157=2 309=1",
        "[single-use 80] learning: worker 90 made 157=1",
        # An early sum, then the last one: before worker 92 ended, and with a call of a worker that still lives.
        "[single-use 80] learning: 3 calls outside the candidate list so far, 3 workers ended and 16 live: 157=3 309=1",
        "[single-use 80] learning: 5 calls outside the candidate list so far, 5 workers ended and 16 live: "
        "157=3 309=1 324=1",
        "[single-use 80] learning: worker 92 made 157=5",
        # A supervisor that started anew, whose recorder has summed nothing yet.
        "[single-use 73] learning: worker 85 made 309=3",
        # One whose workers made no such call.
        "[single-use 61] learning: 0 calls outside the candidate list so far, 40 workers ended and 16 live: ",
        "[single-use 80] stage times: worker id=7 pid=91 called_ms=1.00",
    ]
    assert seccomp_learn_report.report(lines) == (
        [("prctl", 157, 8, 3, 5), ("getcpu", 309, 4, 2, 3), ("membarrier", 324, 1, 0, 0)],
        47,
    )


@needs_landlock
@needs_asking
def test_a_learning_process_is_refused_what_a_worker_is_refused_and_the_recorder_counts_the_rest():
    errors, child, logged = confinement_probe.learning()
    assert errors == {"socket": errno.EPERM, "getcpu": 0}
    counted, ended = seccomp_learn_report.report(logged)
    assert ("getcpu", confinement_probe.SYS_GETCPU, 1, 1, 1) in counted
    assert ended == 1
    first = f"system call {confinement_probe.SYS_GETCPU} outside the candidate list, first made by worker {child} "
    assert any(first in line for line in logged)
