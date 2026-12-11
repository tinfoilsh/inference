"""Check what a confined request worker can still do."""

import errno
import hashlib
import os
import re
import signal
import struct

import confinement_probe
import pytest
from single_use import confine

# An image build sandbox may not offer Landlock; the end-to-end test runs the same probe unskipped.
needs_landlock = pytest.mark.skipif(
    confine.landlock_abi() < confine.MINIMUM_LANDLOCK_ABI, reason="this sandbox does not offer Landlock"
)
# The filter of process 1 when unlisted calls are not refused, which the other filter must leave as it is.
USUAL_FILTER_SHA256 = "320316b536b7f75000893acb76f480ad6124b4a7e5ef1f684f1316b1de0d46ac"
# Every x86-64 number is below the first one of x32.
SYSCALL_NUMBERS = range(512)
ALLOW, REFUSE = confine.SECCOMP_RET_ALLOW, confine.SECCOMP_RET_ERRNO | errno.EPERM
PR_SET_DUMPABLE = 4
KERNEL_HEADER = "/usr/include/x86_64-linux-gnu/asm/unistd_64.h"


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


@pytest.mark.parametrize("refuse", [False, True])
def test_the_filter_only_jumps_forward(refuse):
    labels, position = {}, 0
    program = confine._filter_program(os.getpid(), refuse)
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


@pytest.mark.parametrize("refuse", [False, True])
def test_the_filter_fits_the_jump_range(refuse):
    # A conditional jump reaches at most 255 steps ahead.
    confine._assemble(confine._filter_program(os.getpid(), refuse))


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


def test_the_usual_filter_stays_the_same():
    assert hashlib.sha256(confine._assemble(confine._filter_program(1))).hexdigest() == USUAL_FILTER_SHA256


def test_refusing_replaces_one_step_and_adds_the_rest_at_the_end():
    usual = list(struct.iter_unpack("HBBI", confine._assemble(confine._filter_program(1))))
    refusing = list(struct.iter_unpack("HBBI", confine._assemble(confine._filter_program(1, refuse=True))))
    changed = [position for position, step in enumerate(usual) if refusing[position] != step]
    assert [usual[position] for position in changed] == [(confine._BPF_RETURN, 0, 0, ALLOW)]
    assert refusing[changed[0]] == (confine._BPF_JUMP, 0, 0, len(usual) - changed[0] - 1)
    assert [(code, value) for code, _, _, value in refusing[len(usual) :]] == [
        *((confine._BPF_JUMP_EQUAL, number) for number in sorted(confine.CANDIDATE_SYSCALLS.values())),
        (confine._BPF_JUMP_EQUAL, confine.SYS_PRCTL),
        (confine._BPF_LOAD_WORD, confine._SECCOMP_FIRST_ARGUMENT),
        (confine._BPF_JUMP_EQUAL, confine.PR_SET_NAME),
        (confine._BPF_RETURN, REFUSE),
        (confine._BPF_RETURN, ALLOW),
    ]


def test_refusing_refuses_only_calls_that_no_rule_decides_and_nobody_listed():
    own = os.getpid()
    usual = confine._assemble(confine._filter_program(own))
    refusing = confine._assemble(confine._filter_program(own, refuse=True))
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
    refused = set()
    for number in (*SYSCALL_NUMBERS, confine.X32_SYSCALL_BIT):
        for arguments in samples:
            before, after = verdict(usual, number, arguments), verdict(refusing, number, arguments)
            if number in candidates:
                # Allowed whatever the arguments: no rule decides a candidate.
                assert before == after == ALLOW
            elif after != before:
                assert (before, after) == (ALLOW, REFUSE)
                refused.add(number)
    assert all(verdict(refusing, number) == REFUSE for number in confine.DENIED_SYSCALLS.values())
    assert confinement_probe.SYS_GETCPU in refused
    assert confine.SYS_PRCTL not in candidates and confine.SYS_PRCTL in refused
    assert verdict(refusing, confine.SYS_PRCTL, (confine.PR_SET_NAME,)) == ALLOW
    assert verdict(refusing, confine.SYS_PRCTL, (PR_SET_DUMPABLE,)) == REFUSE


def test_system_calls_have_the_numbers_of_the_kernels_header():
    try:
        with open(KERNEL_HEADER) as header:
            numbers = {name: int(number) for name, number in re.findall(r"#define __NR_(\w+) (\d+)", header.read())}
    except OSError:
        pytest.skip("the kernel's header is not installed")
    listed = (
        confine.CANDIDATE_SYSCALLS | confine.DENIED_SYSCALLS | confine.SIGNAL_SYSCALLS | confine.OWN_PROCESS_SYSCALLS
    )
    # An older header does not know the newest calls.
    assert {name: numbers.get(name, number) for name, number in listed.items()} == listed


@needs_landlock
def test_a_refusing_process_is_refused_a_call_outside_the_candidate_list():
    assert confinement_probe.refusing() == {"socket": errno.EPERM, "getcpu": errno.EPERM}
