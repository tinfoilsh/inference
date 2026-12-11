"""Check what the supervisor does to itself before it forks workers."""

import argparse
import asyncio
import os
import select
import signal
import socket
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest
from single_use import confine, ids, life, supervisor, wire

# Long enough to tell a worker that waits from one that gave up.
SILENCE_SECONDS = 0.3
# Longer than forkers and workers take to start and to report.
REPORT_SECONDS = 10.0
NEEDED_CAPABILITIES = sum(1 << place for place in ids.NEEDED_CAPABILITIES.values())
# What a stand-in worker reports: itself and its id. What a stand-in forker reports: itself, its first id and how
# many ids it has.
WORKER_REPORT, FORKER_REPORT = struct.Struct("II"), struct.Struct("III")


@pytest.fixture
def lines(monkeypatch):
    logged = []
    monkeypatch.setattr(supervisor, "log", logged.append)
    return logged


def test_device_files_left_open_are_closed_before_workers_are_forked(tmp_path, monkeypatch, lines):
    device = tmp_path / "device0"
    device.write_text("")
    monkeypatch.setattr(supervisor, "GPU_DEVICE_PREFIX", str(tmp_path / "device"))
    monkeypatch.setattr(supervisor, "GPU_LIBRARY", "libno-such-library.so.1")
    other = os.open(tmp_path, os.O_RDONLY)
    held = os.open(device, os.O_RDONLY)
    try:
        supervisor.release_gpu_devices()
        with pytest.raises(OSError):
            os.fstat(held)
        os.fstat(other)  # nothing else was closed
    finally:
        os.close(other)
    assert str(device) in lines[-1]
    assert supervisor.gpu_devices() == {}


def test_nothing_is_done_where_no_device_file_is_open(monkeypatch, lines, tmp_path):
    monkeypatch.setattr(supervisor, "GPU_DEVICE_PREFIX", str(tmp_path / "device"))
    supervisor.release_gpu_devices()
    assert lines == []


def test_a_step_workers_can_do_without_does_not_stop_the_supervisor(lines):
    def step():
        raise FileNotFoundError("/proc/self/smaps_rollup")

    supervisor.spared("the report of memory", step)
    assert "smaps_rollup" in lines[0]


def test_memory_is_reported_where_the_kernel_says_little(monkeypatch, lines):
    # The report is what is tested, not the packing of this process's memory.
    monkeypatch.setenv(supervisor.PACK_VARIABLE, "0")
    monkeypatch.setattr(supervisor.memory, "huge_page_bytes", lambda: (None, None))
    monkeypatch.setattr(supervisor.memory, "return_free_memory", lambda: False)
    supervisor.prepare_memory()
    assert "does not say" in lines[-1]


def test_an_upload_stays_in_memory_whatever_its_size(monkeypatch):
    from starlette.formparsers import MultiPartParser
    from starlette.requests import Request

    # Several times what Starlette keeps in memory as it comes.
    sound = bytes(4 * MultiPartParser.spool_max_size)
    monkeypatch.setattr(MultiPartParser, "spool_max_size", MultiPartParser.spool_max_size)
    supervisor.keep_uploads_in_memory()

    # A worker cannot create a file.
    def no_file(*_, **__):
        raise PermissionError("a file was created for an upload")

    monkeypatch.setattr(tempfile, "TemporaryFile", no_file)
    head = b'--frame\r\nContent-Disposition: form-data; name="file"; filename="sound"\r\n\r\n'
    body = head + sound + b"\r\n--frame--\r\n"
    scope = {
        "type": "http",
        "method": "POST",
        "headers": [(b"content-type", b"multipart/form-data; boundary=frame"), (b"content-length", b"%d" % len(body))],
    }

    async def upload() -> bytes:
        async def receive() -> dict:
            return {"type": "http.request", "body": body, "more_body": False}

        form = await Request(scope, receive).form()
        return await form["file"].read()

    assert asyncio.run(upload()) == sound


def test_a_worker_waits_for_a_silent_engine():
    engine, gate = socket.socketpair()
    with engine, gate:
        greeted = threading.Thread(target=supervisor.await_greeting, args=(gate,))
        greeted.start()
        greeted.join(SILENCE_SECONDS)
        assert greeted.is_alive()
        assert wire.receive_frame(engine)[0] == wire.HELLO
        wire.send_frame(engine, wire.HELLO, [b"greeting"])
        greeted.join()


def test_an_engine_out_of_reach_is_a_failed_start():
    engine, gate = socket.socketpair()
    with engine, gate:
        # The gate closes a worker's connection when it cannot reach the engine.
        engine.shutdown(socket.SHUT_WR)
        with pytest.raises(wire.WireError):
            supervisor.await_greeting(gate)


def rehearsed(trusted: bool) -> list[dict | None]:
    """The processor arguments of the picture requests a supervisor serves itself; None for a picture without any."""
    limits = SimpleNamespace(get_limit_per_prompt=lambda kind: int(kind == "image"))
    engine = SimpleNamespace(
        renderer=SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=1)),
        model_config=SimpleNamespace(is_multimodal_model=True, multimodal_config=limits),
    )
    served = SimpleNamespace(
        served_model_name=["lab"], model="lab", enable_auto_tool_choice=False, trust_request_mm_kwargs=trusted
    )
    rehearsal = supervisor.Rehearsal(None, engine, None, served, None)
    return [body.get("mm_processor_kwargs") for name, _, body in rehearsal.once if name.startswith("image")]


def test_a_picture_is_rehearsed_for_every_set_of_processor_arguments_a_request_may_carry(monkeypatch):
    monkeypatch.delenv(supervisor.PROCESSOR_ARGUMENTS_VARIABLE, raising=False)
    assert rehearsed(trusted=True) == [None]
    monkeypatch.setenv(supervisor.PROCESSOR_ARGUMENTS_VARIABLE, "max_soft_tokens=70,140,280,560,1120")
    sizes = [{"max_soft_tokens": size} for size in (70, 140, 280, 560, 1120)]
    assert rehearsed(trusted=True) == [None, *sizes]
    # The model server refuses them unless it was started to take them.
    assert rehearsed(trusted=False) == [None]
    # Each argument at each of its numbers or left out, as the request policy admits them.
    monkeypatch.setenv(supervisor.PROCESSOR_ARGUMENTS_VARIABLE, " size = 1 , 2 ,resample=-3,")
    both = [{"size": 1}, {"size": 2}, {"resample": -3}, {"size": 1, "resample": -3}, {"size": 2, "resample": -3}]
    assert rehearsed(trusted=True) == [None, *both]


def test_what_a_supervisor_runs_on_is_named_by_its_vllm_release_and_its_python(monkeypatch):
    # A build's own suffix is not part of the release.
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.35.0+cpu"))
    assert supervisor.running_on() == f"vLLM 0.35.0, Python {sys.version_info.major}.{sys.version_info.minor}"


def test_unlisted_system_calls_are_refused_only_on_what_the_candidates_were_traced_on(monkeypatch, lines):
    monkeypatch.delenv(supervisor.SECCOMP_REFUSE_VARIABLE, raising=False)
    monkeypatch.setattr(supervisor, "running_on", lambda: confine.CANDIDATES_TRACED_ON)
    assert not supervisor.refuses_unlisted()
    assert lines == []
    monkeypatch.setenv(supervisor.SECCOMP_REFUSE_VARIABLE, "1")
    assert supervisor.refuses_unlisted()
    monkeypatch.setattr(supervisor, "running_on", lambda: "vLLM 0.0.0, Python 3.0")
    with pytest.raises(SystemExit) as ended:
        supervisor.refuses_unlisted()
    assert ended.value.code == 1
    assert confine.CANDIDATES_TRACED_ON in lines[-1] and "vLLM 0.0.0, Python 3.0" in lines[-1]


def test_workers_get_ids_of_their_own_only_from_a_supervisor_that_can_give_them(monkeypatch, lines, tmp_path):
    monkeypatch.delenv(ids.VARIABLE, raising=False)
    assert supervisor.unique_ids() is None
    assert lines == []

    def given_up() -> str:
        with pytest.raises(SystemExit) as ended:
            supervisor.unique_ids()
        assert ended.value.code == 1
        return lines[-1]

    monkeypatch.setenv(ids.VARIABLE, "1")
    assert "not a known value" in given_up()
    monkeypatch.setenv(ids.VARIABLE, ids.UNIQUE)
    monkeypatch.setenv(ids.HOME_VARIABLE, str(tmp_path / "absent"))
    assert "owner of the home directory cannot be read" in given_up()
    engine = (65534, 65534)
    monkeypatch.setattr(ids, "home_owner", lambda: engine)
    held = {ids.EFFECTIVE_SET: NEEDED_CAPABILITIES}
    monkeypatch.setattr(ids, "capabilities", lambda name: held.get(name, 0))
    monkeypatch.setattr(os, "getresuid", lambda: (65534,) * 3)
    assert "not as root" in given_up()
    monkeypatch.setattr(os, "getresuid", lambda: (ids.ROOT,) * 3)
    held[ids.EFFECTIVE_SET] = 0
    assert "CAP_SETUID" in given_up()
    # Every capability: more than the supervisor needs.
    held[ids.EFFECTIVE_SET] = (1 << 41) - 1
    assert "no use for" in given_up()
    held[ids.EFFECTIVE_SET] = NEEDED_CAPABILITIES
    assert supervisor.unique_ids() == engine
    assert f"{ids.VARIABLE}={ids.UNIQUE}" in lines[-1]


def test_a_worker_takes_its_own_id_right_after_the_one_file_it_writes(monkeypatch):
    steps = []

    class Taken(Exception):
        pass

    def become(identity, forker):
        steps.append(("become", identity, forker))
        raise Taken

    monkeypatch.setattr(signal, "signal", lambda number, handler: None)
    monkeypatch.setattr(confine, "die_with_parent", lambda number, parent: steps.append("die with the forker"))
    monkeypatch.setattr(supervisor.memory, "kill_first_when_memory_runs_out", lambda: steps.append("be killed first"))
    monkeypatch.setattr(ids, "become", become)
    monkeypatch.setattr(wire, "GATE_ADDRESS", f"\0no-gate-for-test-{os.getpid()}")
    options = SimpleNamespace(stage_times=False, pools=[])
    with pytest.raises(Taken):
        supervisor.work(None, -1, None, options, 4242, -1, 7000)
    assert steps == ["die with the forker", "be killed first", ("become", 7000, 4242)]
    # A worker that is given no id keeps the one it was forked with and goes on to the gate.
    steps.clear()
    with pytest.raises(ConnectionRefusedError):
        supervisor.work(None, -1, None, options, 4242, -1, None)
    assert steps == ["die with the forker", "be killed first"]


def started(monkeypatch, owner: tuple[int, int] | None) -> tuple[list, object]:
    """The steps of a supervisor's start with stand-ins for vLLM and for the forkers, and the ids its forkers get."""
    steps: list = []
    given = []

    def step(name: str, result=None):
        return lambda *_, **__: steps.append(name) or result

    class Rehearsal:
        def __init__(self, application, engine, core, serve_arguments, configuration) -> None:
            self.core = core

        async def serve(self, report: bool) -> None:
            steps.append("rehearse")

    engine = SimpleNamespace(vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1)))
    monkeypatch.setattr(sys, "argv", ["supervisor.py", "--", "/tinfoil/models/lab"])
    monkeypatch.setattr(supervisor, "unique_ids", lambda: owner)
    monkeypatch.setattr(ids, "act_as", lambda user, group: steps.append(("act as", user, group)))
    monkeypatch.setattr(ids, "act_as_root", lambda user, group: steps.append(("act as root", user, group)))
    served = SimpleNamespace(model="/tinfoil/models/lab", chat_template=None)
    monkeypatch.setattr(supervisor, "parse_serve_arguments", step("read the arguments", served))
    monkeypatch.setattr(confine, "lacking", lambda: [])
    monkeypatch.setattr(supervisor, "build_server", step("load", (None, engine, SimpleNamespace(engine_wait=0.0))))
    monkeypatch.setattr(supervisor, "http_configuration", lambda application, serve_arguments: None)
    monkeypatch.setattr(supervisor, "Rehearsal", Rehearsal)
    monkeypatch.setattr(supervisor, "make_serve", lambda configuration, core: None)
    monkeypatch.setattr(supervisor, "workers_are_killed_first", step("try a child", True))
    monkeypatch.setattr(supervisor, "prepare_memory", lambda: None)
    monkeypatch.setattr(supervisor.gc, "freeze", lambda: None)
    monkeypatch.setattr(wire, "WORKERS_ADDRESS", f"\0no-workers-for-test-{os.getpid()}-{owner}")
    monkeypatch.setattr(supervisor, "supervise", lambda listener, serve, options: given.append(options.worker_ids))
    supervisor.main()
    return steps, given[0]


def test_the_server_is_loaded_as_the_engines_user_and_forks_as_root(monkeypatch, lines):
    monkeypatch.delenv(supervisor.SECCOMP_REFUSE_VARIABLE, raising=False)
    steps, given = started(monkeypatch, (65534, 65533))
    assert steps == [
        ("act as", 65534, 65533),
        "read the arguments",
        "load",
        "rehearse",
        ("act as root", 65534, 65533),
        "try a child",
    ]
    assert isinstance(given, ids.Slices) and given.left == ids.WORKER_IDS
    steps, given = started(monkeypatch, None)
    assert steps == ["read the arguments", "load", "rehearse", "try a child"] and given is None


def reports(descriptor: int, report: struct.Struct, count: int) -> list[tuple]:
    """The next `count` reports of stand-in processes, or fewer if they do not come."""
    received = b""
    while len(received) < count * report.size and select.select([descriptor], [], [], REPORT_SECONDS)[0]:
        piece = os.read(descriptor, count * report.size - len(received))
        if not piece:
            break
        received += piece
    return list(report.iter_unpack(received[: len(received) - len(received) % report.size]))


def test_a_forker_gives_each_live_worker_an_id_of_its_own_and_gives_it_again_once_the_worker_is_reaped(
    monkeypatch, lines
):
    reported_read, reported_write = os.pipe()

    def work(listener, notify, serve, options, forker, sign, identity) -> int:
        os.write(reported_write, WORKER_REPORT.pack(os.getpid(), identity))
        signal.pause()
        return 0

    monkeypatch.setattr(supervisor, "work", work)
    options = SimpleNamespace(
        idle_workers=2,
        max_workers=2,
        asleep=life.ASLEEP_SECONDS,
        stuck=life.STUCK_SECONDS,
        deadline=REPORT_SECONDS,
        stage_times=False,
        id_pool=ids.Pool(range(7000, 7002)),
    )
    unheard = os.open(os.devnull, os.O_WRONLY)
    forker = os.fork()
    if forker == 0:
        try:
            supervisor.keep_workers(None, None, options, unheard)
        finally:
            os._exit(1)
    os.close(reported_write)
    try:
        alive_together = []
        for _ in range(3):
            workers = reports(reported_read, WORKER_REPORT, options.max_workers)
            alive_together.append(sorted(identity for _, identity in workers))
            # The forker has no id for another worker until it has reaped one of these.
            for worker, _ in workers:
                os.kill(worker, signal.SIGKILL)
    finally:
        os.kill(forker, signal.SIGTERM)
        os.waitpid(forker, 0)
        for descriptor in (reported_read, unheard):
            os.close(descriptor)
    assert alive_together == [[7000, 7001]] * 3


def test_every_forker_and_every_replacement_of_one_gets_ids_no_forker_had(monkeypatch, lines):
    reported_read, reported_write = os.pipe()

    def keep_workers(listener, serve, share, ready) -> None:
        own = sorted(share.id_pool.free)
        os.write(reported_write, FORKER_REPORT.pack(os.getpid(), own[0], len(own)))
        os.write(ready, supervisor.FORKER_READY)
        signal.pause()

    monkeypatch.setattr(supervisor, "keep_workers", keep_workers)
    options = argparse.Namespace(
        forkers=2,
        idle_workers=2,
        max_workers=5,
        ready_fd=None,
        workers_memory_mb=1,
        worker_ids=ids.Slices(range(9000, 9100)),
    )
    supervising = os.fork()
    if supervising == 0:
        try:
            supervisor.supervise(None, None, options)
        finally:
            os._exit(1)
    os.close(reported_write)
    try:
        started = reports(reported_read, FORKER_REPORT, options.forkers)
        if started:
            os.kill(started[0][0], signal.SIGKILL)
        started += reports(reported_read, FORKER_REPORT, 1)
    finally:
        os.kill(supervising, signal.SIGTERM)
        os.waitpid(supervising, 0)
        os.close(reported_read)
    stretches = [range(first, first + count) for _, first, count in started]
    # Two forkers share the five workers, and the replacement has as many ids as the forker that was ended.
    assert sorted(map(len, stretches[:2])) == [2, 3] and len(stretches) == 3 and len(stretches[2]) == len(stretches[0])
    given = [identity for stretch in stretches for identity in stretch]
    assert len(set(given)) == len(given) and set(given) <= set(range(9000, 9100))
