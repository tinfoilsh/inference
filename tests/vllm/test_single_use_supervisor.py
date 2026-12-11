"""Check what the supervisor does to itself before it forks workers."""

import asyncio
import os
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest
from single_use import confine, supervisor, wire

# Long enough to tell a worker that waits from one that gave up.
SILENCE_SECONDS = 0.3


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
