"""Check the relay that runs inside the model server."""

import asyncio
import inspect
import socket
from types import SimpleNamespace

import msgspec
import vllm.entrypoints.launchers.api_server.entry as entry
from handoff_requests import requests
from single_use import relay as relay_module
from single_use import wire
from single_use.relay import Relay, _Connection
from vllm.tasks import GENERATION_TASKS
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import AsyncMPClient, _with_packed_prompt
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

LOCAL_NAME = requests()["text"].request_id
MAX_TOKEN_ID = 99
VOCABULARY_SIZE = 90


def test_vllm_still_has_the_places_the_relay_hooks_into():
    assert "self.outputs_queue = asyncio.Queue" in inspect.getsource(AsyncMPClient.__init__)
    assert "outputs_queue.put_nowait(outputs)" in inspect.getsource(AsyncMPClient._ensure_output_queue_task)
    assert "await init_app_state(engine_client, app.state, args, supported_tasks)" in inspect.getsource(
        entry.build_and_serve
    )
    assert "self.logger_manager" in inspect.getsource(AsyncLLM.__init__)
    assert relay_module.GENERATION_TASKS == GENERATION_TASKS


class FakeCore:
    def __init__(self) -> None:
        self.outputs_queue = asyncio.Queue()
        self.added, self.aborted = [], []

    async def add_request_async(self, request) -> None:
        self.added.append(request)

    async def abort_requests_async(self, names) -> None:
        self.aborted.extend(names)


class FakeLogger:
    def __init__(self) -> None:
        self.generated = 0
        self.finished = 0

    def record(self, engine_idx, scheduler_stats, iteration_stats) -> None:
        self.generated += iteration_stats.num_generation_tokens
        self.finished += len(iteration_stats.finished_requests)


def fake_engine(max_model_len: int = 4096) -> SimpleNamespace:
    cache = SimpleNamespace(num_gpu_blocks=7, block_size=16)
    model = SimpleNamespace(
        max_model_len=max_model_len,
        max_logprobs=20,
        get_vocab_size=lambda: VOCABULARY_SIZE,
    )
    return SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=model, cache_config=cache),
        model_config=model,
        renderer=SimpleNamespace(tokenizer=SimpleNamespace(max_token_id=MAX_TOKEN_ID)),
        engine_core=FakeCore(),
        logger_manager=FakeLogger(),
    )


async def connect(relay: Relay, number: int):
    """Return a worker's end of a new relay connection."""
    ours, theirs = socket.socketpair()
    _, connection = await asyncio.get_running_loop().create_unix_connection(
        lambda: _Connection(relay, number), sock=theirs
    )
    return *await asyncio.open_unix_connection(sock=ours), connection.served


def add_frame(name: str = "text", **changes) -> list[bytes]:
    request = requests()[name]
    for field, value in changes.items():
        setattr(request, field, value)
    return MsgpackEncoder().encode(_with_packed_prompt(request))


async def send(writer, kind: int, parts) -> None:
    wire.write_frame(writer, kind, parts)
    await writer.drain()
    await asyncio.sleep(0.05)


async def until(condition) -> None:
    """Wait for something the relay does on its own time."""
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


def output(name: str, finish: FinishReason | None = None) -> EngineCoreOutputs:
    return EngineCoreOutputs(outputs=[EngineCoreOutput(request_id=name, new_token_ids=[5], finish_reason=finish)])


def test_a_worker_gets_its_own_outputs_under_its_own_names():
    async def scenario():
        engine = fake_engine()
        relay = Relay(engine, ("generate",))
        relay.tap()
        reader, writer, _ = await connect(relay, 1)
        wire.write_frame(writer, wire.ADD, add_frame())
        await writer.drain()
        await asyncio.sleep(0.05)
        (added,) = engine.engine_core.added
        assert added.request_id == added.external_req_id == f"1-{LOCAL_NAME}"

        engine.engine_core.outputs_queue.put_nowait(output(added.request_id))
        engine.engine_core.outputs_queue.put_nowait(output("somebody-else"))
        engine.engine_core.outputs_queue.put_nowait(output(added.request_id, FinishReason.STOP))
        received = []
        for _ in range(2):
            kind, parts = await asyncio.wait_for(wire.read_frame(reader), 5)
            assert kind == wire.OUTPUT
            received += MsgpackDecoder(EngineCoreOutputs).decode(parts).outputs
        assert [item.request_id for item in received] == [LOCAL_NAME, LOCAL_NAME]
        assert received[1].finish_reason == FinishReason.STOP
        # The server's own consumer still sees every batch.
        assert engine.engine_core.outputs_queue.qsize() == 3
        assert (engine.logger_manager.generated, engine.logger_manager.finished) == (2, 1)
        assert not relay.requests

    asyncio.run(scenario())


def test_a_worker_cannot_abort_what_it_did_not_start():
    async def scenario():
        engine = fake_engine()
        relay = Relay(engine, ("generate",))
        relay.tap()
        _, first_writer, _ = await connect(relay, 1)
        _, second_writer, _ = await connect(relay, 2)
        wire.write_frame(first_writer, wire.ADD, add_frame())
        await first_writer.drain()
        await asyncio.sleep(0.05)
        for name in (LOCAL_NAME, f"1-{LOCAL_NAME}"):
            wire.write_frame(second_writer, wire.ABORT, [msgspec.msgpack.encode([name])])
        await second_writer.drain()
        await asyncio.sleep(0.05)
        assert engine.engine_core.aborted == []
        wire.write_frame(first_writer, wire.ABORT, [msgspec.msgpack.encode([LOCAL_NAME])])
        await first_writer.drain()
        await asyncio.sleep(0.05)
        assert engine.engine_core.aborted == [f"1-{LOCAL_NAME}"]

    asyncio.run(scenario())


def test_closing_a_connection_aborts_what_it_left_running():
    async def scenario():
        engine = fake_engine()
        relay = Relay(engine, ("generate",))
        relay.tap()
        _, writer, task = await connect(relay, 3)
        wire.write_frame(writer, wire.ADD, add_frame())
        await writer.drain()
        await asyncio.sleep(0.05)
        writer.close()
        await asyncio.wait_for(task, 5)
        assert engine.engine_core.aborted == [f"3-{LOCAL_NAME}"]
        assert not relay.requests

    asyncio.run(scenario())


def test_the_greeting_reports_what_the_gate_needs():
    async def scenario():
        relay = Relay(fake_engine(), ("generate",))
        reader, writer, _ = await connect(relay, 1)
        wire.write_frame(writer, wire.HELLO)
        kind, parts = await asyncio.wait_for(wire.read_frame(reader), 5)
        described = msgspec.msgpack.decode(parts[0])
        assert kind == wire.HELLO
        assert described["vocabulary_size"] == VOCABULARY_SIZE
        assert described["max_banned_sequences"] > 0 and described["max_banned_tokens"] > 0
        assert described["regex_constraints"] is True
        assert described["output_cap_bytes"] == relay.output_cap
        scored = (described["scored_entry_bytes"], described["scored_position_bytes"])
        assert scored == (relay_module.SCORED_ENTRY_BYTES, relay_module.SCORED_POSITION_BYTES)
        assert (described["max_model_len"], described["max_token_id"]) == (4096, MAX_TOKEN_ID)
        assert described["supported_tasks"] == ["generate"]
        assert described["cache"]["num_gpu_blocks"] == 7

    asyncio.run(scenario())


def test_the_relay_says_why_it_closed_a_connection(capfd):
    async def scenario():
        relay = Relay(fake_engine(), ("generate",))
        _, writer, served = await connect(relay, 1)
        # A frame only the relay sends.
        wire.write_frame(writer, wire.OUTPUT, [b"x"])
        await asyncio.wait_for(served, 5)
        writer.close()

    asyncio.run(scenario())
    assert "closing a hand-off connection: " in capfd.readouterr().err


def test_a_session_takes_turns_until_its_last_and_is_aborted_with_its_connection():
    async def scenario():
        engine = fake_engine()
        relay = Relay(engine, ("generate", "realtime"))
        relay.tap()
        reader, writer, task = await connect(relay, 1)
        for _ in range(3):
            await send(writer, wire.ADD, add_frame(resumable=True))
        assert len(engine.engine_core.added) == 3
        # A turn finishes; the session is still the connection's to end.
        engine.engine_core.outputs_queue.put_nowait(output(f"1-{LOCAL_NAME}", FinishReason.STOP))
        await asyncio.wait_for(wire.read_frame(reader), 5)
        assert f"1-{LOCAL_NAME}" in relay.requests
        writer.close()
        await asyncio.wait_for(task, 5)
        assert engine.engine_core.aborted == [f"1-{LOCAL_NAME}"]
        assert not relay.requests

    asyncio.run(scenario())


def test_a_connection_adds_more_requests_to_a_model_that_only_pools():
    async def most(tasks, name: str) -> int:
        engine = fake_engine()
        _, writer, served = await connect(Relay(engine, tasks), 1)
        request, encoder = requests()[name], MsgpackEncoder()
        for index in range(relay_module.MAX_POOLING_REQUESTS + 1):
            request.request_id = f"request-{index}"
            wire.write_frame(writer, wire.ADD, encoder.encode(_with_packed_prompt(request)))
        await asyncio.wait_for(served, 30)
        writer.close()
        return len(engine.engine_core.added)

    assert asyncio.run(most(("generate",), "text")) == relay_module.MAX_CONNECTION_REQUESTS
    assert asyncio.run(most(("generate", "classify"), "pooling")) == relay_module.MAX_CONNECTION_REQUESTS
    assert asyncio.run(most(("embed",), "pooling")) == relay_module.MAX_POOLING_REQUESTS


def unread(numbers, cap: int) -> tuple[list, list]:
    """Send a one-part frame on a connection that may leave `cap` bytes unread; return what was written and cut."""
    written, cut = [], []
    connection = _Connection.__new__(_Connection)
    connection.relay = SimpleNamespace(output_cap=cap)
    connection.watch = None
    connection.transport = SimpleNamespace(
        get_write_buffer_size=lambda: 0, write=written.append, abort=lambda: cut.append(True)
    )
    connection.send(wire.OUTPUT, [numbers])
    return written, cut


def test_output_left_unread_is_counted_in_bytes():
    # Eight numbers of eight bytes each: more bytes than the limit, fewer items.
    numbers = memoryview(bytes(64)).cast("Q")
    written, cut = unread(numbers, numbers.nbytes - 1)
    assert cut and not written
    written, cut = unread(numbers, numbers.nbytes)
    assert written and not cut


def test_a_worker_that_stops_reading_loses_its_queue_and_its_requests():
    piece = bytes(1 << 20)

    async def scenario():
        engine = fake_engine()
        relay = Relay(engine, ("generate",))
        relay.output_cap = 4 * len(piece)
        ours, theirs = socket.socketpair()
        _, connection = await asyncio.get_running_loop().create_unix_connection(
            lambda: _Connection(relay, 1), sock=theirs
        )
        _, writer = await asyncio.open_unix_connection(sock=ours)
        await send(writer, wire.ADD, add_frame())
        # Nothing is read at the other end, so these pile up here.
        for _ in range(8):
            connection.send(wire.OUTPUT, [piece])
        await until(lambda: connection.served.done())
        assert connection.transport.get_write_buffer_size() == 0
        assert engine.engine_core.aborted == [f"1-{LOCAL_NAME}"]
        writer.close()

    asyncio.run(scenario())


def test_the_room_for_unread_output_follows_the_model():
    def cap(max_model_len: int, tasks=("generate",)) -> int:
        return Relay(fake_engine(max_model_len), tasks).output_cap

    position = (20 + 1) * relay_module.SCORED_ENTRY_BYTES + relay_module.SCORED_POSITION_BYTES
    assert cap(4096) == relay_module.MIN_QUEUED_OUTPUT_BYTES
    assert cap(1 << 18) == 2 * (1 << 18) * position
    assert cap(1 << 21) == relay_module.MAX_QUEUED_OUTPUT_BYTES
    # A model that pools a text into one vector answers in a small frame.
    assert cap(1 << 18, ("embed",)) == relay_module.MIN_QUEUED_OUTPUT_BYTES


def test_the_scores_of_a_prompt_take_what_the_relay_counts():
    import torch
    from vllm.v1.outputs import LogprobsTensors

    # The element types vLLM gives the three tensors.
    made = inspect.getsource(LogprobsTensors.empty_cpu)
    assert made.count("dtype=torch.int32") == 1 and made.count("dtype=torch.float32") == 1
    assert "selected_token_ranks = logprob_token_ids.new_empty(" in made
    positions, scored = 300, 20
    ids = torch.zeros((positions, scored + 1), dtype=torch.int32)
    scores = LogprobsTensors(ids, ids.to(torch.float32), ids.new_zeros(positions))
    output = EngineCoreOutput(request_id="a", new_token_ids=[5], new_prompt_logprobs_tensors=scores)
    frame = sum(memoryview(part).nbytes for part in MsgpackEncoder().encode(EngineCoreOutputs(outputs=[output])))
    counted = positions * ((scored + 1) * relay_module.SCORED_ENTRY_BYTES + relay_module.SCORED_POSITION_BYTES)
    # The message around the tensors is small beside them.
    assert counted <= frame <= counted + 1024


def stalled(monkeypatch, frames: int, reads: bool) -> bool:
    """Whether a connection sent `frames` frames larger than a socket takes at once is cut off."""
    wait = 0.05
    monkeypatch.setattr(relay_module, "STALLED_OUTPUT_SECONDS", wait)
    piece = bytes(1 << 20)

    async def scenario() -> bool:
        engine = fake_engine()
        relay = Relay(engine, ("generate",))
        ours, theirs = socket.socketpair()
        _, connection = await asyncio.get_running_loop().create_unix_connection(
            lambda: _Connection(relay, 1), sock=theirs
        )
        # A stream that is not read from takes a little and then stops.
        reader, writer = await asyncio.open_unix_connection(sock=ours)
        for _ in range(frames):
            connection.send(wire.OUTPUT, [piece])
        if reads:
            for _ in range(frames):
                await asyncio.wait_for(wire.read_frame(reader), 5)
        await asyncio.sleep(4 * wait)
        cut = connection.transport.is_closing()
        writer.close()
        return cut

    return asyncio.run(scenario())


def test_a_worker_that_leaves_frames_waiting_is_cut_off(monkeypatch):
    assert stalled(monkeypatch, frames=3, reads=False)


def test_a_worker_with_one_frame_waiting_is_left_alone(monkeypatch):
    assert not stalled(monkeypatch, frames=1, reads=False)


def test_a_worker_that_reads_is_left_alone(monkeypatch):
    assert not stalled(monkeypatch, frames=3, reads=True)
