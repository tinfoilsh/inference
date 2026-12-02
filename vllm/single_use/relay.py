"""Carry engine requests from the gate to the engine, and outputs back."""

import asyncio
import itertools
import sys
import time

import msgspec
from single_use import wire

# A worker that stops reading is cut off once this much is queued for it:
# twice the largest frame an answer of this model can be, within these bounds.
MIN_QUEUED_OUTPUT_BYTES = 16 << 20
MAX_QUEUED_OUTPUT_BYTES = 256 << 20
# What the largest frame is made of: an id and a score per scored token, the
# rank of the token at each position, and each number of a pooled vector.
SCORED_ENTRY_BYTES = 8
SCORED_POSITION_BYTES = 4
POOLED_NUMBER_BYTES = 4
TOKEN_POOLING_TASKS = ("token_classify", "token_embed")
# A worker that has more than one frame waiting and takes none of it for this
# long is cut off too. The gate gives a worker as long to start on a frame.
STALLED_OUTPUT_SECONDS = 10.0
# Most requests one connection may add. A request for several sequences is
# one engine request per sequence.
MAX_CONNECTION_REQUESTS = 256
# The same for a model that only pools, which answers each in one pass.
MAX_POOLING_REQUESTS = 2048
GENERATION_TASKS = ("generate", "transcription", "realtime")
REGEX_SWITCH = "VLLM_DISABLE_STRUCTURED_OUTPUT_REGEX"


def say(line: str) -> None:
    """Write a line to the server's log, where every logger but vLLM's own shows errors only."""
    print(line, file=sys.stderr, flush=True)


class Refused(Exception):
    """An engine request the gate should not have forwarded."""


class _Request:
    """What the relay keeps about a running request, for metrics."""

    def __init__(self, owner: "_Connection", name: str, request, stats) -> None:
        self.owner = owner
        self.name = name
        self.stats = stats
        self.prompt_tokens = 0 if request.prompt_token_ids is None else len(request.prompt_token_ids)
        self.max_tokens = None if request.sampling_params is None else request.sampling_params.max_tokens
        self.prefilling = True
        self.cached_tokens = 0
        # When the request reached the relay and when the engine had it, for
        # the log of stage times.
        self.arrived = self.passed_on = time.monotonic()


class _Connection(wire.FrameReceiver):
    def __init__(self, relay: "Relay", number: int) -> None:
        super().__init__()
        self.relay = relay
        self.prefix = f"{number}-"
        self.served: asyncio.Task | None = None
        # Every request this connection has added, and the ones among them
        # that are sessions still waiting for a turn.
        self.added: set[str] = set()
        self.sessions: set[str] = set()
        # The size of the last frame written, and the watch on what is queued
        # while anything is: what was queued when it last looked.
        self.last_frame = 0
        self.watch: asyncio.TimerHandle | None = None
        self.watched = 0

    def connection_made(self, transport) -> None:
        super().connection_made(transport)
        self.served = asyncio.get_running_loop().create_task(self.serve())
        self.relay.connections.add(self)

    async def serve(self) -> None:
        relay = self.relay
        try:
            while True:
                kind, parts = await self.receive()
                if kind == wire.HELLO:
                    self.send(wire.HELLO, [relay.hello])
                elif kind == wire.ADD:
                    await self.add(parts)
                elif kind == wire.ABORT:
                    await self.abort(msgspec.msgpack.decode(parts[0], type=list[str]))
                else:
                    raise wire.WireError(f"unexpected frame type {kind}")
        except ConnectionError:
            pass
        except Exception as error:
            # The gate only forwards what it checked, so this is a mismatch
            # between the gate and this vLLM.
            say(f"closing a hand-off connection: {error!r}")
        finally:
            await self.close()

    async def add(self, parts: list[bytes]) -> None:
        relay = self.relay
        arrived = time.monotonic()
        request = relay.decoder.decode(parts)
        local_name = request.request_id
        name = self.prefix + local_name
        if name in self.added:
            # The engine takes a second request under a known id as the next
            # turn of a session.
            if not request.resumable:
                self.sessions.discard(name)
        else:
            if len(self.added) >= relay.connection_requests:
                raise Refused("too many requests on one connection")
            self.added.add(name)
            if request.resumable:
                self.sessions.add(name)
            relay.requests[name] = _Request(self, local_name, request, relay.new_stats(request))
        request.request_id = request.external_req_id = name
        await relay.engine.engine_core.add_request_async(request)
        if name in relay.requests:
            relay.requests[name].arrived, relay.requests[name].passed_on = arrived, time.monotonic()

    async def abort(self, names: list[str]) -> None:
        mine = [self.prefix + name for name in names if self.prefix + name in self.added]
        for name in mine:
            self.sessions.discard(name)
            self.relay.requests.pop(name, None)
        if mine:
            await self.relay.engine.engine_core.abort_requests_async(mine)

    async def close(self) -> None:
        """Abort everything the connection ever added, which includes sessions that wait between turns."""
        names, self.added, self.sessions = list(self.added), set(), set()
        for name in names:
            self.relay.requests.pop(name, None)
        self.relay.connections.discard(self)
        if self.watch is not None:
            self.watch.cancel()
            self.watch = None
        self.transport.close()
        if names:
            await self.relay.engine.engine_core.abort_requests_async(names)

    def deliver(self, outputs) -> None:
        if not self.transport.is_closing():
            self.send(wire.OUTPUT, self.relay.encoder.encode(outputs))

    def send(self, kind: int, parts) -> None:
        """Write a frame, unless the other end has left too much unread."""
        frame = sum(memoryview(part).nbytes for part in parts)
        if self.transport.get_write_buffer_size() + frame > self.relay.output_cap:
            # Not close(), which would keep what is queued until it is read.
            self.transport.abort()
            return
        self.last_frame = wire.write_frame(self.transport, kind, parts)
        if self.watch is None and self.transport.get_write_buffer_size() > 0:
            self.look_again()

    def look_again(self) -> None:
        self.watched = self.transport.get_write_buffer_size()
        self.watch = asyncio.get_running_loop().call_later(STALLED_OUTPUT_SECONDS, self.look)

    def look(self) -> None:
        """Cut the connection off if more than one frame waits and none of what waited before was taken."""
        self.watch = None
        queued = self.transport.get_write_buffer_size()
        if queued == 0 or self.transport.is_closing():
            return
        if queued >= self.watched and queued > self.last_frame:
            self.transport.abort()
            return
        self.look_again()


class Relay:
    def __init__(self, engine, supported_tasks) -> None:
        from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
        from vllm.v1.metrics.stats import IterationStats, LoRARequestStates, RequestStateStats
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        self.engine = engine
        self.outputs_type = EngineCoreOutputs
        self.iteration_stats_type = IterationStats
        self.request_stats_type = RequestStateStats
        self.no_lora = LoRARequestStates()
        self.decoder = MsgpackDecoder(EngineCoreRequest)
        self.encoder = MsgpackEncoder()
        self.requests: dict[str, _Request] = {}
        # The open connections; each one's task is kept alive from here.
        self.connections: set[_Connection] = set()
        self.numbers = itertools.count(1)
        self.generates = any(task in GENERATION_TASKS for task in supported_tasks)
        self.pooling_tasks = [task for task in supported_tasks if task not in GENERATION_TASKS]
        self.connection_requests = MAX_CONNECTION_REQUESTS if self.generates else MAX_POOLING_REQUESTS
        self.output_cap = min(max(2 * self.largest_frame(), MIN_QUEUED_OUTPUT_BYTES), MAX_QUEUED_OUTPUT_BYTES)
        self.hello = msgspec.msgpack.encode(self.describe(supported_tasks))
        self.log_stages = wire.logs_stage_times()

    def largest_frame(self) -> int:
        """The most bytes one frame of an answer of this model can take."""
        model = self.engine.vllm_config.model_config
        largest = 0
        if self.generates:
            scored = model.max_logprobs if model.max_logprobs >= 0 else model.get_vocab_size()
            largest = model.max_model_len * ((scored + 1) * SCORED_ENTRY_BYTES + SCORED_POSITION_BYTES)
        if any(task in TOKEN_POOLING_TASKS for task in self.pooling_tasks):
            largest = max(largest, model.max_model_len * model.get_hidden_size() * POOLED_NUMBER_BYTES)
        return largest

    def describe(self, supported_tasks) -> dict:
        """What a worker needs to know that only the started engine knows."""
        import vllm.envs as envs

        config = self.engine.vllm_config
        cache = config.cache_config
        tokenizer = self.engine.renderer.tokenizer
        return {
            "supported_tasks": list(supported_tasks),
            "max_model_len": config.model_config.max_model_len,
            "max_token_id": tokenizer.max_token_id,
            # The width of the logits, which can be less than the number of
            # token ids the tokenizer knows.
            "vocabulary_size": config.model_config.get_vocab_size(),
            # What this relay holds for a connection that has not read it,
            # and what the scores of a prompt take of that.
            "output_cap_bytes": self.output_cap,
            "scored_entry_bytes": SCORED_ENTRY_BYTES,
            "scored_position_bytes": SCORED_POSITION_BYTES,
            "max_banned_sequences": envs.VLLM_MAX_NUM_BAD_WORDS,
            "max_banned_tokens": envs.VLLM_MAX_BAD_WORDS_TOTAL_TOKENS,
            "regex_constraints": not getattr(envs, REGEX_SWITCH, False),
            "cache": {
                name: getattr(cache, name, None)
                for name in (
                    "num_gpu_blocks",
                    "block_size",
                    "mamba_block_size",
                    "kv_cache_size_tokens",
                    "kv_cache_max_concurrency",
                    "effective_attention_block_size",
                )
            },
        }

    def new_stats(self, request):
        return self.request_stats_type(arrival_time=request.arrival_time)

    def tap(self) -> None:
        """Copy each worker's engine outputs to its connection as they arrive."""
        queued = self.engine.engine_core.outputs_queue
        put_nowait = queued.put_nowait

        def dispatch_and_put(outputs) -> None:
            if isinstance(outputs, self.outputs_type):
                if self.requests and outputs.outputs:
                    self.dispatch(outputs)
            else:
                self.engine_failed()
            put_nowait(outputs)

        queued.put_nowait = dispatch_and_put

    def engine_failed(self) -> None:
        for request in list(self.requests.values()):
            request.owner.transport.close()
        self.requests.clear()

    def dispatch(self, outputs) -> None:
        batches: dict[_Connection, list] = {}
        iteration = self.iteration_stats_type()
        for output in outputs.outputs:
            request = self.requests.get(output.request_id)
            if request is None:
                continue
            self.account(request, output, outputs.timestamp, iteration)
            batches.setdefault(request.owner, []).append(msgspec.structs.replace(output, request_id=request.name))
            # A session's turn finishes; the session stays until its last.
            if output.finish_reason is not None and output.request_id not in request.owner.sessions:
                del self.requests[output.request_id]
        for owner, batch in batches.items():
            owner.deliver(
                self.outputs_type(
                    engine_index=outputs.engine_index,
                    outputs=batch,
                    timestamp=outputs.timestamp,
                    weight_version=outputs.weight_version,
                )
            )
        if batches and self.engine.logger_manager is not None:
            self.engine.logger_manager.record(
                engine_idx=outputs.engine_index, scheduler_stats=None, iteration_stats=iteration
            )

    def account(self, request: _Request, output, timestamp: float, iteration) -> None:
        """Count one output the way vLLM's output processor would."""
        iteration.update_from_output(output, timestamp, request.prefilling, request.stats, self.no_lora, None)
        if request.prefilling:
            if output.prefill_stats is not None:
                request.cached_tokens = output.prefill_stats.num_cached_tokens
            request.prefilling = False
            if self.log_stages:
                say(
                    f"stage times: relay to_engine_ms={1000 * (request.passed_on - request.arrived):.2f} "
                    f"first_output_ms={1000 * (time.monotonic() - request.passed_on):.2f}"
                )
        if output.finish_reason is not None:
            iteration.update_from_finished_request(
                finish_reason=output.finish_reason,
                request_id=output.request_id,
                num_prompt_tokens=request.prompt_tokens,
                max_tokens_param=request.max_tokens,
                req_stats=request.stats,
                num_cached_tokens=request.cached_tokens,
            )

    async def start(self) -> None:
        self.tap()

        loop = asyncio.get_running_loop()
        self.server = await loop.create_unix_server(
            lambda: _Connection(self, next(self.numbers)), path=wire.ENGINE_ADDRESS
        )
