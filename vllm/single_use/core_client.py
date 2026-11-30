"""The engine client a request worker uses in place of vLLM's own."""

import asyncio
import time
from types import SimpleNamespace

import msgspec
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core_client import EngineCoreClient, _with_packed_prompt
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from single_use import wire


class WorkerCoreClient(EngineCoreClient):
    engine_ranks_managed = (0,)

    def __init__(self) -> None:
        self.supported_tasks: tuple[str, ...] = ()
        # What vLLM's front half reads of an engine client's resources. It asks
        # whether a stop was requested when the engine is gone; a worker's
        # never is.
        self.resources = SimpleNamespace(engine_dead=False, stop_requested=False)
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder(EngineCoreOutputs)
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.rehearsal: asyncio.Queue | None = None
        self.rehearsal_token_id = 0
        # How long the supervisor waited for the engine to start, for its log.
        self.engine_wait = 0.0
        # When the first engine request went to the gate and when the first
        # engine output came back, for the log of stage times.
        self.called_at: float | None = None
        self.sent_at: float | None = None
        self.first_output_at: float | None = None
        # The start of the request's token, which names it in that log.
        self.stage_id = ""

    def attach(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader, self.writer = reader, writer

    def bind(self, token: bytes) -> None:
        """Show the gate the sidecar's token for the request being served."""
        self.stage_id = token[: wire.STAGE_ID_LENGTH].decode(errors="replace")
        if self.writer is not None and not self.writer.is_closing():
            wire.write_frame(self.writer, wire.BIND, [token])

    def rehearse(self, token_id: int) -> None:
        """Answer every request with one token, with no engine involved."""
        self.rehearsal = asyncio.Queue()
        self.rehearsal_token_id = token_id

    def stop_rehearsing(self) -> None:
        self.rehearsal = None
        self.called_at = None
        self.stage_id = ""

    def shutdown(self, timeout: float | None = None) -> None:
        pass

    def dp_engines_running(self) -> bool:
        return False

    async def get_supported_tasks_async(self) -> tuple[str, ...]:
        return self.supported_tasks

    async def reset_mm_cache_async(self) -> None:
        pass

    async def is_sleeping_async(self) -> bool:
        return False

    async def get_output_async(self) -> EngineCoreOutputs:
        if self.rehearsal is not None:
            return await self.rehearsal.get()
        if self.reader is None:
            raise EngineDeadError()
        try:
            kind, parts = await wire.read_frame(self.reader)
        except (asyncio.IncompleteReadError, ConnectionError, wire.WireError):
            self.resources.engine_dead = True
            raise EngineDeadError() from None
        if kind != wire.OUTPUT:
            self.resources.engine_dead = True
            raise EngineDeadError()
        if self.first_output_at is None:
            self.first_output_at = time.monotonic()
        return self.decoder.decode(parts)

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        if self.rehearsal is not None:
            # Through the encoding a real request leaves in and a real answer
            # arrives in, so that this code has run as well.
            self.encoder.encode(_with_packed_prompt(request))
            answer = self.decoder.decode(self.encoder.encode(self._rehearsed_output(request)))
            self.rehearsal.put_nowait(answer)
            return
        if self.writer is None:
            raise EngineDeadError()
        wire.write_frame(self.writer, wire.ADD, self.encoder.encode(_with_packed_prompt(request)))
        try:
            await self.writer.drain()
        except ConnectionError:
            self.resources.engine_dead = True
            raise EngineDeadError() from None
        if self.sent_at is None:
            self.sent_at = time.monotonic()

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        if not request_ids or self.writer is None or self.writer.is_closing():
            return
        wire.write_frame(self.writer, wire.ABORT, [msgspec.msgpack.encode(list(request_ids))])

    def _rehearsed_output(self, request: EngineCoreRequest) -> EngineCoreOutputs:
        output = EngineCoreOutput(
            request_id=request.request_id,
            new_token_ids=[self.rehearsal_token_id],
            finish_reason=FinishReason.STOP,
        )
        return EngineCoreOutputs(outputs=[output])
