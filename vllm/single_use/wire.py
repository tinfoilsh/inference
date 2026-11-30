"""Framing for the messages between request workers, the gate and the engine."""

import asyncio
import os
import socket
import struct
from collections.abc import Sequence

HELLO = 1
ADD = 2
ABORT = 3
OUTPUT = 4
ERROR = 5
BIND = 6

GATE_ADDRESS = "\0tinfoil-single-use-gate"
ENGINE_ADDRESS = "\0tinfoil-single-use-engine"
WORKERS_ADDRESS = "\0tinfoil-single-use-workers"
# The request header that carries the sidecar's token, as ASGI spells it.
HANDOFF_TOKEN_HEADER = b"x-tinfoil-handoff"

# With this set to "1", each part of the serving path logs where a request's
# time went on its side, one line per request.
STAGE_TIMES_VARIABLE = "SIDECAR_LOG_STAGE_TIMES"
# How much of a request's token names it in those lines.
STAGE_ID_LENGTH = 8

MAX_PARTS = 4096
MAX_FRAME_BYTES = 1 << 30

_HEAD = struct.Struct("<BxxxI")
_LENGTH = struct.Struct("<Q")

Part = bytes | bytearray | memoryview


class WireError(Exception):
    pass


def logs_stage_times() -> bool:
    return os.environ.get(STAGE_TIMES_VARIABLE) == "1"


def encode_head(kind: int, parts: Sequence[Part]) -> bytes:
    lengths = b"".join(_LENGTH.pack(memoryview(part).nbytes) for part in parts)
    return _HEAD.pack(kind, len(parts)) + lengths


def _part_count(head: bytes) -> int:
    _, count = _HEAD.unpack(head)
    if count > MAX_PARTS:
        raise WireError("frame has too many parts")
    return count


def _part_sizes(head: bytes, lengths: bytes) -> tuple[int, list[int]]:
    kind, _ = _HEAD.unpack(head)
    sizes = [size for (size,) in _LENGTH.iter_unpack(lengths)]
    if sum(sizes) > MAX_FRAME_BYTES:
        raise WireError("frame is too large")
    return kind, sizes


def send_frame(connection: socket.socket, kind: int, parts: Sequence[Part] = ()) -> None:
    connection.sendall(encode_head(kind, parts))
    for part in parts:
        connection.sendall(part)


def _receive_exactly(connection: socket.socket, size: int) -> bytearray:
    received = bytearray(size)
    view, filled = memoryview(received), 0
    while filled < size:
        count = connection.recv_into(view[filled:])
        if count == 0:
            raise WireError("connection closed inside a frame")
        filled += count
    return received


def receive_frame(connection: socket.socket) -> tuple[int, list[bytearray]]:
    head = bytes(_receive_exactly(connection, _HEAD.size))
    lengths = bytes(_receive_exactly(connection, _part_count(head) * _LENGTH.size))
    kind, sizes = _part_sizes(head, lengths)
    return kind, [_receive_exactly(connection, size) for size in sizes]


def write_frame(writer: asyncio.StreamWriter | asyncio.WriteTransport, kind: int, parts: Sequence[Part] = ()) -> int:
    """Write a frame and return how many bytes it took."""
    head = encode_head(kind, parts)
    writer.write(head)
    written = len(head)
    for part in parts:
        # As bytes, whatever the part's own shape: a transport counts what
        # it has queued by the length of each piece.
        piece = memoryview(part).cast("B")
        writer.write(piece)
        written += piece.nbytes
    return written


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, list[bytes]]:
    head = await reader.readexactly(_HEAD.size)
    lengths = await reader.readexactly(_part_count(head) * _LENGTH.size)
    kind, sizes = _part_sizes(head, lengths)
    return kind, [await reader.readexactly(size) for size in sizes]


class FrameReceiver(asyncio.BufferedProtocol):
    """The end of a connection that receives frames, as an asyncio protocol."""

    def __init__(self) -> None:
        self.transport: asyncio.Transport | None = None
        self._frames: asyncio.Queue = asyncio.Queue()
        self._reading = True
        self._ended = False
        self._head = b""
        self._kind = 0
        self._sizes: list[int] | None = None
        self._parts: list[bytearray] = []
        self._expect(_HEAD.size)

    def _expect(self, size: int) -> None:
        self._piece = bytearray(size)
        self._view = memoryview(self._piece)
        self._filled = 0

    def connection_made(self, transport) -> None:
        self.transport = transport

    def get_buffer(self, sizehint: int) -> memoryview:
        return self._view[self._filled :]

    def buffer_updated(self, count: int) -> None:
        self._filled += count
        if self._filled < len(self._piece):
            return
        try:
            self._piece_complete()
        except WireError:
            self.transport.close()

    def _piece_complete(self) -> None:
        if not self._head:
            self._head = bytes(self._piece)
            count = _part_count(self._head)
            if count:
                self._expect(count * _LENGTH.size)
                return
            self._kind, self._sizes = _part_sizes(self._head, b"")
        elif self._sizes is None:
            self._kind, self._sizes = _part_sizes(self._head, bytes(self._piece))
        else:
            self._parts.append(self._piece)
        # An empty part takes no reading.
        while len(self._parts) < len(self._sizes) and self._sizes[len(self._parts)] == 0:
            self._parts.append(bytearray())
        if len(self._parts) < len(self._sizes):
            self._expect(self._sizes[len(self._parts)])
            return
        self._frames.put_nowait((self._kind, self._parts))
        self._head, self._sizes, self._parts = b"", None, []
        self._expect(_HEAD.size)
        self._reading = False
        self.transport.pause_reading()

    def eof_received(self) -> bool:
        self._end()
        return False

    def connection_lost(self, error: Exception | None) -> None:
        self._end()

    def _end(self) -> None:
        if not self._ended:
            self._ended = True
            self._frames.put_nowait(None)

    async def receive(self) -> tuple[int, list[bytearray]]:
        """Return the next frame. Raises ConnectionError once the connection has ended."""
        if not self._reading and not self._ended:
            self._reading = True
            self.transport.resume_reading()
        frame = await self._frames.get()
        if frame is None:
            self._frames.put_nowait(None)
            raise ConnectionResetError("the connection has ended")
        return frame
