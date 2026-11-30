"""Check the frame format the workers, the gate and the engine share."""

import asyncio
import fcntl
import socket
import struct
import termios

import pytest
from single_use import wire


def test_frames_round_trip_over_a_socket():
    sender, receiver = socket.socketpair()
    parts = [b"\x01\x02", b"", bytes(70000)]
    wire.send_frame(sender, wire.ADD, parts)
    kind, received = wire.receive_frame(receiver)
    assert kind == wire.ADD
    assert [bytes(part) for part in received] == parts


def test_a_frame_with_too_many_parts_is_refused():
    sender, receiver = socket.socketpair()
    sender.sendall(struct.pack("<BxxxI", wire.ADD, wire.MAX_PARTS + 1))
    with pytest.raises(wire.WireError):
        wire.receive_frame(receiver)


def test_a_frame_that_is_too_large_is_refused():
    sender, receiver = socket.socketpair()
    sender.sendall(struct.pack("<BxxxIQ", wire.ADD, 1, wire.MAX_FRAME_BYTES + 1))
    with pytest.raises(wire.WireError):
        wire.receive_frame(receiver)


def test_a_connection_closed_inside_a_frame_is_an_error():
    sender, receiver = socket.socketpair()
    sender.sendall(struct.pack("<BxxxIQ", wire.ADD, 1, 8) + b"\x00")
    sender.close()
    with pytest.raises(wire.WireError):
        wire.receive_frame(receiver)


async def receiving(sender: socket.socket, receiver: socket.socket) -> wire.FrameReceiver:
    _, protocol = await asyncio.get_running_loop().create_unix_connection(wire.FrameReceiver, sock=receiver)
    return protocol


def test_a_receiver_takes_frames_one_at_a_time():
    async def scenario():
        sender, receiver = socket.socketpair()
        protocol = await receiving(sender, receiver)
        frames = [
            (wire.HELLO, []),
            (wire.ADD, [b"\x01\x02", b"", bytes(range(256)) * 4096, b""]),
            (wire.ABORT, [b"", b"\x03"]),
        ]

        def send() -> None:
            for kind, parts in frames:
                wire.send_frame(sender, kind, parts)

        # The sender runs ahead as far as the socket lets it.
        sending = asyncio.create_task(asyncio.to_thread(send))
        for kind, parts in frames:
            received_kind, received = await asyncio.wait_for(protocol.receive(), 5)
            assert (received_kind, [bytes(part) for part in received]) == (kind, parts)
        await asyncio.wait_for(sending, 5)
        sender.close()
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(protocol.receive(), 5)
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(protocol.receive(), 5)

    asyncio.run(scenario())


def unread(connection: socket.socket) -> int:
    """The number of bytes a socket holds for its reader."""
    return struct.unpack("i", fcntl.ioctl(connection, termios.FIONREAD, bytes(struct.calcsize("i"))))[0]


async def paused(protocol: wire.FrameReceiver) -> None:
    """Return once the receiver has stopped reading."""
    while protocol.transport.is_reading():
        await asyncio.sleep(0)


def test_a_receiver_reads_one_frame_ahead_and_no_further():
    async def scenario():
        sender, receiver = socket.socketpair()
        frames = [
            (wire.HELLO, []),
            (wire.ADD, [b"\x01\x02", b""]),
            (wire.ABORT, [b"", b"\x03"]),
            (wire.ADD, [b"\x04"]),
        ]
        ends = []
        for kind, parts in frames:
            wire.send_frame(sender, kind, parts)
            ends.append(unread(receiver))
        protocol = await receiving(sender, receiver)
        await asyncio.wait_for(paused(protocol), 5)
        assert unread(receiver) == ends[-1] - ends[0]
        for (kind, parts), ahead in zip(frames, ends[1:]):
            received_kind, received = await asyncio.wait_for(protocol.receive(), 5)
            assert (received_kind, [bytes(part) for part in received]) == (kind, parts)
            await asyncio.wait_for(paused(protocol), 5)
            assert unread(receiver) == ends[-1] - ahead

    asyncio.run(scenario())


@pytest.mark.parametrize("loop_module", ("asyncio", "uvloop"))
def test_what_a_transport_has_queued_is_counted_in_bytes(loop_module):
    # A part of numbers in rows has fewer rows, and fewer numbers, than bytes.
    numbers = memoryview(bytes(4 << 20)).cast("q", (512, 1024))

    async def scenario() -> int:
        ours, theirs = socket.socketpair()
        transport, _ = await asyncio.get_running_loop().create_unix_connection(asyncio.Protocol, sock=theirs)
        wire.write_frame(transport, wire.OUTPUT, [numbers])
        queued = transport.get_write_buffer_size()
        transport.abort()
        ours.close()
        return queued

    loop = pytest.importorskip(loop_module).new_event_loop()
    try:
        queued = loop.run_until_complete(scenario())
    finally:
        loop.close()
    # All of it but what the socket took at once.
    assert numbers.nbytes // 2 < queued <= numbers.nbytes + 64


@pytest.mark.parametrize(
    "head",
    (
        struct.pack("<BxxxI", wire.ADD, wire.MAX_PARTS + 1),
        struct.pack("<BxxxIQ", wire.ADD, 1, wire.MAX_FRAME_BYTES + 1),
        struct.pack("<BxxxIQ", wire.ADD, 1, 8) + b"\x00",
    ),
)
def test_a_receiver_ends_on_a_frame_it_cannot_take(head):
    async def scenario():
        sender, receiver = socket.socketpair()
        protocol = await receiving(sender, receiver)
        sender.sendall(head)
        sender.shutdown(socket.SHUT_WR)
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(protocol.receive(), 5)

    asyncio.run(scenario())
