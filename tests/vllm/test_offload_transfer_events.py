"""Check that a cache transfer is finished by its end event, whether or not its start event has been reported."""

from collections import deque

import torch
from vllm.v1.kv_offload.base import TransferResult
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler, Transfer

JOB = 7
SIZE = 4096
MILLISECONDS = 12.0


class Event:
    """An event that has fired or not; `timed=False` makes the timing call refuse it."""

    def __init__(self, fired: bool, timed: bool = True):
        self.fired = fired
        self.timed = timed

    def query(self) -> bool:
        return self.fired

    def elapsed_time(self, end: "Event") -> float:
        if not end.timed:
            raise RuntimeError("expected other to be a torch.Event object")
        if not (self.fired and end.fired):
            raise RuntimeError("device not ready")
        return MILLISECONDS


def handler_with(start: Event, end: Event) -> SingleDirectionOffloadingHandler:
    """A handler that holds one submitted transfer and nothing else."""
    handler = object.__new__(SingleDirectionOffloadingHandler)
    none = torch.empty(0, dtype=torch.int64)
    handler.gpu_to_cpu = False
    handler._transfers = deque([Transfer(JOB, None, start, end, SIZE, none, none, none)])
    handler._transfer_events = {JOB: end}
    handler._stream_pool, handler._event_pool, handler._buffer_pool = [], [], []
    return handler


def test_a_transfer_whose_copy_is_not_done_stays_queued():
    handler = handler_with(Event(False), Event(False))
    assert handler.get_finished() == []
    assert len(handler._transfers) == 1 and JOB in handler._transfer_events


def test_a_finished_transfer_is_timed():
    handler = handler_with(Event(True), Event(True))
    assert handler.get_finished() == [
        TransferResult(job_id=JOB, success=True, transfer_size=SIZE, transfer_time=MILLISECONDS * 1e-3)
    ]


def test_a_late_start_event_does_not_fail_a_finished_transfer():
    handler = handler_with(Event(False), Event(True))
    assert handler.get_finished() == [TransferResult(job_id=JOB, success=True, transfer_size=SIZE, transfer_time=None)]
    assert not handler._transfers and JOB not in handler._transfer_events
    assert len(handler._event_pool) == 2


def test_events_that_cannot_be_timed_do_not_fail_a_finished_transfer():
    handler = handler_with(Event(True, timed=False), Event(True, timed=False))
    assert handler.get_finished() == [TransferResult(job_id=JOB, success=True, transfer_size=SIZE, transfer_time=None)]
    assert not handler._transfers
