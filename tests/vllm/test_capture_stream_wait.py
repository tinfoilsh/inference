"""Check that a graph capture waits for its stream before it ends."""

from contextlib import contextmanager

import torch
from vllm.distributed import parallel_state


class Stream:
    """Counts the waits for it."""

    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


class Group:
    """A process group whose capture adds nothing."""

    @contextmanager
    def graph_capture(self, context):
        yield context


def captured(monkeypatch, stream):
    for name in ("get_tp_group", "get_pp_group", "get_dp_group"):
        monkeypatch.setattr(parallel_state, name, Group)
    return parallel_state.graph_capture(torch.device("cpu"), stream)


def test_a_capture_waits_for_its_stream_before_it_ends(monkeypatch):
    stream = Stream()
    with captured(monkeypatch, stream) as context:
        assert context.stream is stream
        assert stream.waits == 0
    assert stream.waits == 1
