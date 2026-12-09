"""Check that a tuning pass holds one graph pool for all its profiling captures and releases it at its end."""

import gc
import itertools
import weakref

import pytest
import torch
from flashinfer.autotuner import _graph_timing
from flashinfer.autotuner._resources import tuning_resources_scope


class Pool:
    """Stands in for torch.cuda.MemPool, which needs a GPU."""

    count = itertools.count(1)
    made: list[weakref.ref] = []

    def __init__(self):
        self.id = (0, next(Pool.count))
        Pool.made.append(weakref.ref(self))


@pytest.fixture(autouse=True)
def cuda(monkeypatch):
    handles = itertools.count(1)
    Pool.made.clear()
    monkeypatch.setattr(torch.cuda, "MemPool", Pool)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (1, next(handles)))


def test_a_tuning_pass_holds_one_pool_for_all_its_captures():
    with tuning_resources_scope():
        first = _graph_timing.profile_graph_pool()
        with tuning_resources_scope():
            assert _graph_timing.profile_graph_pool() == first
        assert _graph_timing.profile_graph_pool() == first
        assert len(Pool.made) == 1 and Pool.made[0]() is not None


def test_the_pool_is_released_when_the_pass_ends():
    with tuning_resources_scope():
        _graph_timing.profile_graph_pool()
    gc.collect()
    assert [pool() for pool in Pool.made] == [None]


def test_a_later_pass_does_not_capture_into_a_released_pool():
    with tuning_resources_scope():
        first = _graph_timing.profile_graph_pool()
    with tuning_resources_scope():
        assert _graph_timing.profile_graph_pool() != first


def test_a_capture_outside_a_tuning_pass_gets_a_pool_of_its_own():
    assert _graph_timing.profile_graph_pool() != _graph_timing.profile_graph_pool()
    assert not Pool.made
