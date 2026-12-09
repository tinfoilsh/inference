"""Check that speculative steps are timed with events whose time can be read once torch.Event is replaced."""

import torch
from vllm.v1.worker.gpu import async_utils


def test_step_timing_does_not_use_the_event_class_confidential_computing_replaces(monkeypatch):
    # conf_compute_utils.install() puts a subclass in torch.Event's place, and Event.elapsed_time
    # refuses an instance of a subclass as its argument.
    monkeypatch.setattr(torch, "Event", type("Event", (torch.Event,), {}))

    events = async_utils.StepTimingEvents()

    for name in ("forward_start", "forward_end", "drafter_start", "drafter_end"):
        assert type(getattr(events, name)) is torch.cuda.Event, name
