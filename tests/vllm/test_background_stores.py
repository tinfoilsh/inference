"""Check the order, the reports and the flush of stores to host memory that a thread of their own runs."""

import ctypes
import threading
import time
from contextlib import nullcontext

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu import gpu_worker
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

SWITCH = "VLLM_KV_OFFLOAD_BACKGROUND_STORES"
STORE_THREAD = "vllm_offload_store"
DEVICE_BLOCKS = 32
HOST_CHUNKS = 64
BLOCK_BYTES = 256
# Long enough to tell a call that waits from one that returns.
WAITING = 0.3
# Generous, since the machine the image is built on may be busy.
PATIENCE = 30.0
POLL = 0.001


class Event:
    """Stands in for a device event: once recorded, it has fired when the device is done with its work (`done`)."""

    done: threading.Event

    def __init__(self, enable_timing: bool = False):
        self.at: float | None = None

    def record(self, stream=None) -> None:
        self.at = time.monotonic()

    def query(self) -> bool:
        return self.at is not None and self.done.is_set()

    def synchronize(self) -> None:
        assert self.at is not None and self.done.wait(PATIENCE)

    def elapsed_time(self, end: "Event") -> float:
        return (end.at - self.at) * 1e3


class Stream:
    """Stands in for a device stream: it notes which thread made it wait or record, and what."""

    def __init__(self):
        self.waits: list[tuple[str, object]] = []
        self.records: list[tuple[str, Event]] = []

    def wait_stream(self, stream: "Stream") -> None:
        self.waits.append((threading.current_thread().name, stream))

    def wait_event(self, event: Event) -> None:
        self.waits.append((threading.current_thread().name, event))

    def record_event(self) -> Event:
        event = Event()
        event.record(self)
        self.records.append((threading.current_thread().name, event))
        return event


class Copies:
    """Stands in for the batch copy: copies like it, in the call as to pageable memory, once `gate` is open."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.threads: list[str] = []
        self.destinations: list[int] = []
        # Errors to raise instead of copying, by the number of the call.
        self.errors: dict[int, Exception] = {}

    def __call__(self, sources, destinations, sizes, is_src_access_order_any=False) -> None:
        self.threads.append(threading.current_thread().name)
        self.destinations.append(int(destinations[0]))
        self.started.set()
        assert self.gate.wait(PATIENCE)
        if error := self.errors.get(len(self.threads)):
            raise error
        for source, destination, size in zip(sources.tolist(), destinations.tolist(), sizes.tolist(), strict=True):
            ctypes.memmove(destination, source, size)


class Tier:
    """A worker of the host tier whose device cache is ordinary memory."""

    def __init__(self):
        torch.manual_seed(0)
        self.device = torch.randint(-128, 128, (DEVICE_BLOCKS, BLOCK_BYTES), dtype=torch.int8)
        self.written = self.device.clone()
        self.caches = CanonicalKVCaches(
            tensors=[CanonicalKVCacheTensor(tensor=self.device, page_size_bytes=BLOCK_BYTES)],
            group_data_refs=[[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=BLOCK_BYTES)]],
        )
        self.worker = gpu_worker.CPUOffloadingWorker(
            kv_caches=self.caches, blocks_per_chunk=1, num_cpu_chunks=HOST_CHUNKS
        )
        self.host = self.worker._store_handler.cpu_tensors[0]

    def store(self, job: int, blocks: list[int], chunks: list[int]) -> bool:
        source = GPULoadStoreSpec(blocks, group_sizes=[len(blocks)], block_indices=[0])
        return self.worker.submit_store(job, resolve_device_pointers(source, self.caches), CPULoadStoreSpec(chunks))

    def finished(self, count: int) -> list:
        """The next `count` results, polled as the model thread polls them."""
        results = []
        deadline = time.monotonic() + PATIENCE
        while len(results) < count:
            results += self.worker.get_finished()
            assert time.monotonic() < deadline, f"{len(results)} of {count} stores finished"
            time.sleep(POLL)
        return results

    def chunk_of(self, address: int) -> int:
        return (address - self.host.data_ptr()) // self.host.stride(0)


class Call:
    """A call made on a thread of its own, to see whether it waits."""

    def __init__(self, function, *arguments):
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self.run, args=(function, *arguments))
        self.thread.start()

    def run(self, function, *arguments) -> None:
        try:
            function(*arguments)
        except Exception as error:
            self.error = error

    def waits(self) -> bool:
        self.thread.join(WAITING)
        return self.thread.is_alive()

    def returns(self) -> bool:
        self.thread.join(PATIENCE)
        return not self.thread.is_alive()


@pytest.fixture
def copies(monkeypatch):
    """The copy stand-in, on a platform whose streams and events are stand-ins too."""
    copies = Copies()
    copies.model_stream = Stream()

    class Platform:
        Stream = Stream
        stream = staticmethod(nullcontext)
        current_stream = staticmethod(lambda: copies.model_stream)
        is_xpu = is_rocm = is_cuda_alike = staticmethod(lambda: False)

    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(Event, "done", threading.Event(), raising=False)
    Event.done.set()
    monkeypatch.setattr(gpu_worker, "current_platform", Platform)
    monkeypatch.setattr(gpu_worker, "PIN_MEMORY", False)
    monkeypatch.setattr(gpu_worker.ops, "swap_blocks_batch", copies)
    monkeypatch.setattr(torch, "Event", Event)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda index: None)
    return copies


@pytest.fixture
def tiers(copies):
    """Makes tiers, and stops their threads when the test ends."""
    made: list[Tier] = []

    def make() -> Tier:
        made.append(Tier())
        return made[-1]

    yield make
    copies.gate.set()
    Event.done.set()
    for tier in made:
        tier.worker.shutdown()


@pytest.fixture
def tier(monkeypatch, tiers) -> Tier:
    """A tier whose stores run on a thread of their own."""
    monkeypatch.setenv(SWITCH, "1")
    return tiers()


def store_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == STORE_THREAD]


def test_without_the_switch_the_model_thread_copies(tiers, copies):
    tier = tiers()
    model_thread = threading.current_thread().name
    assert tier.store(1, [3, 4], [10, 11])
    assert copies.threads == [model_thread] and not store_threads()
    (transfer,) = tier.worker._store_handler._transfers
    assert transfer.stream.waits == [(model_thread, copies.model_stream)]
    (result,) = tier.worker.get_finished()
    assert (result.job_id, result.success, result.transfer_size) == (1, True, 2 * BLOCK_BYTES)
    assert torch.equal(tier.host[10:12], tier.written[3:5])


def test_a_store_is_taken_at_once_and_reported_when_its_copy_is_done(tier, copies):
    copies.gate.clear()
    assert tier.store(7, [3, 4], [10, 11])
    assert copies.started.wait(PATIENCE)
    assert tier.worker.get_finished() == []
    copies.gate.set()
    (result,) = tier.finished(1)
    assert (result.job_id, result.success, result.transfer_size) == (7, True, 2 * BLOCK_BYTES)
    assert result.transfer_time is not None
    assert torch.equal(tier.host[10:12], tier.written[3:5])
    assert tier.worker.get_finished() == []
    # The copy ran on the store thread, behind an event that the model thread put on its own stream.
    assert copies.threads == [STORE_THREAD]
    ((recorder, event),) = copies.model_stream.records
    assert recorder == threading.current_thread().name
    (store_stream,) = tier.worker._store_handler._stream_pool
    assert store_stream.waits == [(STORE_THREAD, event)]


def test_stores_run_and_are_reported_in_the_order_of_their_submission(tier, copies):
    jobs = list(range(100, 100 + HOST_CHUNKS))
    reported = []
    for chunk, job in enumerate(jobs):
        assert tier.store(job, [chunk % DEVICE_BLOCKS], [chunk])
        reported += [result.job_id for result in tier.worker.get_finished()]
    reported += [result.job_id for result in tier.finished(len(jobs) - len(reported))]
    assert reported == jobs
    assert [tier.chunk_of(address) for address in copies.destinations] == list(range(len(jobs)))
    assert all(torch.equal(tier.host[chunk], tier.written[chunk % DEVICE_BLOCKS]) for chunk in range(len(jobs)))


def test_wait_returns_only_when_the_running_and_the_queued_jobs_are_copied(tier, copies):
    copies.gate.clear()
    for job in (1, 2, 3):
        tier.store(job, [job], [job + 20])
    assert copies.started.wait(PATIENCE)
    for_the_running_job, for_a_queued_job = Call(tier.worker.wait, {1}), Call(tier.worker.wait, {3})
    assert for_the_running_job.waits() and for_a_queued_job.waits()
    assert tier.worker.get_finished() == []
    copies.gate.set()
    assert for_the_running_job.returns() and for_a_queued_job.returns()
    # A flush lets the model write the blocks again: the host copy is of what they held.
    tier.device[1:4] = 0
    assert torch.equal(tier.host[21:24], tier.written[1:4])
    assert [result.job_id for result in tier.finished(3)] == [1, 2, 3]
    assert Call(tier.worker.wait, {1, 2, 3, 999}).returns()


def test_a_copy_the_device_ends_after_the_call_is_waited_for_and_reported_then(tier, copies):
    # As to pinned memory: the call returns at once and the end event fires when the device is done.
    Event.done.clear()
    tier.store(1, [1], [1])
    assert copies.started.wait(PATIENCE)
    flush = Call(tier.worker.wait, {1})
    assert flush.waits() and tier.worker.get_finished() == []
    Event.done.set()
    assert flush.returns()
    assert [result.job_id for result in tier.finished(1)] == [1]


@pytest.mark.parametrize("background", [False, True])
def test_a_store_of_no_blocks_finishes_like_any_other_and_the_next_jobs_run(monkeypatch, tiers, copies, background):
    monkeypatch.setenv(SWITCH, str(int(background)))
    tier = tiers()
    assert tier.store(1, [], []) and tier.store(2, [2], [2])
    results = [(result.job_id, result.success, result.transfer_size) for result in tier.finished(2)]
    assert results == [(1, True, 0), (2, True, BLOCK_BYTES)]
    # Nothing is copied for the job without blocks.
    assert len(copies.threads) == 1 and torch.equal(tier.host[2], tier.written[2])


def test_a_copy_the_device_fails_is_a_failed_job_and_the_next_jobs_run(tier, copies):
    copies.errors[2] = RuntimeError("the copy failed at index 0")
    for job in (1, 2, 3):
        tier.store(job, [job], [job])
    assert [(result.job_id, result.success) for result in tier.finished(3)] == [(1, True), (2, False), (3, True)]
    assert torch.equal(tier.host[3], tier.written[3])


def test_an_error_on_the_store_thread_is_raised_on_the_model_thread(tier, copies):
    error = AttributeError("no such op")
    copies.errors[1] = error
    copies.gate.clear()
    tier.store(1, [1], [1])
    tier.store(2, [2], [2])
    flush = Call(tier.worker.wait, {2})
    assert flush.waits()
    copies.gate.set()
    assert flush.returns() and flush.error is error
    for call in (tier.worker.get_finished, lambda: tier.store(3, [3], [3]), lambda: tier.worker.wait({2})):
        with pytest.raises(AttributeError, match="no such op"):
            call()
    tier.worker.shutdown()
    assert not store_threads()


def test_a_submission_waits_while_the_most_jobs_allowed_are_pending(tier, copies):
    limit = gpu_worker._MAX_PENDING_BACKGROUND_STORES
    copies.gate.clear()
    for job in range(limit):
        tier.store(job, [1], [job])
    one_more = Call(tier.store, limit, [1], [limit])
    assert one_more.waits()
    copies.gate.set()
    assert one_more.returns() and one_more.error is None
    assert [result.job_id for result in tier.finished(limit + 1)] == list(range(limit + 1))


def test_shutdown_waits_for_the_running_copy_and_drops_the_queued_jobs(tier, copies):
    copies.gate.clear()
    for job in (1, 2, 3):
        tier.store(job, [job], [job])
    assert copies.started.wait(PATIENCE)
    shutdown = Call(tier.worker.shutdown)
    assert shutdown.waits()
    # The host memory is still there for the copy that runs.
    assert tier.worker._store_handler.cpu_tensors
    copies.gate.set()
    assert shutdown.returns() and shutdown.error is None
    assert len(copies.threads) == 1 and not store_threads()
    assert torch.equal(tier.host[1], tier.written[1])
    assert not tier.worker._store_handler.cpu_tensors


def connector_worker(tier: Tier) -> OffloadingConnectorWorker:
    """The connector's worker side around the tier's worker, with no job yet."""
    connector = object.__new__(OffloadingConnectorWorker)
    connector.worker, connector._kv_caches = tier.worker, tier.caches
    connector._is_store_writer, connector._report_ready = True, False
    connector._load_jobs, connector._failed_recving, connector._unsubmitted_store_jobs = {}, set(), []
    connector._connector_worker_meta = OffloadingWorkerMetadata()
    return connector


def step(stores: dict[int, tuple[list[int], list[int]]], flush: set[int] | None = None) -> OffloadingConnectorMetadata:
    """What the scheduler sends for a step: device blocks and host chunks of its stores by job, and jobs to flush."""
    jobs = {
        job: TransferJob(
            req_id=f"request-{job}",
            src_spec=GPULoadStoreSpec(blocks, group_sizes=[len(blocks)], block_indices=[0]),
            dst_spec=CPULoadStoreSpec(chunks),
        )
        for job, (blocks, chunks) in stores.items()
    }
    return OffloadingConnectorMetadata(load_jobs={}, store_jobs=jobs, jobs_to_flush=flush)


@pytest.mark.parametrize("background", [False, True])
def test_the_scheduler_gets_the_same_flush_and_reports_either_way(monkeypatch, tiers, copies, background):
    monkeypatch.setenv(SWITCH, str(int(background)))
    tier = tiers()
    connector = connector_worker(tier)
    # A step computes two prefixes. Their stores wait for the next step.
    connector.prepare_store_kv(step({1: ([1, 2], [30, 31]), 2: ([3, 4], [32, 33])}))
    assert not copies.threads and connector.build_connector_worker_meta() is None
    # The next step reuses the blocks of job 2 and of its own job 3, so both are flushed before its forward pass.
    connector.handle_preemptions(step({3: ([5], [34])}, flush={2, 3}))
    assert len(copies.threads) == 3
    tier.device[1:6] = 0
    assert torch.equal(tier.host[30:35], tier.written[1:6])
    connector.get_finished(set())
    report = connector.build_connector_worker_meta()
    assert report.completed_jobs == {1: 1, 2: 1, 3: 1} and not report.failed_jobs
    assert report.transfer_stats.store.sizes == [2 * BLOCK_BYTES, 2 * BLOCK_BYTES, BLOCK_BYTES]
    connector.get_finished(set())
    assert connector.build_connector_worker_meta() is None
    assert copies.threads == [STORE_THREAD if background else threading.current_thread().name] * 3
