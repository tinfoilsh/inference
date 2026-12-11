"""Serve every request in its own confined, single-use process.

The supervisor loads vLLM's server once, with no engine behind it, and keeps
idle workers forked from itself. Each worker serves one connection with
vLLM's own request handling, sends its engine requests to the gate, and exits.

    supervisor.py [--idle-workers N] [--max-workers N] [--forkers N] \
        [--ready-fd FD] -- <vllm serve arguments>
"""

import argparse
import asyncio
import ctypes
import gc
import itertools
import json
import os
import queue
import resource
import select
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.append(str(Path(__file__).resolve().parent.parent))

import msgspec  # noqa: E402
from single_use import confine, ids, life, memory, parts, wire  # noqa: E402

HELLO_RETRY_SECONDS = 1.0
REAP_INTERVAL_SECONDS = 0.2
# How often the supervisor adds up what the workers hold.
MEMORY_WATCH_SECONDS = 0.1
# The supervisor moves its memory into huge pages before it forks, for at
# most PACK_SECONDS. "0" in either variable turns that off.
PACK_VARIABLE = "SINGLE_USE_HUGE_PAGES"
HUGE_PAGES_VARIABLE = "SIDECAR_WORKERS_HUGE_PAGES"
PACK_SECONDS = 5.0
# With this set to "1", a worker is refused every system call that no rule of its filter decides and
# confine.CANDIDATE_SYSCALLS does not list.
SECCOMP_REFUSE_VARIABLE = "SINGLE_USE_SECCOMP_REFUSE_UNLISTED"
LISTEN_BACKLOG = 1024
MAX_FAILED_STARTS = 16
# A forker that stops is replaced, unless this many stop within this many seconds.
MAX_FORKER_LOSSES = 4
FORKER_LOSS_SECONDS = 60.0
# Workers alive at once, when not given: room for the requests the engine
# runs and for a queue behind them, within these bounds.
QUEUED_PER_RUNNING = 4
MIN_MAX_WORKERS, MAX_MAX_WORKERS = 64, 1024
WORKER_PROCESSOR_SECONDS = 900
WORKER_OPEN_FILES = 256
# What the sidecar is told once workers wait: this word and how many workers
# may be alive at once.
READY_WORD = "ready"
FORKER_READY = b"."
PID = struct.Struct("I")
GPU_DEVICE_PREFIX = "/dev/nvidia"
GPU_LIBRARY = "libnvidia-ml.so.1"
GPU_LIBRARY_OPENINGS = 64
REHEARSAL_HOST = "http://rehearsal"
# A rehearsal this long is named in the log: it is start-up time the model's readiness waits for.
REHEARSAL_SLOW_SECONDS = 1.0
REHEARSAL_SECONDS = 60
REHEARSAL_CLOSING_TURNS = 100
REHEARSAL_IMAGE_SIZE = (640, 480)
REHEARSAL_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
REHEARSAL_TOOL = {"type": "function", "function": {"name": "rehearse", "parameters": REHEARSAL_SCHEMA}}
REHEARSAL_IMAGE_COLOR = (120, 30, 200)
# Where a config lists the processor arguments a request may set, as the
# sidecar's request policy reads them: "name=number,number,name=number".
PROCESSOR_ARGUMENTS_VARIABLE = "SIDECAR_PROCESSOR_ARGUMENTS"


def log(message: str) -> None:
    print(f"[single-use {os.getpid()}] {message}", file=sys.stderr, flush=True)


def parse_serve_arguments(arguments: list[str]) -> argparse.Namespace:
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.common.startup import cli_env_setup
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli_env_setup()
    parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(arguments)
    if getattr(parsed, "model_tag", None) is not None:
        parsed.model = parsed.model_tag
    validate_parsed_serve_args(parsed)
    return parsed


def fetch_hello() -> dict:
    """Ask the gate what the started engine reports; wait until it answers."""
    while True:
        try:
            with socket.socket(socket.AF_UNIX) as connection:
                connection.connect(wire.GATE_ADDRESS)
                wire.send_frame(connection, wire.HELLO)
                kind, parts = wire.receive_frame(connection)
            if kind == wire.HELLO:
                return msgspec.msgpack.decode(parts[0])
        except (OSError, wire.WireError):
            pass
        time.sleep(HELLO_RETRY_SECONDS)


def keep_uploads_in_memory() -> None:
    """Keep Starlette from moving a large upload into a temporary file, which a worker cannot create."""
    from starlette.formparsers import MultiPartParser

    MultiPartParser.spool_max_size = 0


def build_server(serve_arguments: argparse.Namespace):
    """Build vLLM's server exactly as `vllm serve` does, minus the engine."""
    import torch
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import init_parser_plugin
    from vllm.entrypoints.launchers.api_server.app_state import init_app_state
    from vllm.entrypoints.launchers.app import build_app
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import EngineCoreClient

    from single_use.core_client import WorkerCoreClient

    # Workers are forked, and threads do not survive a fork.
    torch.set_num_threads(1)
    keep_uploads_in_memory()
    init_parser_plugin(serve_arguments)
    engine_arguments = AsyncEngineArgs.from_cli_args(serve_arguments)
    vllm_config = engine_arguments.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    core = WorkerCoreClient()

    def wait_for_engine(*_, **__) -> WorkerCoreClient:
        began = time.monotonic()
        hello = fetch_hello()
        core.engine_wait = time.monotonic() - began
        model_config = vllm_config.model_config
        model_config.max_model_len = min(model_config.max_model_len, hello["max_model_len"])
        for name, value in hello["cache"].items():
            if value is not None:
                setattr(vllm_config.cache_config, name, value)
        core.supported_tasks = tuple(hello["supported_tasks"])
        return core

    with mock.patch.object(EngineCoreClient, "make_async_mp_client", staticmethod(wait_for_engine)):
        engine = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config,
            usage_context=UsageContext.OPENAI_API_SERVER,
            enable_log_requests=engine_arguments.enable_log_requests,
            disable_log_stats=True,
        )
    application = build_app(serve_arguments, core.supported_tasks, engine.model_config)
    asyncio.run(init_app_state(engine, application.state, serve_arguments, core.supported_tasks))
    # vLLM's error handlers ask this object to stop the server when the engine is gone.
    application.state.server = SimpleNamespace(should_exit=False)
    return application, engine, core


def http_configuration(application, serve_arguments: argparse.Namespace):
    import uvicorn
    from vllm.entrypoints.launchers.utils.constants import (
        H11_MAX_HEADER_COUNT_DEFAULT,
        H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT,
    )

    configuration = uvicorn.Config(application, lifespan="off", access_log=False, log_config=None)
    configuration.h11_max_incomplete_event_size = (
        serve_arguments.h11_max_incomplete_event_size or H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT
    )
    configuration.h11_max_header_count = serve_arguments.h11_max_header_count or H11_MAX_HEADER_COUNT_DEFAULT
    configuration.load()
    return configuration


def processor_argument_sets(listed: str) -> list[dict[str, int]]:
    """Every non-empty set of processor arguments a request may carry under a config's list of them."""
    numbers: dict[str, list[int]] = {}
    name = ""
    for entry in filter(None, map(str.strip, listed.split(","))):
        if "=" in entry:
            name, _, entry = map(str.strip, entry.partition("="))
        numbers.setdefault(name, []).append(int(entry))
    sets: list[dict[str, int]] = [{}]
    for name, listed in numbers.items():
        sets += [{**arguments, name: number} for arguments in sets for number in listed]
    return sets[1:]


def rehearsal_image() -> str:
    """A small picture as a data URL."""
    import base64
    import io

    from PIL import Image

    encoded = io.BytesIO()
    Image.new("RGB", REHEARSAL_IMAGE_SIZE, REHEARSAL_IMAGE_COLOR).save(encoded, format="PNG")
    return "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()


class Rehearsal:
    """Requests served with no engine behind them, to warm the code a real request runs."""

    def __init__(self, application, engine, core, serve_arguments: argparse.Namespace, configuration) -> None:
        self.application, self.engine, self.core = application, engine, core
        self.configuration = configuration
        self.seconds: dict[str, float] = {}
        model = (serve_arguments.served_model_name or [serve_arguments.model])[0]
        self.end_of_text = getattr(engine.renderer.tokenizer, "eos_token_id", None) or 0
        message = {"role": "user", "content": "Hello."}
        chat = {"model": model, "messages": [message], "max_tokens": 1}
        # Each with the name the supervisor's log gives it.
        self.short = [
            ("chat", "/v1/chat/completions", chat),
            ("streamed chat", "/v1/chat/completions", {**chat, "stream": True}),
            ("tokenize", "/tokenize", {"model": model, "messages": [message]}),
        ]
        # Served by the supervisor only: requests that run code which sets itself up on first use.
        constraint = {"type": "json_schema", "json_schema": {"name": "rehearsal", "schema": REHEARSAL_SCHEMA}}
        self.once = [
            ("JSON schema", "/v1/chat/completions", {**chat, "response_format": constraint}),
            ("responses", "/v1/responses", {"model": model, "input": "Hello.", "max_output_tokens": 1}),
        ]
        if serve_arguments.enable_auto_tool_choice:
            called = {**chat, "tools": [REHEARSAL_TOOL], "tool_choice": "auto"}
            self.once.append(("tool call", "/v1/chat/completions", called))
        model_config = engine.model_config
        if model_config.is_multimodal_model and model_config.multimodal_config.get_limit_per_prompt("image"):
            picture = {"type": "image_url", "image_url": {"url": rehearsal_image()}}
            seen = {"role": "user", "content": [picture, {"type": "text", "text": "Hello."}]}
            self.once.append(("image", "/v1/chat/completions", {**chat, "messages": [seen]}))
            # vLLM builds and keeps a processor for every set of processor
            # arguments; the supervisor builds the ones a request may ask for.
            listed = os.environ.get(PROCESSOR_ARGUMENTS_VARIABLE, "")
            for arguments in processor_argument_sets(listed) if serve_arguments.trust_request_mm_kwargs else ():
                name = "image with " + ", ".join(f"{key}={number}" for key, number in arguments.items())
                asked = {**chat, "messages": [seen], "mm_processor_kwargs": arguments}
                self.once.append((name, "/v1/chat/completions", asked))

    async def over_a_connection(self) -> dict[str, int]:
        """Serve the short requests as HTTP over a socket pair and return the status of each."""
        from uvicorn.server import ServerState

        loop = asyncio.get_running_loop()
        configuration = self.configuration
        ours, theirs = socket.socketpair()
        theirs.setblocking(False)
        served, _ = await loop.connect_accepted_socket(
            lambda: configuration.http_protocol_class(
                config=configuration, server_state=ServerState(), app_state={}, _loop=loop
            ),
            theirs,
        )
        reader, writer = await asyncio.open_unix_connection(sock=ours)
        headers = (
            f"Host: rehearsal\r\nContent-Type: application/json\r\n{wire.HANDOFF_TOKEN_HEADER.decode()}: rehearsal"
        )
        answered = {}
        try:
            for name, path, body in self.short:
                payload = json.dumps(body).encode()
                head = f"POST {path} HTTP/1.1\r\n{headers}\r\nContent-Length: {len(payload)}\r\n\r\n"
                writer.write(head.encode() + payload)
                began = time.monotonic()
                answered[name] = await asyncio.wait_for(self.answer(reader), REHEARSAL_SECONDS)
                self.seconds[name] = time.monotonic() - began
        finally:
            writer.close()
            # Wait for the served end to notice that the connection closed.
            for _ in range(REHEARSAL_CLOSING_TURNS):
                if served.is_closing():
                    break
                await asyncio.sleep(0)
        return answered

    @staticmethod
    async def answer(reader: asyncio.StreamReader) -> int:
        """Read one HTTP answer to its end and return its status."""
        head = (await reader.readuntil(b"\r\n\r\n")).lower()
        if b"transfer-encoding: chunked" in head:
            while size := int((await reader.readline()).strip() or b"0", 16):
                await reader.readexactly(size + 2)
            await reader.readline()
        else:
            length = next((line for line in head.split(b"\r\n") if line.startswith(b"content-length:")), b":0")
            await reader.readexactly(int(length.split(b":")[1]))
        return int(head.split(b" ", 2)[1])

    async def serve(self, report: bool) -> None:
        """Serve the rehearsal. `report` marks the supervisor's own run."""
        self.core.rehearse(self.end_of_text)
        answered: dict[str, int | None] = {}
        try:
            try:
                answered.update(await self.over_a_connection())
            except Exception as error:
                if report:
                    log(f"rehearsal over a connection failed: {error!r}")
            if report:
                import httpx

                transport = httpx.ASGITransport(app=self.application)
                async with httpx.AsyncClient(transport=transport, base_url=REHEARSAL_HOST) as client:
                    for name, path, body in self.once:
                        answered[name] = None
                        began = time.monotonic()
                        try:
                            response = await client.post(path, json=body)
                            answered[name] = response.status_code
                            if response.status_code != 200:
                                log(f"rehearsal of {name} answered {response.status_code}: {response.text[:200]}")
                        except Exception as error:
                            log(f"rehearsal of {name} failed: {error!r}")
                        self.seconds[name] = time.monotonic() - began
                log("rehearsed: " + ", ".join(f"{name} ({status or 'failed'})" for name, status in answered.items()))
                slow = {name: seconds for name, seconds in self.seconds.items() if seconds >= REHEARSAL_SLOW_SECONDS}
                if slow:
                    log("slow rehearsals: " + ", ".join(f"{name} {seconds:.1f} s" for name, seconds in slow.items()))
        finally:
            self.core.stop_rehearsing()
            # The output task read from the rehearsal, not from the engine.
            task, self.engine.output_handler = self.engine.output_handler, None
            if task is not None:
                task.cancel()


def readable_paths(serve_arguments: argparse.Namespace) -> tuple[str, ...]:
    """What a worker may read besides the system: the model's own files."""
    candidates = (serve_arguments.model, serve_arguments.chat_template, sys.prefix, sys.base_prefix)
    return tuple(path for path in candidates if isinstance(path, str) and os.path.exists(path))


def open_descriptors() -> dict[int, str]:
    """What the supervisor holds open, by descriptor."""
    held = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            held[int(name)] = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            pass
    return held


def gpu_devices() -> dict[int, str]:
    return {number: path for number, path in open_descriptors().items() if path.startswith(GPU_DEVICE_PREFIX)}


def release_gpu_devices() -> None:
    """Close the GPU's device files where building the server left them open."""
    held = gpu_devices()
    if not held:
        return
    try:
        library = ctypes.CDLL(GPU_LIBRARY)
        for _ in range(GPU_LIBRARY_OPENINGS):  # one for each time it was opened
            if library.nvmlShutdown() != 0:
                break
    except (OSError, AttributeError) as error:
        log(f"the GPU's management library could not be closed: {error!r}")
    left = gpu_devices()
    for number in left:
        os.close(number)
    released = sorted(set(held.values()) - set(left.values()))
    log(
        "GPU device files that building the server left open: "
        f"the management library released {', '.join(released) or 'none'}; "
        f"closed directly: {', '.join(sorted(set(left.values()))) or 'none'}"
    )


def spared(step: str, action) -> None:
    """Run a step that workers can do without, and report one that fails."""
    try:
        action()
    except Exception as error:
        log(f"{step} failed, and the supervisor goes on without it: {error!r}")


def prepare_memory() -> None:
    """Shape the supervisor's memory for the forks to come, and report it."""
    # Packed first: packing fills the gaps in a stretch of memory, and what
    # the allocator holds free is to leave the process as gaps.
    if "0" not in (os.environ.get(PACK_VARIABLE), os.environ.get(HUGE_PAGES_VARIABLE)):
        moved, refused, seconds = memory.pack_into_huge_pages(PACK_SECONDS)
        log(f"moved {moved * 2} MiB into huge pages in {seconds:.2f} s; the kernel refused {refused * 2} MiB")
    before = memory.resident_bytes()
    if memory.return_free_memory():
        log(f"gave back {max(before - memory.resident_bytes(), 0) >> 20} MiB that the allocator held free")
    own, shared = memory.huge_page_bytes()
    if own is not None:
        huge = f"{own >> 20} MiB of it in huge pages"
    elif shared is not None:
        huge = f"this kernel does not say how much of it is in huge pages; the container has {shared >> 20} MiB in them"
    else:
        huge = "this kernel does not say how much of it is in huge pages"
    log(f"workers are forked from {memory.resident_bytes() >> 20} MiB of memory, {huge}")


def workers_are_killed_first() -> bool:
    """Whether a child process can make itself the kernel's first choice when memory runs out."""
    pid = os.fork()
    if pid == 0:
        os._exit(0 if memory.kill_first_when_memory_runs_out() else 1)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status) == 0


def inherited_thread_pools() -> list[ThreadPoolExecutor]:
    return [candidate for candidate in gc.get_objects() if isinstance(candidate, ThreadPoolExecutor)]


def keep_workers(listener: socket.socket, serve, options, ready: int) -> None:
    """Run one forker: keep `options.idle_workers` workers waiting, forever."""
    notify_read, notify_write = os.pipe()
    # SIGCHLD writes to this pipe, so the forker wakes as soon as a worker ends.
    ended_read, ended_write = os.pipe()
    os.set_blocking(ended_read, False)
    os.set_blocking(ended_write, False)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    signal.set_wakeup_fd(ended_write, warn_on_full_buffer=False)
    idle: set[int] = set()
    waiting: set[int] = set()
    busy: dict[int, float] = {}
    forker = os.getpid()
    watch = life.Watch(options.asleep, options.stuck)
    looked = time.monotonic()

    def stop(*received):
        for pid in list(idle) + list(busy):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        os._exit(0 if received else 1)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    announced = False
    failed_starts = 0
    while True:
        while len(idle) < options.idle_workers and len(idle) + len(busy) < options.max_workers:
            began = time.monotonic()
            # Where the worker shows that it lives once it has a request.
            sign_read, sign_write = os.pipe()
            identity = None if options.id_pool is None else options.id_pool.take()
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    signal.set_wakeup_fd(-1)
                    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
                    os.close(ended_read)
                    os.close(ended_write)
                    os.close(notify_read)
                    if not announced:
                        os.close(ready)
                    code = work(listener, notify_write, serve, options, forker, sign_write, identity)
                except BaseException:  # the worker must never return into the forker's loop
                    traceback.print_exc()
                finally:
                    os._exit(code)
            os.close(sign_write)
            if identity is not None:
                options.id_pool.hold(pid, identity)
            watch.follow(pid, sign_read)
            idle.add(pid)
            if options.stage_times:
                log(f"stage times: fork pid={pid} ms={1000 * (time.monotonic() - began):.2f}")

        readable, _, _ = select.select([notify_read, ended_read], [], [], REAP_INTERVAL_SECONDS)
        if ended_read in readable:
            try:
                os.read(ended_read, 4096)
            except BlockingIOError:
                pass
        if notify_read in readable:
            reported = os.read(notify_read, 4096)
            for (pid,) in PID.iter_unpack(reported[: len(reported) - len(reported) % PID.size]):
                if pid in waiting:
                    waiting.discard(pid)
                    idle.discard(pid)
                    busy[pid] = time.monotonic()
                    watch.taken(pid)
                elif pid in idle:
                    waiting.add(pid)
                    if not announced:
                        announced = True
                        os.write(ready, FORKER_READY)
                        os.close(ready)
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
            never_taken = pid in idle
            idle.discard(pid)
            waiting.discard(pid)
            busy.pop(pid, None)
            watch.forget(pid)
            if options.id_pool is not None:
                options.id_pool.reaped(pid)
            if os.WIFSIGNALED(status):
                log(f"worker {pid} died on signal {os.WTERMSIG(status)}")
            # A worker that ends before it takes a request is a failed start,
            # unless it was killed: for the memory budget, or by the kernel.
            killed = os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
            if never_taken and not killed:
                failed_starts += 1
            elif not never_taken:
                failed_starts = 0
            if failed_starts >= MAX_FAILED_STARTS:
                log(f"{failed_starts} workers in a row died before serving; giving up")
                stop()
        now = time.monotonic()
        for pid, started in busy.items():
            if now - started > options.deadline:
                log(f"worker {pid} exceeded {options.deadline} s; killing it")
                os.kill(pid, signal.SIGKILL)
        if now - looked >= life.SIGN_OF_LIFE_SECONDS:
            looked = now
            for pid, how in watch.stuck():
                log(f"worker {pid} {how}; killing it")
                # It is not looked at again while it goes.
                watch.forget(pid)
                os.kill(pid, signal.SIGKILL)


def supervise(listener: socket.socket, serve, options) -> None:
    """Start the forkers, report when workers wait, and keep as many forkers as were started."""
    forkers = max(1, min(options.forkers, options.idle_workers, options.max_workers))
    ready_read, ready_write = os.pipe()
    supervisor = os.getpid()
    # Each forker with its share of the workers.
    shares: dict[int, argparse.Namespace] = {}

    def start_forker(share: argparse.Namespace, ready: int) -> None:
        # A replacement gets ids of its own too: the workers of the forker that stopped may not have gone yet.
        share.id_pool = None if options.worker_ids is None else options.worker_ids.pool(share.max_workers)
        pid = os.fork()
        if pid == 0:
            if ready == ready_write:
                os.close(ready_read)
            if options.ready_fd is not None:
                os.close(options.ready_fd)
            confine.die_with_parent(signal.SIGKILL, supervisor)
            keep_workers(listener, serve, share, ready)
            os._exit(1)
        shares[pid] = share

    for index in range(forkers):
        # The counts are for all forkers together; the first ones take what
        # does not divide evenly.
        share = argparse.Namespace(**vars(options))
        share.idle_workers = options.idle_workers // forkers + (index < options.idle_workers % forkers)
        share.max_workers = options.max_workers // forkers + (index < options.max_workers % forkers)
        start_forker(share, ready_write)
    os.close(ready_write)
    children = list(shares)

    def stop(*received):
        for pid in list(shares):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        os._exit(0 if received else 1)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    waiting = 0
    while waiting < forkers:
        reported = os.read(ready_read, forkers)
        if not reported:
            log("a forker stopped before its workers were waiting")
            stop()
        waiting += len(reported)
    os.close(ready_read)
    log(f"{forkers} forkers keep {options.idle_workers} workers waiting, Landlock ABI {confine.landlock_abi()}")
    limit = options.workers_memory_mb << 20
    each = max(memory.held(memory.PROC, children).values(), default=0)
    if each * options.idle_workers > limit:
        log(
            f"the workers' memory budget of {limit >> 20} MiB is below what {options.idle_workers} waiting workers "
            f"hold, about {each * options.idle_workers >> 20} MiB; giving up"
        )
        stop()
    if options.ready_fd is not None:
        os.write(options.ready_fd, f"{READY_WORD} {options.max_workers}\n".encode())
        os.close(options.ready_fd)
        # A forker started from here on has no such descriptor to close.
        options.ready_fd = None
    budget = memory.Budget(children, limit, log)
    lost: list[float] = []
    # A replacement reports that its workers wait to nobody.
    unheard = os.open(os.devnull, os.O_WRONLY)
    while True:
        pid, status = os.waitpid(-1, os.WNOHANG)
        if pid in shares:
            now = time.monotonic()
            lost = [moment for moment in lost if now - moment < FORKER_LOSS_SECONDS] + [now]
            log(f"forker {pid} stopped with status {status}")
            if len(lost) >= MAX_FORKER_LOSSES:
                log(f"{len(lost)} forkers stopped within {FORKER_LOSS_SECONDS:.0f} s; giving up")
                stop()
            share = shares.pop(pid)
            start_forker(share, unheard)
            # The budget counts the workers of the forkers in this list.
            children[:] = list(shares)
        budget.enforce()
        time.sleep(MEMORY_WATCH_SECONDS)


def revive(pool: ThreadPoolExecutor) -> None:
    """Threads do not survive fork; make an inherited pool start its own."""
    pool._threads = set()
    pool._idle_semaphore = threading.Semaphore(0)
    pool._work_queue = queue.SimpleQueue()
    pool._shutdown_lock = threading.Lock()
    pool._shutdown = False
    pool._broken = False


class Stages:
    """Where a worker's time went, stage by stage, for the log of stage times."""

    def __init__(self) -> None:
        self.marks: list[tuple] = []
        self.mark("forked")

    def mark(self, name: str) -> None:
        used = resource.getrusage(resource.RUSAGE_SELF)
        counters = (used.ru_utime, used.ru_stime, used.ru_minflt, used.ru_majflt, used.ru_nvcsw, used.ru_nivcsw)
        self.marks.append((name, time.monotonic(), *counters, *parts.memory_kib()))

    def line(self, core) -> str:
        stages = []
        for (_, began, *before), (name, ended, *after) in itertools.pairwise(self.marks):
            user, system, *counts = (now - then for now, then in zip(after, before, strict=True))
            numbers = [f"{1000 * (ended - began):.2f}", f"{1000 * user:.2f}", f"{1000 * system:.2f}", *map(str, counts)]
            stages.append(f"{name}={','.join(numbers)}")
        accepted = next(moment for name, moment, *_ in self.marks if name == "waiting")
        called = -1.0 if core.called_at is None else 1000 * (core.called_at - accepted)
        sent = -1.0 if core.sent_at is None else 1000 * (core.sent_at - accepted)
        answered = (
            -1.0
            if core.first_output_at is None or core.sent_at is None
            else 1000 * (core.first_output_at - core.sent_at)
        )
        return (
            f"stage times: worker id={core.stage_id} pid={os.getpid()} {' '.join(stages)} "
            f"called_ms={called:.2f} sent_ms={sent:.2f} first_output_ms={answered:.2f} {parts.line()}"
        ).rstrip()


def await_greeting(gate: socket.socket) -> None:
    """Ask for the engine's greeting through the gate, and wait for it."""
    wire.send_frame(gate, wire.HELLO)
    if wire.receive_frame(gate)[0] != wire.HELLO:
        raise wire.WireError("the gate did not pass on the engine's greeting")


def work(listener: socket.socket, notify: int, serve, options, forker: int, sign: int, identity: int | None) -> int:
    stages = Stages() if options.stage_times else None
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    confine.die_with_parent(signal.SIGKILL, forker)
    # Before confinement, after which the worker can write no file.
    memory.kill_first_when_memory_runs_out()
    if identity is not None:
        # After the write above: that file belongs to root, which the worker is no more from here on.
        ids.become(identity, forker)
    for pool in options.pools:
        revive(pool)
    gate = socket.socket(socket.AF_UNIX)
    gate.connect(wire.GATE_ADDRESS)
    # A worker that cannot reach the engine through the gate takes no request.
    await_greeting(gate)
    confine.close_other_descriptors({0, 1, 2, listener.fileno(), notify, gate.fileno(), sign})
    confine.limit(options.worker_memory_mb << 20, WORKER_PROCESSOR_SECONDS, WORKER_OPEN_FILES)
    confine.confine(options.readable, options.refuse_unlisted)
    # Created after confinement on purpose: the loop then finds io_uring
    # refused and does not depend on it.
    loop = options.new_event_loop()
    asyncio.set_event_loop(loop)
    if stages:
        stages.mark("setup")

    loop.run_until_complete(options.rehearsal.serve(report=False))
    if stages:
        stages.mark("rehearsal")

    # Reported twice: now that it waits, and once it has a connection.
    os.write(notify, PID.pack(os.getpid()))
    client, _ = listener.accept()
    os.write(notify, PID.pack(os.getpid()))
    os.close(notify)
    listener.close()
    # From here on the forker hears from this worker for as long as its loop turns.
    life.show(loop, sign)
    if stages:
        parts.reset()  # the rehearsal's are not the request's
        stages.mark("waiting")
    loop.run_until_complete(serve(loop, client, gate))
    if stages:
        stages.mark("request")
        log(stages.line(options.rehearsal.core))
    return 0


class TokenBound:
    """Passes the sidecar's token for a request on to the gate, and the request on to vLLM without it."""

    def __init__(self, application, core) -> None:
        self.application, self.core = application, core

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] in ("http", "websocket"):
            if self.core.called_at is None:
                self.core.called_at = time.monotonic()
            headers = scope["headers"]
            tokens = [value for name, value in headers if name == wire.HANDOFF_TOKEN_HEADER]
            if tokens:
                self.core.bind(tokens[-1])
                kept = [(name, value) for name, value in headers if name != wire.HANDOFF_TOKEN_HEADER]
                scope = {**scope, "headers": kept}
        await self.application(scope, receive, send)


def make_serve(configuration, core):
    """Return the coroutine a worker runs for its one connection."""
    from uvicorn.server import ServerState

    configuration.loaded_app = TokenBound(configuration.loaded_app, core)

    def reporting(protocol_class, closed: asyncio.Future):
        """A protocol class that resolves `closed` when its connection ends."""

        class Reporting(protocol_class):
            def connection_lost(self, error):
                super().connection_lost(error)
                if not closed.done():
                    closed.set_result(None)

        return Reporting

    async def serve(loop, client: socket.socket, gate: socket.socket) -> None:
        core.attach(*await asyncio.open_unix_connection(sock=gate))
        closed = loop.create_future()
        # An upgraded connection is handed to the WebSocket protocol, so the
        # end of the connection has to be noticed there as well.
        if configuration.ws_protocol_class is not None:
            configuration.ws_protocol_class = reporting(configuration.ws_protocol_class, closed)
        protocol_class = reporting(configuration.http_protocol_class, closed)
        client.setblocking(False)
        await loop.connect_accepted_socket(
            lambda: protocol_class(config=configuration, server_state=ServerState(), app_state={}, _loop=loop), client
        )
        await closed

    return serve


def running_on() -> str:
    """What this supervisor runs on, named as confine.CANDIDATES_TRACED_ON names it."""
    import vllm

    return f"vLLM {vllm.__version__.partition('+')[0]}, Python {sys.version_info.major}.{sys.version_info.minor}"


def refuses_unlisted() -> bool:
    """Whether workers are refused the system calls outside the candidate list.

    Asked for on anything but what that list was traced on, the supervisor gives up.
    """
    if os.environ.get(SECCOMP_REFUSE_VARIABLE) != "1":
        return False
    if (here := running_on()) != confine.CANDIDATES_TRACED_ON:
        log(
            f"{SECCOMP_REFUSE_VARIABLE}=1, but the candidate list was traced on {confine.CANDIDATES_TRACED_ON} and "
            f"this is {here}: trace these workers first; giving up"
        )
        sys.exit(1)
    log(f"{SECCOMP_REFUSE_VARIABLE}=1: workers are refused the system calls outside the candidate list")
    return True


def unique_ids() -> tuple[int, int] | None:
    """Who owns the home directory, where every worker is to run under a user id of its own; None where not.

    Asked for where the supervisor cannot give a worker its id or end a worker that has one, the supervisor gives up.
    """
    asked = os.environ.get(ids.VARIABLE, "")
    if not asked:
        return None
    if asked != ids.UNIQUE:
        log(f"{ids.VARIABLE}={asked} is not a known value; giving up")
        sys.exit(1)
    try:
        owner = ids.home_owner()
    except OSError as error:
        log(f"{ids.VARIABLE}={ids.UNIQUE}, but the owner of the home directory cannot be read: {error}; giving up")
        sys.exit(1)
    held = (ids.capabilities(ids.EFFECTIVE_SET), ids.capabilities(ids.PERMITTED_SET))
    if lacking := ids.lacking(os.getresuid(), *held, owner):
        log(f"{ids.VARIABLE}={ids.UNIQUE}, but " + "; ".join(lacking) + "; giving up")
        sys.exit(1)
    log(
        f"{ids.VARIABLE}={ids.UNIQUE}: every worker runs under a user id of its own, "
        f"from {ids.WORKER_IDS.start} on; the server is loaded as user {owner[0]} and group {owner[1]}"
    )
    return owner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idle-workers", type=int, default=16, help="workers kept forked and waiting")
    parser.add_argument("--max-workers", type=int, help="cap on workers alive at once")
    parser.add_argument("--forkers", type=int, default=4, help="processes that fork workers side by side")
    parser.add_argument("--deadline", type=float, default=1800.0, help="seconds a worker may live once taken")
    parser.add_argument(
        "--asleep",
        type=float,
        default=life.ASLEEP_SECONDS,
        help="seconds a taken worker may give no sign of life while it uses no processor time",
    )
    parser.add_argument(
        "--stuck", type=float, default=life.STUCK_SECONDS, help="seconds a taken worker may give no sign of life at all"
    )
    parser.add_argument("--worker-memory-mb", type=int, default=4096, help="what one worker may newly allocate")
    parser.add_argument("--workers-memory-mb", type=int, help="what all workers may hold together")
    parser.add_argument("--ready-fd", type=int, help="descriptor to write to once workers are waiting")
    parser.add_argument("serve_arguments", nargs=argparse.REMAINDER, help="-- followed by vllm serve arguments")
    options = parser.parse_args()
    # Before anything is loaded: what is loaded reads and writes the home directory, as the engine's user does.
    owner = unique_ids()
    if owner is not None:
        ids.act_as(*owner)
    options.worker_ids = None if owner is None else ids.Slices()
    serve_arguments = parse_serve_arguments([argument for argument in options.serve_arguments if argument != "--"])
    # Before anything is loaded, so that a kernel that cannot confine a worker is reported at once.
    if lacking := confine.lacking():
        log("this kernel cannot confine a request worker; it lacks " + "; ".join(lacking))
        sys.exit(1)
    options.refuse_unlisted = refuses_unlisted()

    started = time.monotonic()
    application, engine, core = build_server(serve_arguments)
    configuration = http_configuration(application, serve_arguments)
    loaded = time.monotonic()
    options.rehearsal = Rehearsal(application, engine, core, serve_arguments, configuration)
    asyncio.run(options.rehearsal.serve(report=True))
    rehearsed = time.monotonic()
    if owner is not None:
        # Root from here on, to give workers their ids and to end them. The engine's user stays the real id.
        ids.act_as_root(*owner)
    options.pools = inherited_thread_pools()
    options.stage_times = wire.logs_stage_times()
    if options.stage_times:
        log("stage times split a request's work into: " + ", ".join(parts.install(type(core))))
    options.readable = readable_paths(serve_arguments)
    if options.max_workers is None:
        running = engine.vllm_config.scheduler_config.max_num_seqs
        # As many as hold a request, and on top of them those that wait.
        holding = max(MIN_MAX_WORKERS, min(MAX_MAX_WORKERS, QUEUED_PER_RUNNING * running))
        options.max_workers = holding + options.idle_workers
    log(f"at most {options.max_workers} workers, each for {options.deadline:.0f} s and {options.worker_memory_mb} MiB")
    log("when memory runs out the kernel takes a worker first: " + ("yes" if workers_are_killed_first() else "no"))
    usable = memory.usable_bytes()
    if options.workers_memory_mb is None:
        options.workers_memory_mb = memory.default_budget(usable) >> 20
    log(f"workers may hold {options.workers_memory_mb} MiB together; the container can still use {usable >> 20} MiB")
    spared("closing the GPU's device files", release_gpu_devices)
    spared(
        "listing open descriptors",
        lambda: log("open descriptors a worker closes: " + ", ".join(sorted(set(open_descriptors().values())))),
    )
    try:
        import uvloop

        options.new_event_loop = uvloop.new_event_loop
    except ImportError:
        options.new_event_loop = asyncio.new_event_loop
    log(
        f"server loaded in {loaded - started:.1f} s, {core.engine_wait:.1f} s of it waiting for the engine to start; "
        f"rehearsed in {rehearsed - loaded:.1f} s"
    )

    gc.freeze()
    spared("preparing memory for the forks", prepare_memory)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(wire.WORKERS_ADDRESS)
    listener.listen(LISTEN_BACKLOG)
    try:
        supervise(listener, make_serve(configuration, core), options)
    except ids.Exhausted as error:
        log(f"{error}; giving up")
        os._exit(1)


if __name__ == "__main__":
    main()
