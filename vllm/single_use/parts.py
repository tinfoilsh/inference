"""Parts of a worker's work on one request, for the log of stage times."""

import asyncio
import functools
import inspect
import resource
import time

STATUS = "/proc/self/status"
FETCH, PROCESS, HAND_OFF = "fetch", "process", "hand_off"
# In the order they are logged.
NAMES = (FETCH, PROCESS, HAND_OFF)

_totals: dict[str, list[float]] = {}


def memory_kib() -> tuple[int, int]:
    """The calling process's resident memory of its own and its resident memory that maps files, in KiB."""
    own = mapped = 0
    try:
        with open(STATUS) as status:
            for line in status:
                if line.startswith("RssAnon:"):
                    own = int(line.split()[1])
                elif line.startswith("RssFile:"):
                    mapped = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return own, mapped


def _before() -> tuple[float, ...]:
    """The counters and then the clock, so that the clock is read nearest the call that is measured."""
    memory = memory_kib()
    used = resource.getrusage(resource.RUSAGE_THREAD)
    return (time.monotonic(), used.ru_utime, used.ru_stime, used.ru_minflt, *memory)


def _after() -> tuple[float, ...]:
    """The clock and then the counters, for the same reason."""
    now = time.monotonic()
    used = resource.getrusage(resource.RUSAGE_THREAD)
    return (now, used.ru_utime, used.ru_stime, used.ru_minflt, *memory_kib())


def _add(name: str, before: tuple[float, ...]) -> None:
    spent = [now - then for now, then in zip(_after(), before, strict=True)]
    total = _totals.setdefault(name, [0.0] * (len(spent) + 1))
    for index, amount in enumerate(spent):
        total[index] += amount
    total[-1] += 1


def measured(name: str, function):
    """`function`, with what each call of it takes added to the part `name`."""
    if asyncio.iscoroutinefunction(function):

        @functools.wraps(function)
        async def timed(*arguments, **named):
            before = _before()
            try:
                return await function(*arguments, **named)
            finally:
                _add(name, before)

    else:

        @functools.wraps(function)
        def timed(*arguments, **named):
            before = _before()
            try:
                return function(*arguments, **named)
            finally:
                _add(name, before)

    return timed


def install(core_client) -> list[str]:
    """Measure vLLM's loading of media, its processor and the engine client's hand-off. Returns the parts found."""
    found = []
    try:
        from vllm.multimodal.media.connector import MediaConnector

        # Kept the kind of method it is, whichever vLLM makes it.
        load = inspect.getattr_static(MediaConnector, "_load_data_url")
        if isinstance(load, staticmethod):
            MediaConnector._load_data_url = staticmethod(measured(FETCH, load.__func__))
        else:
            MediaConnector._load_data_url = measured(FETCH, load)
        found.append(FETCH)
    except (ImportError, AttributeError):
        pass
    try:
        from vllm.multimodal.processing.processor import BaseMultiModalProcessor

        BaseMultiModalProcessor.apply = measured(PROCESS, BaseMultiModalProcessor.apply)
        found.append(PROCESS)
    except (ImportError, AttributeError):
        pass
    core_client.add_request_async = measured(HAND_OFF, core_client.add_request_async)
    return found + [HAND_OFF]


def reset() -> None:
    _totals.clear()


def line() -> str:
    """The parts measured since the last reset, as `name=numbers` fields."""
    fields = []
    for name in NAMES:
        if total := _totals.get(name):
            wall, user, system, faults, own, mapped, calls = total
            numbers = (
                f"{1000 * wall:.2f}",
                f"{1000 * user:.2f}",
                f"{1000 * system:.2f}",
                int(faults),
                int(own),
                int(mapped),
            )
            fields.append(f"{name}={','.join(map(str, numbers))},{int(calls)}")
    return " ".join(fields)
