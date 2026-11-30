"""Check how the parts of a worker's work on a request are measured for the log of stage times."""

import asyncio

import pytest
from single_use import parts


@pytest.fixture(autouse=True)
def fresh():
    parts.reset()
    yield
    parts.reset()


def test_nothing_measured_logs_nothing():
    assert parts.line() == ""


def test_each_call_of_a_measured_function_is_added_to_its_part():
    def prepare(pages: int) -> int:
        return len(bytearray(pages * 4096))

    timed = parts.measured(parts.PROCESS, prepare)
    assert timed(256) == 256 * 4096
    assert timed(256) == 256 * 4096
    (field,) = parts.line().split()
    name, _, numbers = field.partition("=")
    wall, user, system, faults, own, mapped, calls = numbers.split(",")
    assert name == parts.PROCESS
    assert calls == "2"
    assert float(wall) >= 0 and float(user) >= 0 and float(system) >= 0
    assert int(faults) >= 0
    int(own), int(mapped)


def test_a_function_that_fails_is_still_counted():
    def fail():
        raise ValueError("not media")

    timed = parts.measured(parts.FETCH, fail)
    with pytest.raises(ValueError):
        timed()
    assert parts.line().startswith(f"{parts.FETCH}=")
    assert parts.line().endswith(",1")


def test_a_coroutine_is_measured_until_it_ends():
    async def hand_off() -> str:
        await asyncio.sleep(0.01)
        return "sent"

    timed = parts.measured(parts.HAND_OFF, hand_off)
    assert asyncio.run(timed()) == "sent"
    wall = float(parts.line().partition("=")[2].split(",")[0])
    assert wall >= 10


def test_parts_are_logged_in_their_order_and_forgotten_on_reset():
    parts.measured(parts.HAND_OFF, lambda: None)()
    parts.measured(parts.FETCH, lambda: None)()
    assert [field.partition("=")[0] for field in parts.line().split()] == [parts.FETCH, parts.HAND_OFF]
    parts.reset()
    assert parts.line() == ""


def test_the_memory_of_the_process_is_read():
    own, mapped = parts.memory_kib()
    assert own > 0 and mapped > 0
