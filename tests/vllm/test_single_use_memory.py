"""Check how the supervisor measures and bounds what request workers hold."""

import signal

import pytest
from single_use import memory

PAGE = memory.PAGE_BYTES
MIB = 1 << 20
FORKER, OTHER_PARENT = 10, 99
# Anonymous pages of the process workers are forked from.
INHERITED = 1000


def process(proc, pid: int, parent: int, anonymous: int = INHERITED, minor_faults: int = 0, name: str = "python3"):
    """Write the two files the supervisor reads about a process."""
    directory = proc / str(pid)
    directory.mkdir(parents=True)
    shared = 50
    (directory / "statm").write_text(f"5000 {anonymous + shared} {shared} 1 0 4000 0\n")
    (directory / "stat").write_text(
        f"{pid} ({name}) S {parent} {pid} {pid} 0 -1 4194304 {minor_faults} 0 0 0 1 1 0 0\n"
    )


@pytest.fixture
def proc(tmp_path):
    (tmp_path / "meminfo").write_text("MemTotal:  65536000 kB\nMemAvailable:   8388608 kB\n")
    process(tmp_path, FORKER, 1)
    return tmp_path


def test_what_the_container_can_use_is_the_lesser_of_its_limit_and_the_machine(proc, tmp_path):
    group = tmp_path / "cgroup"
    group.mkdir()
    available = 8388608 << 10
    assert memory.usable_bytes(proc, group) == available  # no limit to read
    (group / "memory.max").write_text("max\n")
    (group / "memory.current").write_text("1000\n")
    assert memory.usable_bytes(proc, group) == available  # no limit set
    (group / "memory.max").write_text(f"{64 << 30}\n")
    (group / "memory.current").write_text(f"{4 << 30}\n")
    assert memory.usable_bytes(proc, group) == available  # the machine has less than the limit leaves
    (group / "memory.current").write_text(f"{62 << 30}\n")
    assert memory.usable_bytes(proc, group) == 2 << 30  # the limit leaves less than the machine has
    (group / "memory.current").write_text(f"{65 << 30}\n")
    assert memory.usable_bytes(proc, group) == 0


def test_the_cache_of_files_on_disk_takes_no_room_under_the_limit(proc, tmp_path):
    group = tmp_path / "cgroup"
    group.mkdir()
    (group / "memory.max").write_text(f"{10 << 30}\n")
    (group / "memory.current").write_text(f"{10 << 30}\n")
    assert memory.usable_bytes(proc, group) == 0  # nothing says what the memory is
    # Model files read from disk fill the limit; a memory-backed directory holds 1 GiB of the "file" count.
    (group / "memory.stat").write_text(f"anon {3 << 30}\nfile {7 << 30}\nshmem {1 << 30}\nkernel_stack 4096\n")
    assert memory.usable_bytes(proc, group) == 6 << 30
    (group / "memory.stat").write_text(f"anon {9 << 30}\nfile {1 << 30}\nshmem {1 << 30}\n")
    assert memory.usable_bytes(proc, group) == 0  # only memory-backed files: all of it stays
    (group / "memory.stat").write_text("file many\n")
    assert memory.usable_bytes(proc, group) == 0  # an unreadable count is no cache


def test_resident_memory_and_its_part_in_huge_pages_are_read(proc, tmp_path):
    (proc / "self").mkdir()
    (proc / "self" / "statm").write_text(f"5000 {2 * MIB // PAGE} 50 1 0 4000 0\n")
    (proc / "self" / "smaps_rollup").write_text("Rss:  2048 kB\nPss:  10 kB\nAnonHugePages:  1024 kB\n")
    assert memory.resident_bytes(proc) == 2 * MIB
    assert memory.huge_page_bytes(proc, tmp_path / "no-control-group") == (MIB, None)


def test_a_kernel_without_the_summary_of_a_process_is_read_another_way(proc, tmp_path):
    (proc / "self").mkdir()
    assert memory.resident_bytes(proc) == 0
    group = tmp_path / "group"
    group.mkdir()
    assert memory.huge_page_bytes(proc, group) == (None, None)
    (group / "memory.stat").write_text(f"anon {8 * MIB}\nanon_thp {4 * MIB}\nfile 0\n")
    assert memory.huge_page_bytes(proc, group) == (None, 4 * MIB)
    one = "7f00-7f20 rw-p 0 00:00 0\nRss: 2048 kB\nAnonHugePages: 2048 kB\n"
    (proc / "self" / "smaps").write_text(one + one.replace("2048 kB\nAnon", "4096 kB\nAnon"))
    assert memory.huge_page_bytes(proc, group) == (4 * MIB, 4 * MIB)


def test_moving_memory_into_huge_pages_keeps_its_contents():
    """Whether the kernel gives huge pages depends on the machine; this holds what is true everywhere."""
    block = bytearray(b"\x5a") * (8 * memory.HUGE_PAGE_BYTES)
    moved, refused, seconds = memory.pack_into_huge_pages(seconds=2.0)
    assert moved >= 0 and refused >= 0 and seconds < 30
    assert block.count(0x5A) == len(block)


def test_the_default_budget_is_a_share_with_a_floor():
    assert memory.default_budget(20 << 30) == 10 << 30
    assert memory.default_budget(1 << 20) == memory.MINIMUM_BUDGET_BYTES


def test_a_worker_holds_what_it_allocated_and_what_it_touched(proc):
    process(proc, 20, FORKER)  # has done nothing yet
    process(proc, 21, FORKER, anonymous=INHERITED + 300)  # allocated
    process(proc, 22, FORKER, minor_faults=40)  # wrote to what it inherited
    process(proc, 23, FORKER, anonymous=INHERITED - 100, minor_faults=5)  # gave some back
    process(proc, 24, OTHER_PARENT, anonymous=INHERITED + 9000, name="not a (worker)")
    assert memory.held(proc, [FORKER]) == {20: 0, 21: 300 * PAGE, 22: 40 * PAGE, 23: 5 * PAGE}


def budget(proc, limit: int):
    killed, said = [], []
    return memory.Budget([FORKER], limit, said.append, proc, lambda pid, sent: killed.append((pid, sent))), killed, said


def test_nothing_is_killed_within_the_budget(proc):
    process(proc, 20, FORKER, anonymous=INHERITED + 100)
    process(proc, 21, FORKER, anonymous=INHERITED + 200)
    watch, killed, said = budget(proc, 300 * PAGE)
    watch.enforce()
    assert not killed and not said


def test_the_worker_that_holds_the_most_is_killed_over_the_budget(proc):
    process(proc, 20, FORKER, anonymous=INHERITED + 100)
    process(proc, 21, FORKER, anonymous=INHERITED + 200, minor_faults=10)
    process(proc, 22, FORKER, minor_faults=150)
    watch, killed, said = budget(proc, 400 * PAGE)
    watch.enforce()
    assert killed == [(21, signal.SIGKILL)]
    assert len(said) == 1 and "worker 21" in said[0]


def test_a_killed_worker_is_not_counted_while_it_goes(proc):
    process(proc, 20, FORKER, anonymous=INHERITED + 100)
    process(proc, 21, FORKER, anonymous=INHERITED + 400)
    watch, killed, said = budget(proc, 300 * PAGE)
    watch.enforce()
    # It is still there the next time, and the rest fit the budget.
    watch.enforce()
    assert killed == [(21, signal.SIGKILL)] and len(said) == 1
    # Once it has gone, its number may be given to a new worker.
    (proc / "21" / "stat").unlink()
    (proc / "21" / "statm").unlink()
    (proc / "21").rmdir()
    watch.enforce()
    process(proc, 21, FORKER, anonymous=INHERITED + 400)
    watch.enforce()
    assert killed == [(21, signal.SIGKILL)] * 2


def test_a_worker_that_ends_while_it_is_measured_is_left_out(proc):
    process(proc, 20, FORKER, anonymous=INHERITED + 100)
    (proc / "21").mkdir()  # listed, but its files are gone
    assert memory.held(proc, [FORKER]) == {20: 100 * PAGE}

    def gone(pid, sent):
        raise ProcessLookupError

    memory.Budget([FORKER], 0, lambda text: None, proc, gone).enforce()


def test_memory_the_allocator_holds_free_goes_back_to_the_kernel():
    piece = 64 << 10  # small enough that the allocator keeps it in its heap
    pieces = [b"\x01" * piece for _ in range(1024)]
    above = b"\x01" * piece  # keeps the heap from shrinking by itself
    del pieces
    before = memory.resident_bytes()
    assert memory.return_free_memory()
    after = memory.resident_bytes()
    assert before - after > 32 * MIB
    assert len(above) == piece
