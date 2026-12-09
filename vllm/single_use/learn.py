"""Learning mode, for the lab only: count the system calls of workers that no rule of the filter decides.

A guest's kernel keeps no audit log, so a filter that only logs has no reader there. In learning mode a
worker's filter instead asks a recorder, one unconfined process forked from the supervisor, about each system
call that no rule decides and confine.CANDIDATE_SYSCALLS does not list. The recorder lets the call through
and counts it; what it counted is in the engine container's log, for seccomp_learn_report.py.
"""

import collections
import errno
import fcntl
import os
import select
import signal
import socket
import struct
import time
import traceback

from single_use import confine

# struct seccomp_notif: id, pid, flags, then struct seccomp_data: number, architecture, instruction pointer
# and six arguments. The kernel wants it zeroed before it fills it.
NOTIFICATION = struct.Struct("QIIiIQ6Q")
# struct seccomp_notif_resp: id, value, error, flags.
RESPONSE = struct.Struct("QqiI")
SECCOMP_IOCTL_NOTIF_RECV = 0xC0502100
SECCOMP_IOCTL_NOTIF_SEND = 0xC0182101
SECCOMP_USER_NOTIF_FLAG_CONTINUE = 1  # Linux 5.5
WORKER = struct.Struct("I")
# How often the recorder logs what it has counted so far, when calls were made or workers ended since.
SUMMARY_SECONDS = 10.0


def calls(counted: collections.Counter) -> str:
    return " ".join(f"{number}={count}" for number, count in sorted(counted.items()))


class Recorder:
    """Answers for the workers whose listeners it holds."""

    def __init__(self, inbox: socket.socket, output: int) -> None:
        self.inbox, self.output = inbox, output
        self.poller = select.epoll()
        self.poller.register(inbox.fileno(), select.EPOLLIN)
        # By listener: the worker and what it made.
        self.workers: dict[int, tuple[int, collections.Counter]] = {}
        self.counted: collections.Counter = collections.Counter()
        self.ended = 0
        self.summarized = (0, 0)

    def log(self, message: str) -> None:
        os.write(self.output, f"[single-use {os.getpid()}] {message}\n".encode())

    def take(self) -> None:
        """Take the listener a worker hands over."""
        named, listeners, _, _ = socket.recv_fds(self.inbox, WORKER.size, 1)
        if not listeners or len(named) != WORKER.size:
            return
        self.workers[listeners[0]] = (WORKER.unpack(named)[0], collections.Counter())
        self.poller.register(listeners[0], select.EPOLLIN)

    def answer(self, listener: int) -> None:
        """Let one waiting system call through and count it."""
        notification = bytearray(NOTIFICATION.size)
        try:
            fcntl.ioctl(listener, SECCOMP_IOCTL_NOTIF_RECV, notification)
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.EINTR):  # the call's thread is gone
                return
            raise
        identifier, _, _, number, _, _, *arguments = NOTIFICATION.unpack(notification)
        try:
            answer = RESPONSE.pack(identifier, 0, 0, SECCOMP_USER_NOTIF_FLAG_CONTINUE)
            fcntl.ioctl(listener, SECCOMP_IOCTL_NOTIF_SEND, answer)
        except OSError as error:
            if error.errno != errno.ENOENT:  # a signal interrupted the call, which is then made anew
                raise
        worker, made = self.workers[listener]
        made[number] += 1
        if number not in self.counted:
            shown = " ".join(f"{argument:#x}" for argument in arguments)
            self.log(
                f"learning: system call {number} outside the candidate list, "
                f"first made by worker {worker} with arguments {shown}"
            )
        self.counted[number] += 1

    def forget(self, listener: int) -> None:
        """The worker of this listener ended."""
        self.poller.unregister(listener)
        os.close(listener)
        worker, made = self.workers.pop(listener)
        self.ended += 1
        if made:
            self.log(f"learning: worker {worker} made {calls(made)}")

    def summarize(self) -> None:
        """Log the sum when calls were made or workers ended: a trace with no call still shows workers were heard."""
        total = sum(self.counted.values())
        if (total, self.ended) != self.summarized:
            self.summarized = (total, self.ended)
            self.log(
                f"learning: {total} calls outside the candidate list so far, "
                f"{self.ended} workers ended and {len(self.workers)} live: {calls(self.counted)}"
            )

    def run(self) -> None:
        told = time.monotonic()
        while True:
            for descriptor, events in self.poller.poll(SUMMARY_SECONDS):
                if descriptor == self.inbox.fileno():
                    self.take()
                    continue
                if events & select.EPOLLIN:
                    self.answer(descriptor)
                if events & (select.EPOLLHUP | select.EPOLLERR):
                    self.forget(descriptor)
            if time.monotonic() - told >= SUMMARY_SECONDS:
                told = time.monotonic()
                self.summarize()


def start(output: int = 2) -> tuple[socket.socket, int]:
    """Fork the recorder, which logs to `output`.

    Returns the socket a worker hands its filter's listener to, and the recorder's pid.
    """
    inbox, outbox = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    parent = os.getpid()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            confine.die_with_parent(signal.SIGKILL, parent)
            confine.close_other_descriptors({0, 1, 2, inbox.fileno(), output})
            Recorder(inbox, output).run()
        except BaseException:  # the recorder must never return into its parent's code
            traceback.print_exc()
        finally:
            os._exit(code)
    inbox.close()
    return outbox, pid
