"""Sum up, from the engine container's log, the system calls of workers in learning mode outside the candidate list.

    docker logs <engine container> 2>&1 | python3 seccomp_learn_report.py
"""

import collections
import re
import sys

HEADER = "/usr/include/x86_64-linux-gnu/asm/unistd_64.h"
# What the recorder of learning mode logs (single_use/learn.py): a worker's calls once it ended, and every
# so often all calls so far, each as number=count.
WORKER = re.compile(r"\[single-use (\d+)\] learning: worker \d+ made (.*)")
SO_FAR = re.compile(
    r"\[single-use (\d+)\] learning: \d+ calls outside the candidate list so far, (\d+) workers ended.*?: (.*)"
)
# x86-64 names in the order of their numbers as of Linux 7.0, for a machine without the kernel's header.
FIRST_NAMES = (
    "read write open close stat fstat lstat poll lseek mmap mprotect munmap brk rt_sigaction rt_sigprocmask "
    "rt_sigreturn ioctl pread64 pwrite64 readv writev access pipe select sched_yield mremap msync mincore madvise "
    "shmget shmat shmctl dup dup2 pause nanosleep getitimer alarm setitimer getpid sendfile socket connect accept "
    "sendto recvfrom sendmsg recvmsg shutdown bind listen getsockname getpeername socketpair setsockopt getsockopt "
    "clone fork vfork execve exit wait4 kill uname semget semop semctl shmdt msgget msgsnd msgrcv msgctl fcntl flock "
    "fsync fdatasync truncate ftruncate getdents getcwd chdir fchdir rename mkdir rmdir creat link unlink symlink "
    "readlink chmod fchmod chown fchown lchown umask gettimeofday getrlimit getrusage sysinfo times ptrace getuid "
    "syslog getgid setuid setgid geteuid getegid setpgid getppid getpgrp setsid setreuid setregid getgroups setgroups "
    "setresuid getresuid setresgid getresgid getpgid setfsuid setfsgid getsid capget capset rt_sigpending "
    "rt_sigtimedwait rt_sigqueueinfo rt_sigsuspend sigaltstack utime mknod uselib personality ustat statfs fstatfs "
    "sysfs getpriority setpriority sched_setparam sched_getparam sched_setscheduler sched_getscheduler "
    "sched_get_priority_max sched_get_priority_min sched_rr_get_interval mlock munlock mlockall munlockall vhangup "
    "modify_ldt pivot_root _sysctl prctl arch_prctl adjtimex setrlimit chroot sync acct settimeofday mount umount2 "
    "swapon swapoff reboot sethostname setdomainname iopl ioperm create_module init_module delete_module "
    "get_kernel_syms query_module quotactl nfsservctl getpmsg putpmsg afs_syscall tuxcall security gettid readahead "
    "setxattr lsetxattr fsetxattr getxattr lgetxattr fgetxattr listxattr llistxattr flistxattr removexattr "
    "lremovexattr fremovexattr tkill time futex sched_setaffinity sched_getaffinity set_thread_area io_setup "
    "io_destroy io_getevents io_submit io_cancel get_thread_area lookup_dcookie epoll_create epoll_ctl_old "
    "epoll_wait_old remap_file_pages getdents64 set_tid_address restart_syscall semtimedop fadvise64 timer_create "
    "timer_settime timer_gettime timer_getoverrun timer_delete clock_settime clock_gettime clock_getres "
    "clock_nanosleep exit_group epoll_wait epoll_ctl tgkill utimes vserver mbind set_mempolicy get_mempolicy mq_open "
    "mq_unlink mq_timedsend mq_timedreceive mq_notify mq_getsetattr kexec_load waitid add_key request_key keyctl "
    "ioprio_set ioprio_get inotify_init inotify_add_watch inotify_rm_watch migrate_pages openat mkdirat mknodat "
    "fchownat futimesat newfstatat unlinkat renameat linkat symlinkat readlinkat fchmodat faccessat pselect6 ppoll "
    "unshare set_robust_list get_robust_list splice tee sync_file_range vmsplice move_pages utimensat epoll_pwait "
    "signalfd timerfd_create eventfd fallocate timerfd_settime timerfd_gettime accept4 signalfd4 eventfd2 "
    "epoll_create1 dup3 pipe2 inotify_init1 preadv pwritev rt_tgsigqueueinfo perf_event_open recvmmsg fanotify_init "
    "fanotify_mark prlimit64 name_to_handle_at open_by_handle_at clock_adjtime syncfs sendmmsg setns getcpu "
    "process_vm_readv process_vm_writev kcmp finit_module sched_setattr sched_getattr renameat2 seccomp getrandom "
    "memfd_create kexec_file_load bpf execveat userfaultfd membarrier mlock2 copy_file_range preadv2 pwritev2 "
    "pkey_mprotect pkey_alloc pkey_free statx io_pgetevents rseq uretprobe uprobe"
)
# The numbers in between are not used on x86-64.
LATER_NAMES_START = 424
LATER_NAMES = (
    "pidfd_send_signal io_uring_setup io_uring_enter io_uring_register open_tree move_mount fsopen fsconfig "
    "fsmount fspick pidfd_open clone3 close_range openat2 pidfd_getfd faccessat2 process_madvise epoll_pwait2 "
    "mount_setattr quotactl_fd landlock_create_ruleset landlock_add_rule landlock_restrict_self memfd_secret "
    "process_mrelease futex_waitv set_mempolicy_home_node cachestat fchmodat2 map_shadow_stack futex_wake futex_wait "
    "futex_requeue statmount listmount lsm_get_self_attr lsm_set_self_attr lsm_list_modules mseal setxattrat "
    "getxattrat listxattrat removexattrat open_tree_attr file_getattr file_setattr listns rseq_slice_yield"
)


def built_in_names() -> dict[int, str]:
    return dict(enumerate(FIRST_NAMES.split())) | dict(enumerate(LATER_NAMES.split(), LATER_NAMES_START))


def header_names(path: str = HEADER) -> dict[int, str]:
    """The names the kernel's header gives, none where it is not installed."""
    try:
        with open(path) as header:
            return {int(number): name for name, number in re.findall(r"#define __NR_(\w+) (\d+)", header.read())}
    except OSError:
        return {}


def counts(listed: str) -> dict[int, int]:
    return {int(number): int(count) for number, count in re.findall(r"(\d+)=(\d+)", listed)}


def report(lines) -> tuple[list[tuple[str, int, int, int, int]], int]:
    """What the recorders among `lines` counted.

    For each system call, most made first: its name and number, how often it was made, how many of the workers
    that ended made it and the most that one of them made. Then how many workers ended; a worker that ended
    after the recorder's last sum without such a call is not among them.
    """
    names = built_in_names() | header_names()
    # By recorder: a restarted supervisor has a new one, which counts from nothing.
    so_far: dict[str, tuple[int, dict[int, int]]] = {}
    by_workers: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    workers: collections.Counter = collections.Counter()
    most: collections.Counter = collections.Counter()
    # Workers' lines after the recorder's last sum: workers that ended since.
    since: collections.Counter = collections.Counter()
    for line in lines:
        if found := SO_FAR.search(line):
            so_far[found[1]] = (int(found[2]), counts(found[3]))
            since[found[1]] = 0
        elif found := WORKER.search(line):
            since[found[1]] += 1
            for number, count in counts(found[2]).items():
                by_workers[found[1]][number] += count
                workers[number] += 1
                most[number] = max(most[number], count)
    total: collections.Counter = collections.Counter()
    ended = 0
    for recorder in so_far.keys() | by_workers.keys():
        told, counted = so_far.get(recorder, (0, {}))
        ended += told + since[recorder]
        # The recorder's last sum counts the workers still alive too, but may be older than the last workers' lines.
        for number in counted.keys() | by_workers[recorder].keys():
            total[number] += max(counted.get(number, 0), by_workers[recorder][number])
    rows = [
        (names.get(number, "?"), number, count, workers[number], most[number])
        for number, count in sorted(total.items(), key=lambda entry: (-entry[1], entry[0]))
    ]
    return rows, ended


def main() -> None:
    sys.stdin.reconfigure(errors="replace")
    counted, ended = report(sys.stdin)
    rows = [("call", "number", "count", "workers", "most by one"), *counted]
    width = max(len(row[0]) for row in rows)
    for name, number, count, workers, most in rows:
        print(f"{name:<{width}}  {number:>6}  {count:>8}  {workers:>7}  {most:>11}")
    print(f"{ended} workers ended; a count includes the workers still alive at the recorder's last sum")


if __name__ == "__main__":
    main()
