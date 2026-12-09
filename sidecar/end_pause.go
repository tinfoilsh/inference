package main

import (
	"bytes"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	// endPauseVariable is how many seconds the sidecar stays once every other
	// process of a model server that ended on its own is gone, so that the
	// next one starts that long after the last one let go of its GPUs.
	endPauseVariable = "SIDECAR_END_PAUSE_SECONDS"
	// endPauseLimit is the longest pause a config may set, in seconds.
	endPauseLimit = 600
	// endWaitLimit bounds the wait for the other processes to be gone.
	endWaitLimit    = time.Minute
	endWaitInterval = 200 * time.Millisecond
	processRoot     = "/proc"
	firstProcess    = 1
	zombieState     = 'Z'
)

// endPauseFrom reads endPauseVariable's value; none means no pause.
func endPauseFrom(value string) (time.Duration, error) {
	if value == "" {
		return 0, nil
	}
	seconds, err := strconv.Atoi(value)
	if err != nil || seconds < 1 || seconds > endPauseLimit {
		return 0, fmt.Errorf("%s must be a number of seconds from 1 to %d", endPauseVariable, endPauseLimit)
	}
	return time.Duration(seconds) * time.Second, nil
}

// pauseAtEnd holds the container for pause before it ends and is started
// again; a sidecar told to stop is not started again and leaves at once.
func pauseAtEnd(pause time.Duration, stopping *atomic.Bool) {
	if pause <= 0 || stopping.Load() {
		return
	}
	// Only the first process of a container sees just that container's
	// processes, and may end them all.
	if os.Getpid() == firstProcess {
		_ = syscall.Kill(-1, syscall.SIGKILL)
		if !waitUntil(endWaitLimit, stopping, func() bool { return othersGone(processRoot, firstProcess) }) {
			log.Printf("processes are left after %s", endWaitLimit)
		}
	}
	log.Printf("staying %s before the container ends (%s)", pause, endPauseVariable)
	waitUntil(pause, stopping, func() bool { return false })
}

// waitUntil asks done every endWaitInterval, for limit at most or until the
// sidecar is told to stop, and reports whether done came true.
func waitUntil(limit time.Duration, stopping *atomic.Bool, done func() bool) bool {
	for end := time.Now().Add(limit); !done(); time.Sleep(endWaitInterval) {
		if stopping.Load() || !time.Now().Before(end) {
			return false
		}
	}
	return true
}

// othersGone reports whether no process other than self is left under root;
// one that has ended and was not waited for holds nothing and counts as gone.
func othersGone(root string, self int) bool {
	entries, err := os.ReadDir(root)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		process, err := strconv.Atoi(entry.Name())
		if err != nil || process == self {
			continue
		}
		stat, err := os.ReadFile(filepath.Join(root, entry.Name(), "stat"))
		if err != nil {
			continue // it ended between the listing and the read
		}
		// The state follows the command name, which ends at the last ")".
		state := bytes.TrimLeft(stat[bytes.LastIndexByte(stat, ')')+1:], " ")
		if len(state) == 0 || state[0] != zombieState {
			return false
		}
	}
	return true
}
