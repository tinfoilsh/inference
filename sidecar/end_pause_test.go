package main

import (
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

func TestEndPauseFrom(t *testing.T) {
	for value, want := range map[string]time.Duration{"": 0, "1": time.Second, "60": time.Minute, "600": 10 * time.Minute} {
		if got, err := endPauseFrom(value); err != nil || got != want {
			t.Errorf("endPauseFrom(%q) = %v, %v; want %v", value, got, err, want)
		}
	}
	for _, value := range []string{"0", "-5", "1.5", "60s", " 60", "601", "9223372036854775807"} {
		if _, err := endPauseFrom(value); err == nil {
			t.Errorf("endPauseFrom(%q) gave no error", value)
		}
	}
}

func TestOthersGone(t *testing.T) {
	const self = 1
	processes := func(stats map[string]string) string {
		root := t.TempDir()
		for name, stat := range stats {
			if err := os.MkdirAll(filepath.Join(root, name), 0o755); err != nil {
				t.Fatal(err)
			}
			if stat == "" {
				continue
			}
			if err := os.WriteFile(filepath.Join(root, name, "stat"), []byte(stat), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return root
	}
	tests := []struct {
		name  string
		stats map[string]string
		want  bool
	}{
		{"only the sidecar", map[string]string{"1": "1 (inference-sidecar) S 0 1", "net": ""}, true},
		{"a running process", map[string]string{"1": "1 (inference-sidecar) S 0 1", "40": "40 (python3) R 1 1"}, false},
		{"a process held in the kernel", map[string]string{"1": "1 (inference-sidecar) S 0 1", "40": "40 (pt_main_thread) D 1 1"}, false},
		{"ended and not waited for", map[string]string{"1": "1 (inference-sidecar) S 0 1", "40": "40 (python3) Z 1 1"}, true},
		{"a name with a bracket and a state letter", map[string]string{"40": "40 (a) Z b) S 1 1"}, false},
		{"gone before its state was read", map[string]string{"40": ""}, true},
	}
	for _, test := range tests {
		if got := othersGone(processes(test.stats), self); got != test.want {
			t.Errorf("%s: othersGone = %v, want %v", test.name, got, test.want)
		}
	}
	if othersGone(filepath.Join(t.TempDir(), "absent"), self) {
		t.Error("othersGone is true without a process list")
	}
}

func TestPauseAtEnd(t *testing.T) {
	var stopping atomic.Bool
	started := time.Now()
	pauseAtEnd(0, &stopping)
	stopping.Store(true)
	pauseAtEnd(time.Minute, &stopping)
	if took := time.Since(started); took > time.Second {
		t.Errorf("no pause was due, and it took %s", took)
	}

	stopping.Store(false)
	time.AfterFunc(endWaitInterval, func() { stopping.Store(true) })
	started = time.Now()
	pauseAtEnd(time.Minute, &stopping)
	if took := time.Since(started); took > 5*time.Second {
		t.Errorf("a pause went on for %s after the sidecar was told to stop", took)
	}

	stopping.Store(false)
	const pause = 600 * time.Millisecond
	started = time.Now()
	pauseAtEnd(pause, &stopping)
	if took := time.Since(started); took < pause {
		t.Errorf("a pause of %s ended after %s", pause, took)
	}
}
