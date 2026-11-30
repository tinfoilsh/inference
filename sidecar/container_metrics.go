package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

const (
	cgroupRoot = "/sys/fs/cgroup"
	userGauge  = "tinfoil_container_user_id"
	modelLabel = "model_name"

	memoryStatFile     = "memory.stat"
	heldGauge          = "tinfoil_container_memory_held_bytes"
	heldPeakGauge      = "tinfoil_container_memory_held_peak_bytes"
	heldSampleInterval = 2 * time.Second
)

// heldKinds are the kinds of memory the kernel cannot drop under pressure.
var heldKinds = []string{
	"anon",
	"shmem",
	"kernel_stack",
	"pagetables",
	"sec_pagetables",
	"percpu",
	"sock",
	"vmalloc",
	"slab_unreclaimable",
}

// containerGauges maps a control group file to its gauge, if it holds a number.
var containerGauges = []struct {
	file string
	name string
}{
	{"memory.current", "tinfoil_container_memory_current_bytes"},
	{"memory.peak", "tinfoil_container_memory_peak_bytes"},
	{"memory.max", "tinfoil_container_memory_limit_bytes"},
	{"pids.current", "tinfoil_container_processes"},
}

var labelEscaper = strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)

// containerStats is appended to the metrics page; nil without a model server.
var containerStats *containerMetrics

type containerMetrics struct {
	root     string
	labels   string
	heldPeak atomic.Uint64
}

func newContainerMetrics(root, model string) *containerMetrics {
	metrics := &containerMetrics{root: root}
	if model != "" {
		metrics.labels = fmt.Sprintf(`{%s="%s"}`, modelLabel, labelEscaper.Replace(model))
	}
	return metrics
}

func (m *containerMetrics) exposition() string {
	var page strings.Builder
	for _, gauge := range containerGauges {
		raw, err := os.ReadFile(filepath.Join(m.root, gauge.file))
		if err != nil {
			continue
		}
		value, err := strconv.ParseUint(strings.TrimSpace(string(raw)), 10, 64)
		if err != nil {
			continue
		}
		fmt.Fprintf(&page, "# TYPE %s gauge\n%s%s %d\n", gauge.name, gauge.name, m.labels, value)
	}
	if held, known := m.sample(); known {
		fmt.Fprintf(&page, "# TYPE %s gauge\n%s%s %d\n", heldGauge, heldGauge, m.labels, held)
		fmt.Fprintf(&page, "# TYPE %s gauge\n%s%s %d\n", heldPeakGauge, heldPeakGauge, m.labels, m.heldPeak.Load())
	}
	return page.String()
}

// sample reads the memory the kernel cannot drop and keeps the largest reading.
func (m *containerMetrics) sample() (uint64, bool) {
	raw, err := os.ReadFile(filepath.Join(m.root, memoryStatFile))
	if err != nil {
		return 0, false
	}
	var held uint64
	known := false
	for line := range strings.SplitSeq(string(raw), "\n") {
		kind, value, _ := strings.Cut(line, " ")
		if !slices.Contains(heldKinds, kind) {
			continue
		}
		bytes, err := strconv.ParseUint(strings.TrimSpace(value), 10, 64)
		if err != nil {
			continue
		}
		held += bytes
		known = true
	}
	if !known {
		return 0, false
	}
	for peak := m.heldPeak.Load(); held > peak; peak = m.heldPeak.Load() {
		if m.heldPeak.CompareAndSwap(peak, held) {
			break
		}
	}
	return held, true
}

// watch samples between scrapes, so a short spike still shows in the peak.
func (m *containerMetrics) watch(interval time.Duration) {
	for range time.Tick(interval) {
		m.sample()
	}
}

// userLine reports the user the sidecar and the model server run as.
func (m *containerMetrics) userLine() string {
	return fmt.Sprintf("# TYPE %s gauge\n%s%s %d\n", userGauge, userGauge, m.labels, os.Getuid())
}

func (m *containerMetrics) appendTo(response *http.Response) {
	if m == nil || response.Header.Get("Content-Encoding") != "" {
		return
	}
	page := m.exposition() + m.userLine()
	response.Header.Del("Content-Length")
	response.ContentLength = -1
	response.Body = &requestBody{
		Reader: io.MultiReader(response.Body, strings.NewReader("\n"+page)),
		Closer: response.Body,
	}
}

func isMetricsPage(response *http.Response) bool {
	return response.Request != nil &&
		response.Request.Method == http.MethodGet &&
		response.Request.URL.Path == metricsPath &&
		response.StatusCode == http.StatusOK
}

// servedModelName returns the name the command serves its model under.
func servedModelName(args []string) string {
	return policy.FlagValue(args, policy.ServedModelFlag)
}
