package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeControlGroup(t *testing.T, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(root, name), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

func TestContainerMetricsExposition(t *testing.T) {
	root := writeControlGroup(t, map[string]string{
		"memory.current": "1048576\n",
		"memory.peak":    "2097152\n",
		"memory.max":     "max\n",
		"pids.current":   "42\n",
	})

	page := newContainerMetrics(root, `model "a"`).exposition()

	for _, line := range []string{
		`tinfoil_container_memory_current_bytes{model_name="model \"a\""} 1048576`,
		`tinfoil_container_memory_peak_bytes{model_name="model \"a\""} 2097152`,
		`tinfoil_container_processes{model_name="model \"a\""} 42`,
	} {
		if !strings.Contains(page, line+"\n") {
			t.Errorf("missing %q in:\n%s", line, page)
		}
	}
	if strings.Contains(page, "tinfoil_container_memory_limit_bytes") {
		t.Errorf("an unset limit must not be reported:\n%s", page)
	}
}

func TestContainerMetricsKeepTheLargestHeldMemory(t *testing.T) {
	root := writeControlGroup(t, map[string]string{
		memoryStatFile: "anon 90\nfile 500\nshmem 50\nanon_thp 7\npagetables 6\nslab_unreclaimable 4\nslab_reclaimable 300\n",
	})
	metrics := newContainerMetrics(root, "")
	metrics.sample()
	if err := os.WriteFile(filepath.Join(root, memoryStatFile), []byte("anon 30\nfile 900\nshmem 50\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	page := metrics.exposition()

	for _, line := range []string{heldGauge + " 80", heldPeakGauge + " 150"} {
		if !strings.Contains(page, line+"\n") {
			t.Errorf("missing %q in:\n%s", line, page)
		}
	}
}

func TestContainerMetricsWithoutControlGroup(t *testing.T) {
	if page := newContainerMetrics(t.TempDir(), "").exposition(); page != "" {
		t.Errorf("expected nothing, got %q", page)
	}
}

func TestMetricsPageGainsContainerGauges(t *testing.T) {
	const upstreamPage = "vllm:num_requests_running 0\n"
	upstream := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		_, _ = io.WriteString(writer, upstreamPage)
	}))
	defer upstream.Close()
	target, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatal(err)
	}
	containerStats = newContainerMetrics(writeControlGroup(t, map[string]string{"memory.max": "68719476736\n"}), "")
	defer func() { containerStats = nil }()
	proxy := httptest.NewServer(newHandler(modelServer{upstream: target}, nil))
	defer proxy.Close()

	for path, wantGauge := range map[string]bool{metricsPath: true, "/v1/models": false} {
		response, err := http.Get(proxy.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(response.Body)
		_ = response.Body.Close()
		if err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(string(body), upstreamPage) {
			t.Errorf("%s: upstream page changed: %q", path, body)
		}
		for _, line := range []string{
			"tinfoil_container_memory_limit_bytes 68719476736\n",
			fmt.Sprintf("%s %d\n", userGauge, os.Getuid()),
		} {
			if hasGauge := strings.Contains(string(body), line); hasGauge != wantGauge {
				t.Errorf("%s: %q present=%v, want %v", path, line, hasGauge, wantGauge)
			}
		}
	}
}

func TestServedModelName(t *testing.T) {
	cases := map[string][]string{
		"":      {"vllm", "serve", "/tinfoil/models/a"},
		"alpha": {"vllm", "serve", "/tinfoil/models/a", "--served-model-name", "alpha"},
		"beta":  {"vllm", "serve", "/tinfoil/models/a", "--served-model-name=beta"},
	}
	for want, args := range cases {
		if got := servedModelName(args); got != want {
			t.Errorf("servedModelName(%v) = %q, want %q", args, got, want)
		}
	}
}
