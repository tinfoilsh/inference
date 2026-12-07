package tests

import (
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
	tinfoilconfig "github.com/tinfoilsh/tinfoil-config"
)

// The upstream Sentence Transformers metadata selects the pooling runner,
// LAST-token pooling and L2 normalization. Keep the complete pinned snapshot;
// Qwen needs none of Nomic's HF or pooler overrides.
const qwenEmbeddingRepo = "Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

func TestSmallModelsAddsQwenWithoutReplacingABackend(t *testing.T) {
	_, config := readConfig(t, "../model-configs/small-models.json")
	// Model-container caps total 126 GiB, leaving 2 GiB for the router,
	// shim and guest operating system.
	if config.Memory != 128*1024 {
		t.Errorf("guest memory is %d MiB, want 128 GiB", config.Memory)
	}
	models := map[string]tinfoilconfig.ModelSpec{}
	containers := map[string]tinfoilconfig.Container{}
	for _, model := range config.Models {
		models[model.Name] = model
	}
	for _, container := range config.Containers {
		containers[container.Name] = container
	}
	for _, name := range []string{
		"qwen3-tts", "voxtral-tts", "voxtral-mini-4b-realtime", "whisper-large-v3-turbo",
		"nomic-embed-text", "nemotron-3-diarization", "qwen3-embedding-0-6b",
	} {
		if _, ok := models[name]; !ok {
			t.Errorf("missing model %s", name)
		}
		if _, ok := containers[name]; !ok {
			t.Errorf("missing container %s", name)
		}
	}
	const name = "qwen3-embedding-0-6b"
	model, found := models[name]
	if !found {
		t.Fatal("Qwen embedding pack is missing")
	}
	if model.Repo != qwenEmbeddingRepo {
		t.Errorf("Qwen repo is %q, want %q", model.Repo, qwenEmbeddingRepo)
	}
	if !regexp.MustCompile(`^[0-9a-f]{64}_[1-9][0-9]*_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`).MatchString(model.MPK) {
		t.Fatalf("Qwen pack %q is not an immutable model-pack root", model.MPK)
	}
	container := containers[name]
	if container.Memory != "6g" {
		t.Errorf("Qwen host-memory cap is %q, want 6g", container.Memory)
	}
	root, _, _ := strings.Cut(model.MPK, "_")
	if len(container.Command) == 0 || container.Command[0] != "/tinfoil/mpk/mpk-"+root {
		t.Fatalf("Qwen command does not mount its pinned pack: %v", container.Command)
	}
	prefixCachingDisabled := false
	for _, argument := range container.Command {
		flag, _, _ := strings.Cut(argument, "=")
		switch strings.ReplaceAll(flag, "_", "-") {
		case "--enable-prefix-caching":
			prefixCachingDisabled = false
		case "--no-enable-prefix-caching":
			prefixCachingDisabled = true
		}
	}
	if !prefixCachingDisabled {
		t.Error("Qwen must not reuse request prefixes in this initial profile")
	}
	nomic := containers["nomic-embed-text"]
	if container.Image != nomic.Image || !reflect.DeepEqual(container.Provenance, nomic.Provenance) {
		t.Error("Qwen must share the existing vLLM image and provenance")
	}
	for flag, want := range map[string]string{
		"served-model-name":      name,
		"max-model-len":          "4096",
		"max-num-batched-tokens": "4096",
		"max-num-seqs":           "16",
		"gpu-memory-utilization": "0.05",
		"port":                   "8901",
		"hf-overrides":           "",
		"pooler-config":          "",
	} {
		if got := policy.FlagValue(container.Command, flag); got != want {
			t.Errorf("Qwen --%s is %q, want %q", flag, got, want)
		}
	}
	for _, backend := range []string{"nomic-embed-text", name} {
		environment, err := containerEnvironment(containers[backend], imageEnvironment(t))
		if err != nil {
			t.Fatal(err)
		}
		if got := variable(environment, policy.RequestPolicyVariable); got != policy.PolicyStrict {
			t.Errorf("%s request policy is %q, want strict", backend, got)
		}
		if got := variable(environment, requestWorkersVariable); got != "" {
			t.Errorf("%s must keep single-use request workers, got %q", backend, got)
		}
		routes, err := requestSettings(environment).ModelServerRoutes()
		if err != nil || !slices.Equal(routes, []string{policy.RouteEmbeddings}) {
			t.Errorf("%s serves %v (%v), want embeddings only", backend, routes, err)
		}
	}
	environment, err := containerEnvironment(containers["router"], nil)
	if err != nil {
		t.Fatal(err)
	}
	settings := requestSettings(environment)
	routes, err := settings.RoutingRoutes()
	if err != nil {
		t.Fatal(err)
	}
	backends, err := settings.RoutedBackends()
	if err != nil {
		t.Fatal(err)
	}
	for backend, address := range map[string]string{
		"nomic-embed-text": "http://nomic-embed-text:8701",
		name:               "http://qwen3-embedding-0-6b:8901",
	} {
		if !slices.Equal(routes[backend], []string{policy.RouteEmbeddings}) {
			t.Errorf("router routes for %s: %v, want embeddings only", backend, routes[backend])
		}
		index := slices.IndexFunc(backends, func(b policy.Backend) bool { return b.Name == backend })
		if index < 0 || backends[index].URL.String() != address {
			t.Errorf("router must send %s to %s", backend, address)
		}
	}
}
