package tests

import (
	"bytes"
	"cmp"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
	tinfoilconfig "github.com/tinfoilsh/tinfoil-config"
)

const (
	configPattern   = "../model-configs/*.json"
	imageDefinition = "../vllm/Dockerfile"
	hardwareTables  = "../vllm/models/%s/hardware.json"
	servedNameFlag  = "--served-model-name"
	portFlag        = "--port"

	// Containers in a model config must come from this repository's builds.
	imageRepository = "ghcr.io/tinfoilsh/inference/"
	modelServer     = imageRepository + "vllm@"
	speechServer    = imageRepository + "omni@"
	routingSidecar  = imageRepository + "sidecar@"
	// The diarization server has no sidecar of its own.
	diarizationServer = imageRepository + "diarize@"
	// Model weights are mounted under this directory.
	modelRoot = "/tinfoil/"

	closedEgress = "closed"
	homeVariable = "HOME"
	// The sidecar ends a model server that stops answering and counts on this
	// restart policy to start it again.
	restartPolicy = "always"

	// requestWorkersVariable is set by a config to opt a model server out of
	// single-use request workers.
	requestWorkersVariable = "SIDECAR_REQUEST_WORKERS"
	speechServerReason     = "the text-to-speech server is not vLLM's own and cannot run behind request workers yet"
	// Every setting of the sidecar starts with this.
	sidecarPrefix       = "SIDECAR_"
	sharedRequestParser = "shared"
	// refuseUnlistedVariable set to refuseUnlisted has the single-use request
	// workers refused every system call outside their list.
	refuseUnlistedVariable = "SINGLE_USE_SECCOMP_REFUSE_UNLISTED"
	refuseUnlisted         = "1"

	// workerIDsVariable is set to uniqueWorkerIDs by a config to run every
	// request worker of a model server under a user id of its own.
	workerIDsVariable = "SIDECAR_WORKER_IDS"
	uniqueWorkerIDs   = "unique"
)

var (
	// imageCommand is the command the image runs, with the config's arguments
	// and the model's per-GPU defaults appended.
	imageCommand = []string{"vllm", "serve"}

	imageVariable = regexp.MustCompile(`(?m)^ENV ([A-Z_][A-Z0-9_]*)=(\S+)$`)
	imageDigest   = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)

	// sharedParserContainers is every container that opts out of single-use
	// request workers, as "<config file>/<container>", with the reason.
	sharedParserContainers = map[string]string{
		"small-models.json/qwen3-tts":   speechServerReason,
		"small-models.json/voxtral-tts": speechServerReason,
	}

	// unlistedCallContainers is every container with single-use request
	// workers that are not refused the system calls outside their list, as
	// "<config file>/<container>", with the reason.
	unlistedCallContainers = map[string]string{}

	// processorArguments is every container whose callers may set processor
	// arguments, as "<config file>/<container>", with what they may set.
	processorArguments = map[string]string{
		"gemma4-31b.json/gemma4-31b": "max_soft_tokens=70,140,280,560,1120",
	}

	update = flag.Bool("update", false, "rewrite the model configs in the form they are kept in")

	// memberOrder is the order a config file states the members of an object
	// in, by where the object is; other members follow in canonical order.
	memberOrder = map[string][]string{
		"":                               {"cvm-version", "cpus", "memory", "gpus", "networks", "attested-keys", "models", "containers", "shim"},
		"attested-keys[]":                {"id", "key", "uid", "gid"},
		"models[]":                       {"name", "repo", "mpk", "schema"},
		"containers[]":                   {"name", "models", "image", "runtime", "user", "keys", "gpus", "memory", "shm_size", "restart", "env", "command", "tmpfs", "networks", "healthcheck"},
		"containers[].healthcheck":       {"test", "interval", "timeout", "start_period"},
		"containers[].provenance.github": {"repository", "repository_id", "workflow", "ref", "commit"},
		"shim":                           {"upstream-port", "authenticated", "authenticated-endpoints", "paths", "drain_connections", "tls-wildcard"},
	}

	// sessionKeys is every container that holds an attested key, as
	// "<config file>/<container>", with the key.
	sessionKeys = map[string]string{
		"small-models.json/router": "realtime-session",
	}
)

func TestModelConfigs(t *testing.T) {
	baseline := imageEnvironment(t)
	optedOut := map[string]bool{}
	containers := map[string]bool{}
	for _, path := range configFiles(t) {
		t.Run(filepath.Base(path), func(t *testing.T) {
			_, config := readConfig(t, path)
			for name, network := range config.Networks {
				if network.Egress != closedEgress || len(network.Allow) != 0 {
					t.Errorf("network %s must not allow egress", name)
				}
			}
			if config.ShimCfg == nil || !config.ShimCfg.DrainConnections {
				t.Error("the proxy must let requests in flight finish when the enclave stops (drain_connections)")
			}
			checkDiarizationRoutes(t, config, baseline)
			for _, container := range config.Containers {
				environment := checkContainer(t, container, baseline)
				name := filepath.Base(path) + "/" + container.Name
				containers[name] = true
				if set := variable(environment, policy.ArgumentsVariable); set != processorArguments[name] {
					t.Errorf("%s sets %s to %q, and the list of such containers says %q", name, policy.ArgumentsVariable, set, processorArguments[name])
				}
				key, file := sessionKeys[name], ""
				if key != "" {
					file = tinfoilconfig.AttestedKeysContainerDir + "/" + key + "/private_key.pem"
				}
				if held := strings.Join(container.Keys, ","); held != key || (key != "" && !strings.HasPrefix(container.Image, routingSidecar)) {
					t.Errorf("%s holds the keys %q, and the list of such containers says %q for a routing container", name, held, key)
				}
				if set := variable(environment, policy.SessionKeyVariable); set != file {
					t.Errorf("%s sets %s to %q, want %q", name, policy.SessionKeyVariable, set, file)
				}
				speech := strings.HasPrefix(container.Image, speechServer)
				if !speech && !strings.HasPrefix(container.Image, modelServer) {
					continue
				}
				switch workers := variable(environment, requestWorkersVariable); {
				case workers == sharedRequestParser && sharedParserContainers[name] == "":
					t.Errorf("%s opts out of single-use request workers; list it with its reason", name)
				case workers == sharedRequestParser:
					optedOut[name] = true
				case workers != "":
					t.Errorf("%s sets %s to %q; leave it unset", name, requestWorkersVariable, workers)
				case speech:
					t.Errorf("%s runs the text-to-speech server, which needs %s=%s and an entry in the list of opt-outs",
						name, requestWorkersVariable, sharedRequestParser)
				}
				single := variable(environment, requestWorkersVariable) != sharedRequestParser
				set := variable(environment, refuseUnlistedVariable)
				switch refuses := set == refuseUnlisted; {
				case set != "" && !refuses:
					t.Errorf("%s sets %s to %q; set it to %s or leave it unset", name, refuseUnlistedVariable, set, refuseUnlisted)
				case !single && refuses:
					t.Errorf("%s sets %s without single-use request workers", name, refuseUnlistedVariable)
				case single && !refuses && unlistedCallContainers[name] == "":
					t.Errorf("%s runs single-use request workers without %s=%s; set it, or list the container with its reason",
						name, refuseUnlistedVariable, refuseUnlisted)
				case single && refuses && unlistedCallContainers[name] != "":
					t.Errorf("%s is listed as not refusing unlisted system calls but does", name)
				}
			}
		})
	}
	for name := range sharedParserContainers {
		if !optedOut[name] {
			t.Errorf("%s is listed as opting out of single-use request workers but does not", name)
		}
	}
	for name := range unlistedCallContainers {
		if !containers[name] {
			t.Errorf("%s is listed as not refusing unlisted system calls but no config has it", name)
		}
	}
	for name := range processorArguments {
		if !containers[name] {
			t.Errorf("%s is listed with processor arguments but no config has it", name)
		}
	}
	for name := range sessionKeys {
		if !containers[name] {
			t.Errorf("%s is listed with a key but no config has it", name)
		}
	}
}

// checkContainer checks one container and returns its environment.
func checkContainer(t *testing.T, container tinfoilconfig.Container, baseline []string) []string {
	t.Helper()
	if len(container.Entrypoint) != 0 {
		t.Errorf("%s: the entrypoint must stay the image's own", container.Name)
	}
	if container.ReadOnly != nil && !*container.ReadOnly {
		t.Errorf("%s: the root filesystem must stay read-only", container.Name)
	}
	if len(container.Devices) != 0 {
		t.Errorf("%s: added devices are not allowed", container.Name)
	}
	if container.CVMAdmin || container.SealRegister || container.Attestation {
		t.Errorf("%s: a model container gets none of the enclave's own interfaces", container.Name)
	}
	if container.PidMode != "" || container.IPC != "" {
		t.Errorf("%s: the process and IPC namespaces must stay the container's own", container.Name)
	}
	if len(container.Ports)+len(container.Volumes)+len(container.PersistentVolumes) != 0 {
		t.Errorf("%s: published ports and volumes are not allowed", container.Name)
	}
	if len(container.Secrets) != 0 {
		t.Errorf("%s: a model container holds no secrets", container.Name)
	}
	if container.Restart != restartPolicy {
		t.Errorf("%s: restart is %q, want %q", container.Name, container.Restart, restartPolicy)
	}
	environment, err := containerEnvironment(container, baseline)
	if err != nil {
		t.Fatalf("%s: %v", container.Name, err)
	}
	if err := checkPrivileges(container, environment); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	switch {
	case strings.HasPrefix(container.Image, modelServer), strings.HasPrefix(container.Image, speechServer):
		checkModelServer(t, container, environment)
	case strings.HasPrefix(container.Image, routingSidecar):
		checkRoutingSidecar(t, container, environment)
	case strings.HasPrefix(container.Image, diarizationServer):
		checkDiarizationServer(t, container, environment)
	default:
		t.Errorf("%s: image %q is not built by this repository", container.Name, container.Image)
	}
	return environment
}

// checkRoutingSidecar covers a container that only forwards requests to the
// model servers beside it.
func checkRoutingSidecar(t *testing.T, container tinfoilconfig.Container, environment []string) {
	t.Helper()
	if len(container.Command) != 0 {
		t.Errorf("%s: a routing sidecar takes no command", container.Name)
	}
	settings := requestSettings(environment)
	if _, err := settings.RoutedBackends(); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	if _, err := settings.RoutingRoutes(); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
}

// diarizationFlags are the flags a config may pass to the diarization server.
var diarizationFlags = []string{servedNameFlag, portFlag}

// checkDiarizationServer covers the diarization server's own launch.
func checkDiarizationServer(t *testing.T, container tinfoilconfig.Container, environment []string) {
	t.Helper()
	checkHome(t, container, environment)
	for _, entry := range environment {
		if strings.HasPrefix(entry, sidecarPrefix) {
			t.Errorf("%s: %s is set, and the diarization server has no sidecar to read it", container.Name, entry)
		}
	}
	command := container.Command
	if len(command) == 0 || !strings.HasPrefix(command[0], modelRoot) || filepath.Clean(command[0]) != command[0] {
		t.Errorf("%s: the command must start with a clean model path under %s", container.Name, modelRoot)
		return
	}
	if len(command)%2 != 1 {
		t.Errorf("%s: every flag after the model path needs a value", container.Name)
	}
	for index := 1; index < len(command); index += 2 {
		if !slices.Contains(diarizationFlags, command[index]) {
			t.Errorf("%s: %s is not a flag a config may pass to the diarization server", container.Name, command[index])
		}
	}
}

// checkDiarizationRoutes requires a routing sidecar that enforces its request
// policy and gives the backend at each diarization server the diarization
// route and no other: that policy is all that stands in front of the server.
func checkDiarizationRoutes(t *testing.T, config *tinfoilconfig.Config, baseline []string) {
	t.Helper()
	routes, mode := map[string][]string{}, ""
	var backends []policy.Backend
	for _, container := range config.Containers {
		if !strings.HasPrefix(container.Image, routingSidecar) {
			continue
		}
		if environment, err := containerEnvironment(container, baseline); err == nil {
			settings := requestSettings(environment)
			routes, _ = settings.RoutingRoutes()
			backends, _ = settings.RoutedBackends()
			mode = settings.Policy
		}
	}
	for _, container := range config.Containers {
		if !strings.HasPrefix(container.Image, diarizationServer) {
			continue
		}
		address := container.Name + ":" + policy.FlagValue(container.Command, strings.TrimPrefix(portFlag, "--"))
		index := slices.IndexFunc(backends, func(backend policy.Backend) bool { return backend.URL.Host == address })
		if index < 0 {
			t.Errorf("%s: no backend of the routing sidecar is at %s", container.Name, address)
			continue
		}
		name := backends[index].Name
		if admitted := routes[name]; !slices.Equal(admitted, []string{policy.RouteDiarization}) {
			t.Errorf("%s: the routing sidecar gives %q the routes %v, want only %s", container.Name, name, admitted, policy.RouteDiarization)
		}
		if mode != policy.PolicyStrict {
			t.Errorf("%s: the routing sidecar runs with %s=%q, want %s", container.Name, policy.RequestPolicyVariable, mode, policy.PolicyStrict)
		}
	}
}

// requestSettings reads the request policy variables the way the sidecar
// does at start.
func requestSettings(environment []string) policy.Settings {
	return policy.SettingsFrom(func(name string) string { return variable(environment, name) })
}

// variable returns the value environment gives name, where a later entry
// wins, or "" when it is not set.
func variable(environment []string, name string) string {
	value := ""
	for _, entry := range environment {
		if setting, found := strings.CutPrefix(entry, name+"="); found {
			value = setting
		}
	}
	return value
}

// switchedOnVariables must be "1" for every model server, with why.
var switchedOnVariables = map[string]string{
	// Left unset, vLLM asks the driver whether the GPU is in confidential
	// mode and takes a failed query for "no", which turns the copy paths of
	// an ordinary GPU back on.
	"VLLM_CONFIDENTIAL_COMPUTE": "the server must not depend on detecting the GPU's confidential mode",
	// FlashInfer fetches prebuilt kernels from the network unless this is set.
	"FLASHINFER_NO_DOWNLOAD": "kernels come from the image only",
}

func checkModelServer(t *testing.T, container tinfoilconfig.Container, environment []string) {
	t.Helper()
	checkHome(t, container, environment)
	for name, reason := range switchedOnVariables {
		if set := variable(environment, name); set != "1" {
			t.Errorf("%s: %s is %q, want \"1\": %s", container.Name, name, set, reason)
		}
	}
	command := append(append([]string{}, imageCommand...), container.Command...)
	if err := policy.CheckLaunch(command, environment); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	routes, err := requestSettings(environment).ModelServerRoutes()
	if err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	if err := policy.CheckServedModel(routes, policy.FlagValue(command, policy.ServedModelFlag)); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	if err := checkEffortMap(command); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	if err := checkChatFlags(routes, command); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	if err := checkSpreadOverGPUs(command, environment); err != nil {
		t.Errorf("%s: %v", container.Name, err)
	}
	for gpu, defaults := range hardwareDefaults(t, container.Command) {
		if err := policy.CheckLaunch(append(command, defaults...), environment); err != nil {
			t.Errorf("%s with the defaults for GPU %s: %v", container.Name, gpu, err)
		}
	}
}

const effortMapFlag = "reasoning-effort-map"

// requestEfforts are the reasoning efforts a request may name.
var requestEfforts = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// servedEfforts lists, by served name, the efforts a model serves as asked;
// a model not listed serves every request effort. A listed model's effort map
// must send every request effort to one of its own.
var servedEfforts = map[string][]string{
	"deepseek-v4-1-flash":      {"none", "low", "high", "xhigh", "max"},
	"deepseek-v4-1-flash-1214": {"none", "low", "high", "xhigh", "max"},
	"kimi-k3-1-pro":            {"none", "low", "medium", "high", "max"},
	// The template reads any other effort, none included, as max.
	"glm-5-3":                {"low", "high", "max"},
	"gpt-oss-120b":           {"low", "medium", "high"},
	"gpt-oss-safeguard-120b": {"low", "medium", "high"},
}

// checkEffortMap reports a reasoning effort map that leaves a request effort
// on one the model does not serve.
func checkEffortMap(command []string) error {
	set := false
	for _, argument := range command {
		name, _, _ := strings.Cut(strings.TrimPrefix(argument, "--"), "=")
		name = strings.ReplaceAll(name, "_", "-")
		if name == effortMapFlag {
			set = true
		} else if strings.HasPrefix(name, effortMapFlag+".") {
			return fmt.Errorf("give --%s as one JSON object, so the whole map is checked", effortMapFlag)
		}
	}
	if !set {
		return nil
	}
	value := policy.FlagValue(command, effortMapFlag)
	model := policy.FlagValue(command, policy.ServedModelFlag)
	served, listed := servedEfforts[model]
	if !listed {
		return fmt.Errorf("--%s is set for %q, which serves every effort as asked", effortMapFlag, model)
	}
	var effortMap map[string]string
	if err := json.Unmarshal([]byte(value), &effortMap); err != nil {
		return fmt.Errorf("--%s must be a JSON object of efforts: %w", effortMapFlag, err)
	}
	for from := range effortMap {
		if !slices.Contains(requestEfforts, from) {
			return fmt.Errorf("--%s maps %q, which is not a request effort", effortMapFlag, from)
		}
		if slices.Contains(served, from) {
			return fmt.Errorf("--%s maps %q, which %s serves as asked", effortMapFlag, from, model)
		}
	}
	for _, effort := range requestEfforts {
		if sent := cmp.Or(effortMap[effort], effort); !slices.Contains(served, sent) {
			return fmt.Errorf("--%s sends %q to %q, which %s does not serve (it serves %v)", effortMapFlag, effort, sent, model, served)
		}
	}
	return nil
}

func TestEffortMapsSendEveryEffortToAServedOne(t *testing.T) {
	serving := func(model, effortMap string) []string {
		return []string{"vllm", "serve", "/tinfoil/model", "--" + policy.ServedModelFlag, model, "--" + effortMapFlag, effortMap}
	}
	admitted := [][]string{
		serving("deepseek-v4-1-flash", `{"minimal":"low","medium":"high"}`),
		serving("kimi-k3-1-pro", `{"minimal":"low","xhigh":"max"}`),
		serving("glm-5-3", `{"none":"low","minimal":"low","medium":"high","xhigh":"max"}`),
		serving("gpt-oss-120b", `{"none":"low","minimal":"low","xhigh":"high","max":"high"}`),
		{"vllm", "serve", "/tinfoil/model", "--" + policy.ServedModelFlag, "llama3-3-70b"},
	}
	for _, command := range admitted {
		if err := checkEffortMap(command); err != nil {
			t.Errorf("%q refused: %v", strings.Join(command, " "), err)
		}
	}
	refused := map[string][]string{
		"an effort left unserved":       serving("deepseek-v4-1-flash", `{"minimal":"low"}`),
		"an effort sent to an unserved": serving("deepseek-v4-1-flash", `{"minimal":"low","medium":"medium"}`),
		"a served effort remapped":      serving("deepseek-v4-1-flash", `{"minimal":"low","medium":"high","high":"max"}`),
		"a key that is not an effort":   serving("gpt-oss-120b", `{"none":"low","minimal":"low","xhigh":"high","max":"high","off":"low"}`),
		"a model not listed":            serving("inkling-2-small", `{"minimal":"low"}`),
		"a map that is not an object":   serving("glm-5-3", `["low"]`),
		"a map with no value":           serving("glm-5-3", ""),
		"a map given key by key": {"vllm", "serve", "/tinfoil/model", "--" + policy.ServedModelFlag, "deepseek-v4-1-flash",
			"--" + effortMapFlag + ".minimal=low", "--" + effortMapFlag + ".medium=high"},
	}
	for name, command := range refused {
		if checkEffortMap(command) == nil {
			t.Errorf("%s: %q was admitted", name, strings.Join(command, " "))
		}
	}
}

// switched reports whether command names the switch name, and whether the
// last time it does turns it on.
func switched(command []string, name string) (named, on bool) {
	for _, argument := range command {
		spelled, isFlag := strings.CutPrefix(argument, "--")
		if !isFlag {
			continue
		}
		switch strings.ReplaceAll(spelled, "_", "-") {
		case name:
			named, on = true, true
		case "no-" + name:
			named, on = true, false
		}
	}
	return named, on
}

// chatFlags are what a model server that serves chat completions and
// responses passes: the flag, the value it takes ("" for a switch it turns
// on) and why.
var chatFlags = []struct{ name, value, reason string }{
	{"scheduling-policy", "priority", "the router lowers the queue priority of callers over their limits, and only a priority queue reads it"},
	{"enable-prompt-tokens-details", "", "billing reads the cached prompt tokens from the usage of each completion and response"},
}

// checkChatFlags reports a model server that serves chat completions and
// responses without chatFlags. A server without a request policy forwards
// every path, so it serves them too.
func checkChatFlags(routes, command []string) error {
	if routes != nil && !slices.Contains(routes, policy.RouteChat) {
		return nil
	}
	for _, flag := range chatFlags {
		if _, on := switched(command, flag.name); flag.value == "" && !on {
			return fmt.Errorf("--%s is not on: %s", flag.name, flag.reason)
		}
		if set := policy.FlagValue(command, flag.name); flag.value != "" && set != flag.value {
			return fmt.Errorf("--%s is %q, want %q: %s", flag.name, set, flag.value, flag.reason)
		}
	}
	return nil
}

func TestChatServersQueueByPriorityAndCountCachedTokens(t *testing.T) {
	chat := []string{policy.RouteChat}
	serving := func(arguments ...string) []string {
		return append([]string{"vllm", "serve", "/tinfoil/model"}, arguments...)
	}
	complete := serving("--scheduling-policy", "priority", "--enable-prompt-tokens-details")
	admitted := []struct {
		name    string
		routes  []string
		command []string
	}{
		{"a chat server with both", chat, complete},
		{"both spelled with underscores", chat, serving("--scheduling_policy=priority", "--enable_prompt_tokens_details")},
		{"a server without chat", []string{policy.RouteEmbeddings}, serving()},
	}
	for _, test := range admitted {
		if err := checkChatFlags(test.routes, test.command); err != nil {
			t.Errorf("%s was refused: %v", test.name, err)
		}
	}
	refused := []struct {
		name    string
		routes  []string
		command []string
	}{
		{"no priority queue", chat, serving("--enable-prompt-tokens-details")},
		{"a first-come queue", chat, serving("--scheduling-policy", "fcfs", "--enable-prompt-tokens-details")},
		{"no cached token counts", chat, serving("--scheduling-policy", "priority")},
		{"cached token counts turned back off", chat, append(slices.Clone(complete), "--no-enable-prompt-tokens-details")},
		{"chat beside another route", []string{policy.RouteTranscription, policy.RouteChat}, serving("--scheduling-policy", "priority")},
		{"a server without a request policy", nil, serving()},
	}
	for _, test := range refused {
		if checkChatFlags(test.routes, test.command) == nil {
			t.Errorf("%s was admitted", test.name)
		}
	}
}

const (
	tensorParallelFlag = "tensor-parallel-size"
	tuningFlag         = "enable-flashinfer-autotune"
	// Set to "0", it keeps vLLM's all-reduce off symmetric memory, which fails
	// in a confidential guest.
	symmetricMemoryVariable = "VLLM_ALLREDUCE_USE_SYMM_MEM"
	// The image keeps the FlashInfer kernel choices measured for a served
	// model here, in one of kernelChoiceStores, and the launcher copies them
	// into the server's cache at start.
	kernelChoices = "../vllm/models/%s/vllm-cache/%s"
)

var kernelChoiceStores = []string{"flashinfer_autotune_cache", "flashinfer_autotune_v2"}

// checkSpreadOverGPUs reports a model server on more than one GPU that
// reduces over symmetric memory, or that measures FlashInfer kernels at every
// start: every rank measures, which can take longer than loading the weights.
func checkSpreadOverGPUs(command, environment []string) error {
	ranks, err := strconv.Atoi(policy.FlagValue(command, tensorParallelFlag))
	if err != nil || ranks < 2 {
		return nil
	}
	if set := variable(environment, symmetricMemoryVariable); set != "0" {
		return fmt.Errorf("%s is %q on %d GPUs, want \"0\": the all-reduce over symmetric memory fails in a confidential guest",
			symmetricMemoryVariable, set, ranks)
	}
	if named, on := switched(command, tuningFlag); named && !on {
		return nil
	}
	model := policy.FlagValue(command, policy.ServedModelFlag)
	for _, store := range kernelChoiceStores {
		if info, err := os.Stat(fmt.Sprintf(kernelChoices, model, store)); err == nil && info.IsDir() {
			return nil
		}
	}
	return fmt.Errorf("on %d GPUs pass --no-%s, or ship the kernel choices measured for %q, so that every rank does not measure them at every start",
		ranks, tuningFlag, model)
}

func TestServersOnSeveralGPUsSkipSymmetricMemoryAndTuningAtStart(t *testing.T) {
	serving := func(model, ranks string, arguments ...string) []string {
		return append([]string{"vllm", "serve", "/tinfoil/model", "--" + policy.ServedModelFlag, model, "--" + tensorParallelFlag, ranks}, arguments...)
	}
	const unmeasured = "a-model-without-kernel-choices"
	apart := []string{symmetricMemoryVariable + "=0"}
	untuned := "--no-" + tuningFlag
	admitted := []struct {
		name        string
		command     []string
		environment []string
	}{
		{"one GPU", serving(unmeasured, "1"), nil},
		{"tuning off", serving(unmeasured, "4", untuned), apart},
		{"tuning off with underscores", serving(unmeasured, "4", "--no_enable_flashinfer_autotune"), apart},
		{"kernel choices for each rank", serving("deepseek-v4-1-flash", "4"), apart},
		{"kernel choices in the store FlashInfer manages", serving("gpt-oss-120b", "2"), apart},
	}
	for _, test := range admitted {
		if err := checkSpreadOverGPUs(test.command, test.environment); err != nil {
			t.Errorf("%s was refused: %v", test.name, err)
		}
	}
	refused := []struct {
		name        string
		command     []string
		environment []string
	}{
		{"symmetric memory left on", serving(unmeasured, "4", untuned), nil},
		{"symmetric memory turned on", serving(unmeasured, "4", untuned), []string{symmetricMemoryVariable + "=1"}},
		{"tuning left on", serving(unmeasured, "4"), apart},
		{"tuning turned back on", serving(unmeasured, "8", untuned, "--"+tuningFlag), apart},
	}
	for _, test := range refused {
		if checkSpreadOverGPUs(test.command, test.environment) == nil {
			t.Errorf("%s was admitted", test.name)
		}
	}
}

// unprivilegedUser matches a numeric user and group, neither of them root.
var unprivilegedUser = regexp.MustCompile(`^[1-9][0-9]*:[1-9][0-9]*$`)

var (
	// rootUsers are the ways a container starts as root: no user, or root's numbers.
	rootUsers = []string{"", "0:0"}

	// workerIDCapabilities are what a model server adds to give every request
	// worker a user id of its own and to end it, and what no other container adds.
	workerIDCapabilities = []string{"KILL", "SETGID", "SETUID"}
)

// checkPrivileges holds a container to a user other than root and to no added
// capability. A model server that runs every request worker under a user id
// of its own is the exception: it starts as root with workerIDCapabilities and
// no other, and the owner its home's mount names is who its engine runs as.
func checkPrivileges(container tinfoilconfig.Container, environment []string) error {
	ids := variable(environment, workerIDsVariable)
	if ids == "" {
		if len(container.CapAdd) != 0 {
			return errors.New("added capabilities are not allowed")
		}
		if !unprivilegedUser.MatchString(container.User) {
			return fmt.Errorf("user %q must be a numeric user and group other than root", container.User)
		}
		return nil
	}
	home := strings.Split(container.Tmpfs[variable(environment, homeVariable)], ",")
	switch {
	case ids != uniqueWorkerIDs:
		return fmt.Errorf("%s is %q, want %q or nothing", workerIDsVariable, ids, uniqueWorkerIDs)
	case !strings.HasPrefix(container.Image, modelServer) || variable(environment, requestWorkersVariable) != "":
		return fmt.Errorf("%s is for a model server with single-use request workers", workerIDsVariable)
	case !slices.Contains(rootUsers, container.User):
		return fmt.Errorf("with %s the container starts as root, and its user is %q", workerIDsVariable, container.User)
	case !slices.Equal(slices.Sorted(slices.Values(container.CapAdd)), workerIDCapabilities):
		return fmt.Errorf("with %s the added capabilities are %v and no other, not %v", workerIDsVariable, workerIDCapabilities, container.CapAdd)
	case !unprivilegedUser.MatchString(mountOption(home, "uid") + ":" + mountOption(home, "gid")):
		return fmt.Errorf("with %s the home's mount names the user and group the engine runs as, neither of them root", workerIDsVariable)
	}
	return nil
}

// mountOption returns the value the options of a mount give name, or "". Of an
// option given more than once the last one counts, as it does at the mount.
func mountOption(options []string, name string) string {
	for index := len(options) - 1; index >= 0; index-- {
		if value, found := strings.CutPrefix(options[index], name+"="); found {
			return value
		}
	}
	return ""
}

// checkHome requires the model server's home, where its caches go, to be a
// scratch mount owned by the user it runs as.
func checkHome(t *testing.T, container tinfoilconfig.Container, environment []string) {
	t.Helper()
	home := ""
	for _, entry := range environment {
		if value, isHome := strings.CutPrefix(entry, homeVariable+"="); isHome {
			home = value
		}
	}
	options, mounted := container.Tmpfs[home]
	if home == "" || !mounted {
		t.Errorf("%s: %s must name one of the container's tmpfs mounts", container.Name, homeVariable)
		return
	}
	if variable(environment, workerIDsVariable) != "" {
		// The container starts as root, and checkPrivileges reads the owner.
		return
	}
	user, group, _ := strings.Cut(container.User, ":")
	settings := strings.Split(options, ",")
	if !slices.Contains(settings, "uid="+user) || !slices.Contains(settings, "gid="+group) {
		t.Errorf("%s: the tmpfs at %s must be owned by user %s and group %s", container.Name, home, user, group)
	}
}

func TestOnlyAModelServerWithAUserIDPerWorkerStartsAsRootWithCapabilities(t *testing.T) {
	const home = "/home/model"
	owned := map[string]string{home: "size=2g,mode=0700,exec,uid=65534,gid=65534"}
	usual := []string{homeVariable + "=" + home}
	unique := append(slices.Clone(usual), workerIDsVariable+"="+uniqueWorkerIDs)
	server := func(user string, added ...string) tinfoilconfig.Container {
		return tinfoilconfig.Container{Image: modelServer + "sha256:0", User: user, CapAdd: added, Tmpfs: owned}
	}
	admitted := []struct {
		name        string
		container   tinfoilconfig.Container
		environment []string
	}{
		{"a user other than root and no capability", server("65534:65534"), usual},
		{"root with the capabilities for worker ids", server("", "SETUID", "SETGID", "KILL"), unique},
		{"root by its numbers", server("0:0", "KILL", "SETGID", "SETUID"), unique},
	}
	for _, test := range admitted {
		if err := checkPrivileges(test.container, test.environment); err != nil {
			t.Errorf("%s was refused: %v", test.name, err)
		}
	}

	elsewhere := func(image string) tinfoilconfig.Container {
		container := server("", workerIDCapabilities...)
		container.Image = image + "sha256:0"
		return container
	}
	mounted := func(options string) tinfoilconfig.Container {
		container := server("", workerIDCapabilities...)
		container.Tmpfs = map[string]string{home: options}
		return container
	}
	refused := []struct {
		name        string
		container   tinfoilconfig.Container
		environment []string
	}{
		{"root without the setting", server(""), usual},
		{"the capabilities without the setting", server("65534:65534", workerIDCapabilities...), usual},
		{"one capability without the setting", server("65534:65534", "KILL"), usual},
		{"the setting with a user other than root", server("65534:65534", workerIDCapabilities...), unique},
		{"the setting with a user of root's group", server("65534:0", workerIDCapabilities...), unique},
		{"the setting without capabilities", server(""), unique},
		{"a capability missing", server("", "SETUID", "SETGID"), unique},
		{"a capability more", server("", "KILL", "SETGID", "SETUID", "SYS_NICE"), unique},
		{"a capability twice", server("", "KILL", "KILL", "SETGID", "SETUID"), unique},
		{"a value that is not known", server("", workerIDCapabilities...), append(slices.Clone(usual), workerIDsVariable+"=1")},
		{"vLLM's own server parsing requests", server("", workerIDCapabilities...), append(slices.Clone(unique), requestWorkersVariable+"="+sharedRequestParser)},
		{"the text-to-speech server", elsewhere(speechServer), unique},
		{"a routing sidecar", elsewhere(routingSidecar), unique},
		{"the diarization server", elsewhere(diarizationServer), unique},
		{"a home that names no owner", mounted("size=2g,mode=0700,exec"), unique},
		{"a home that root owns", mounted("size=2g,mode=0700,exec,uid=0,gid=0"), unique},
		{"a home of root's group", mounted("size=2g,mode=0700,exec,uid=65534,gid=0"), unique},
		{"a home whose owner a later option makes root", mounted("size=2g,mode=0700,exec,uid=65534,gid=65534,uid=0"), unique},
		{"no home", server("", workerIDCapabilities...), []string{workerIDsVariable + "=" + uniqueWorkerIDs}},
	}
	for _, test := range refused {
		if checkPrivileges(test.container, test.environment) == nil {
			t.Errorf("%s was admitted", test.name)
		}
	}
}

// hardwareDefaults returns the flags the launcher may add for the served
// model, for each GPU its table names.
func hardwareDefaults(t *testing.T, arguments []string) map[string][]string {
	t.Helper()
	index := slices.Index(arguments, servedNameFlag)
	if index < 0 || index+1 >= len(arguments) {
		return nil
	}
	data, err := os.ReadFile(fmt.Sprintf(hardwareTables, arguments[index+1]))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Defaults []struct {
			Flag  string             `json:"flag"`
			ByGPU map[string]*string `json:"by_gpu"`
		} `json:"defaults"`
	}
	if err := json.Unmarshal(data, &table); err != nil {
		t.Fatal(err)
	}
	defaults := map[string][]string{}
	for _, entry := range table.Defaults {
		for gpu, value := range entry.ByGPU {
			if value != nil {
				defaults[gpu] = append(defaults[gpu], entry.Flag, *value)
			}
		}
	}
	return defaults
}

// imageEnvironment returns the variables the vLLM image sets.
func imageEnvironment(t *testing.T) []string {
	t.Helper()
	data, err := os.ReadFile(imageDefinition)
	if err != nil {
		t.Fatal(err)
	}
	var environment []string
	for _, match := range imageVariable.FindAllStringSubmatch(string(data), -1) {
		environment = append(environment, match[1]+"="+match[2])
	}
	return environment
}

// containerEnvironment lays the config's variables over the image's.
func containerEnvironment(container tinfoilconfig.Container, baseline []string) ([]string, error) {
	environment := append([]string{}, baseline...)
	for _, entry := range container.Env {
		switch value := entry.(type) {
		case string:
			// A variable named without a value is filled in by the platform at launch.
			if strings.HasPrefix(value, sidecarPrefix) {
				return nil, fmt.Errorf("%s must be given its value in the config", value)
			}
			environment = append(environment, value+"=")
		case map[string]any:
			for name, setting := range value {
				environment = append(environment, fmt.Sprintf("%s=%v", name, setting))
			}
		default:
			return nil, fmt.Errorf("unexpected environment entry %v", entry)
		}
	}
	return environment, nil
}

// TestConfigsPinOneBuild keeps every container of a config on one build of
// each image. Configs are released one by one and may pin different builds.
func TestConfigsPinOneBuild(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		pinned := map[string][]string{}
		for _, container := range config.Containers {
			name, digest, found := strings.Cut(container.Image, "@")
			if !found || !imageDigest.MatchString(digest) {
				t.Errorf("%s: %s: image %q is not pinned by digest", filepath.Base(path), container.Name, container.Image)
				continue
			}
			if !slices.Contains(pinned[name], digest) {
				pinned[name] = append(pinned[name], digest)
			}
		}
		for name, digests := range pinned {
			if len(digests) > 1 {
				t.Errorf("%s: %s is pinned to %d builds: %v", filepath.Base(path), name, len(digests), digests)
			}
		}
	}
}

// The control plane refuses to deploy a guest of any other size. These copy
// its lists; widen them only after it accepts the new value.
var (
	deployableCPUs     = []int{2, 4, 8, 16, 32, 56, 64, 120, 128}
	deployableMemoryMB = []int{2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576, 1966080}
	deployableGPUs     = []int{1, 2, 4, 8}
)

func TestConfigsAskForADeployableGuest(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		name := filepath.Base(path)
		if !slices.Contains(deployableCPUs, config.CPUs) {
			t.Errorf("%s: cpus %d is not one of %v", name, config.CPUs, deployableCPUs)
		}
		if !slices.Contains(deployableMemoryMB, config.Memory) {
			t.Errorf("%s: memory %d is not one of %v", name, config.Memory, deployableMemoryMB)
		}
		if config.GPUs != 0 && !slices.Contains(deployableGPUs, config.GPUs) {
			t.Errorf("%s: gpus %d is not one of %v", name, config.GPUs, deployableGPUs)
		}
	}
}

// publicPaths are what the shim may serve without a credential: the health
// of the enclave and the names of its models.
var publicPaths = []string{"/health", "/v1/models"}

// TestConfigsAskForACredentialOnAllButPublicPaths keeps every other path a
// config opens, its metrics included, behind the caller's credential. The
// stop path is the sidecar's to check.
func TestConfigsAskForACredentialOnAllButPublicPaths(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		name := filepath.Base(path)
		shim := config.ShimCfg
		if !shim.Authenticated {
			t.Errorf("%s: the shim must check credentials (authenticated)", name)
			continue
		}
		var checked []string
		if shim.AuthenticatedEndpoints != nil {
			checked = *shim.AuthenticatedEndpoints
		}
		for _, opened := range shim.Paths {
			if !slices.Contains(publicPaths, opened) && opened != stopPath && !slices.Contains(checked, opened) {
				t.Errorf("%s: %s is served without a credential; list it in authenticated-endpoints", name, opened)
			}
		}
	}
}

// stopPath is where the sidecar is asked to stop a request it streams.
const stopPath = "/tinfoil/stop"

// stoppablePath is the path whose streams the sidecar can stop.
const stoppablePath = "/v1/chat/completions"

// TestConfigsOpenTheStopPathBesideThePathItStops keeps the stop path open
// wherever the shim opens the path whose streams can be stopped, and only
// there: a stream says that it can be stopped, and a shim without the path
// would refuse the stop. The shim checks no credential on the path. The
// sidecar checks a stop itself, by the id and the credential of the request
// it names, and the shim would refuse the stop of a request whose credential
// has run out or been paused since the request began.
func TestConfigsOpenTheStopPathBesideThePathItStops(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		shim := config.ShimCfg
		stoppable := slices.Contains(shim.Paths, stoppablePath)
		if opened := slices.Contains(shim.Paths, stopPath); opened != stoppable {
			t.Errorf("%s: %s is open: %t, and %s is open: %t", filepath.Base(path), stopPath, opened, stoppablePath, stoppable)
		}
		if shim.AuthenticatedEndpoints != nil && slices.Contains(*shim.AuthenticatedEndpoints, stopPath) {
			t.Errorf("%s: the shim checks a credential on %s; leave it out of authenticated-endpoints", filepath.Base(path), stopPath)
		}
	}
}

const (
	listenVariable = "SIDECAR_LISTEN"
	// The sidecar listens here when neither listenVariable nor --port says otherwise.
	sidecarListenPort = "8000"
)

// TestTheShimForwardsToThePortItsUpstreamListensOn keeps the shim's upstream
// port on the container it forwards to: a routing sidecar, or a model server.
func TestTheShimForwardsToThePortItsUpstreamListensOn(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		name := filepath.Base(path)
		index := slices.IndexFunc(config.Containers, func(container tinfoilconfig.Container) bool {
			return container.Name == config.ShimCfg.UpstreamContainer
		})
		if index < 0 {
			t.Errorf("%s: the shim forwards to %q, which is not a container", name, config.ShimCfg.UpstreamContainer)
			continue
		}
		upstream := config.Containers[index]
		environment, err := containerEnvironment(upstream, nil)
		if err != nil {
			t.Fatalf("%s: %s: %v", name, upstream.Name, err)
		}
		listens := cmp.Or(variable(environment, listenVariable), policy.FlagValue(upstream.Command, strings.TrimPrefix(portFlag, "--")), sidecarListenPort)
		if forwards := strconv.Itoa(config.ShimCfg.UpstreamPort); forwards != listens {
			t.Errorf("%s: the shim forwards to port %s, and %s listens on %s", name, forwards, upstream.Name, listens)
		}
	}
}

// A container reads a pack granted to it alone at ownPacks/<model name>, and
// a pack of the whole guest at one of sharedPacks followed by its root hash.
const ownPacks = "/tinfoil/models/"

var sharedPacks = []string{"/tinfoil/mpk/mpk-", "/tinfoil/mwp/mwp-"}

// TestModelPathsNameAPackMountedForTheirContainer keeps every model a
// container loads, its draft model included, on a pack the guest mounts where
// that container sees it.
func TestModelPathsNameAPackMountedForTheirContainer(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		shared := map[string]bool{}
		for _, model := range config.Models {
			if !tinfoilconfig.ModelIsIsolated(config, model.Name) {
				rootHash, _, _ := strings.Cut(cmp.Or(model.MPK, model.MWP, model.EMWP), "_")
				if rootHash != "" {
					shared[rootHash] = true
				}
			}
		}
		for _, container := range config.Containers {
			for _, model := range modelPaths(container.Command) {
				mounted := false
				if rest, own := strings.CutPrefix(model, ownPacks); own {
					name, _, _ := strings.Cut(rest, "/")
					mounted = slices.Contains(container.Models, name)
				}
				for _, prefix := range sharedPacks {
					if rest, isShared := strings.CutPrefix(model, prefix); isShared {
						rootHash, _, _ := strings.Cut(rest, "/")
						mounted = shared[rootHash]
					}
				}
				if !mounted {
					t.Errorf("%s: %s loads %s, which is not a pack the guest mounts for it", filepath.Base(path), container.Name, model)
				}
			}
		}
	}
}

// modelPaths returns the models a container's command loads: the path it
// starts with, and the draft model of its speculative decoding.
func modelPaths(command []string) []string {
	if len(command) == 0 {
		return nil
	}
	paths := []string{command[0]}
	var draft struct {
		Model string `json:"model"`
	}
	if json.Unmarshal([]byte(policy.FlagValue(command, "speculative-config")), &draft) == nil && draft.Model != "" {
		paths = append(paths, draft.Model)
	}
	return paths
}

// pinnedRepository names a model repository at the full commit of its weights.
var pinnedRepository = regexp.MustCompile(`^[\w.-]+/[\w.-]+@[0-9a-f]{40}$`)

// TestModelsNameTheCommitOfTheirWeights keeps the revision a pack was built
// from in the attested config.
func TestModelsNameTheCommitOfTheirWeights(t *testing.T) {
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		for _, model := range config.Models {
			if !pinnedRepository.MatchString(model.Repo) {
				t.Errorf("%s: model %s names %q, want <owner>/<repository>@<full commit>", filepath.Base(path), model.Name, model.Repo)
			}
		}
	}
}

// smallModelsConfig holds the model servers that share one guest.
const smallModelsConfig = "../model-configs/small-models.json"

// TestSmallModelServersCannotTakeEachOthersMemory keeps a memory limit on
// every model server of small-models, and their sum inside the guest.
func TestSmallModelServersCannotTakeEachOthersMemory(t *testing.T) {
	_, config := readConfig(t, smallModelsConfig)
	servers, total := 0, 0
	for _, container := range config.Containers {
		if container.Runtime == "" {
			continue
		}
		servers++
		var limit int
		if _, err := fmt.Sscanf(container.Memory, "%dg", &limit); err != nil || container.Memory != fmt.Sprintf("%dg", limit) || limit < 1 {
			t.Errorf("%s: memory limit %q, want whole GiB", container.Name, container.Memory)
		}
		total += limit
	}
	if guest := config.Memory / 1024; servers < 2 || total >= guest {
		t.Errorf("%d model servers may take %d GiB of the guest's %d", servers, total, guest)
	}
}

func TestSmallModelsRouteEmbeddingsToTheirServers(t *testing.T) {
	_, config := readConfig(t, smallModelsConfig)
	containers := map[string]tinfoilconfig.Container{}
	for _, container := range config.Containers {
		containers[container.Name] = container
	}
	environment, err := containerEnvironment(containers["router"], nil)
	if err != nil {
		t.Fatal(err)
	}
	settings := requestSettings(environment)
	backends, err := settings.RoutedBackends()
	if err != nil {
		t.Fatal(err)
	}
	routes, err := settings.RoutingRoutes()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"nomic-embed-text", "qwen-embed-text"} {
		container, found := containers[name]
		if !found {
			t.Fatalf("model server %s is missing", name)
		}
		port := policy.FlagValue(container.Command, strings.TrimPrefix(portFlag, "--"))
		address := "http://" + name + ":" + port
		index := slices.IndexFunc(backends, func(backend policy.Backend) bool { return backend.Name == name })
		if index < 0 || backends[index].URL.String() != address {
			t.Errorf("%s: routing sidecar does not target %s", name, address)
		}
		if !slices.Equal(routes[name], []string{policy.RouteEmbeddings}) {
			t.Errorf("%s: routes %v, want only %s", name, routes[name], policy.RouteEmbeddings)
		}
	}
}

func TestSidecarSettingsMustBeReadableFromTheConfig(t *testing.T) {
	visible := tinfoilconfig.Container{Env: []any{map[string]any{requestWorkersVariable: sharedRequestParser}, "DOMAIN"}}
	environment, err := containerEnvironment(visible, nil)
	if err != nil || variable(environment, requestWorkersVariable) != sharedRequestParser {
		t.Fatalf("a setting with its value was not read: %v", err)
	}
	hidden := tinfoilconfig.Container{Env: []any{requestWorkersVariable}}
	if _, err := containerEnvironment(hidden, nil); err == nil {
		t.Error("a sidecar setting the platform would fill in was accepted")
	}
}

const kimiConfig = "../model-configs/kimi-k3-1-pro.json"

var (
	// kimiRankFlags must each name every GPU of the config: all of them hold
	// a share of the weights, and of a request's cache.
	kimiRankFlags = []string{"tensor-parallel-size", "decode-context-parallel-size"}

	// kimiCacheFlags are the exchange between the shares of a cache, the
	// attention kernel that reads them and the longest request they are sized
	// for, in tokens.
	kimiCacheFlags = map[string]string{
		"dcp-comm-backend": "a2a",
		"kernel-config":    `{"flashinfer_sparse_mla_kernel":"trtllm"}`,
		"max-model-len":    "1048576",
	}

	// kimiCacheVariables keep PyTorch's standard allocator, under either name
	// it reads, and keep the shares out of memory the GPUs would share.
	kimiCacheVariables = map[string]string{
		"PYTORCH_ALLOC_CONF":            "expandable_segments:False",
		"PYTORCH_CUDA_ALLOC_CONF":       "expandable_segments:False",
		"VLLM_USE_DIRECT_DCP_A2A":       "0",
		"VLLM_USE_DIRECT_DCP_Q_GATHER":  "0",
		"VLLM_USE_DIRECT_DCP_KV_GATHER": "0",
	}
)

// TestKimiSpreadsARequestsCacheOverItsGPUs keeps the settings with which
// kimi-k3-1-pro holds requests up to its context limit.
func TestKimiSpreadsARequestsCacheOverItsGPUs(t *testing.T) {
	_, config := readConfig(t, kimiConfig)
	if len(config.Containers) != 1 {
		t.Fatalf("%d containers, want the model server alone", len(config.Containers))
	}
	container := config.Containers[0]
	for _, flag := range kimiRankFlags {
		if set := policy.FlagValue(container.Command, flag); set != fmt.Sprint(config.GPUs) {
			t.Errorf("--%s is %q, want the config's %d GPUs", flag, set, config.GPUs)
		}
	}
	for flag, want := range kimiCacheFlags {
		if set := policy.FlagValue(container.Command, flag); set != want {
			t.Errorf("--%s is %q, want %q", flag, set, want)
		}
	}
	environment, err := containerEnvironment(container, nil)
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range kimiCacheVariables {
		if set := variable(environment, name); set != want {
			t.Errorf("%s is %q, want %q", name, set, want)
		}
	}
}

const (
	inklingConfig = "../model-configs/inkling-2-small.json"
	// The pack holds the target's shards and, beside them, the draft model.
	inklingDraftFile   = "mtp.safetensors"
	inklingTargetFiles = "model-*.safetensors"
)

// TestInklingDraftsFromItsOwnPack keeps the draft model of inkling-2-small on
// the pack its target loads from: each loader passes over the other's files.
func TestInklingDraftsFromItsOwnPack(t *testing.T) {
	_, config := readConfig(t, inklingConfig)
	if len(config.Containers) != 1 {
		t.Fatalf("%d containers, want the model server alone", len(config.Containers))
	}
	command := config.Containers[0].Command
	var draft struct {
		Model string `json:"model"`
		Load  struct {
			Ignore []string `json:"ignore_patterns"`
		} `json:"draft_load_config"`
	}
	if err := json.Unmarshal([]byte(policy.FlagValue(command, "speculative-config")), &draft); err != nil {
		t.Fatalf("--speculative-config: %v", err)
	}
	if draft.Model != command[0] {
		t.Errorf("the draft loads from %q, want the target's %q", draft.Model, command[0])
	}
	if ignored := policy.FlagValue(command, "ignore-patterns"); ignored != inklingDraftFile {
		t.Errorf("the target ignores %q, want the draft's %q", ignored, inklingDraftFile)
	}
	if !slices.Equal(draft.Load.Ignore, []string{inklingTargetFiles}) {
		t.Errorf("the draft ignores %q, want the target's %q", draft.Load.Ignore, inklingTargetFiles)
	}
}

// hostTierFlag gives a model server a second place for its cache, in the
// container's shared memory, of that many GiB.
const hostTierFlag = "kv-offloading-size"

// TestAHostCacheTierFitsItsSharedMemory keeps a host cache tier inside the
// shared memory its container gets, and that inside the container's memory.
func TestAHostCacheTierFitsItsSharedMemory(t *testing.T) {
	gibibytes := func(size string) (int, bool) {
		count, err := strconv.Atoi(strings.TrimSuffix(size, "g"))
		return count, err == nil && strings.HasSuffix(size, "g")
	}
	tiers := 0
	for _, path := range configFiles(t) {
		_, config := readConfig(t, path)
		for _, container := range config.Containers {
			set := policy.FlagValue(container.Command, hostTierFlag)
			if set == "" {
				continue
			}
			tiers++
			place := filepath.Base(path) + ": " + container.Name
			tier, err := strconv.Atoi(set)
			shared, readable := gibibytes(container.ShmSize)
			if err != nil || !readable {
				t.Errorf("%s: --%s %q and shm_size %q must be whole GiB", place, hostTierFlag, set, container.ShmSize)
				continue
			}
			if shared <= tier {
				t.Errorf("%s: a tier of %d GiB does not fit in %d GiB of shared memory", place, tier, shared)
			}
			if limit, limited := gibibytes(container.Memory); limited && limit <= shared {
				t.Errorf("%s: %d GiB of shared memory do not fit in a memory limit of %d GiB", place, shared, limit)
			}
		}
	}
	if tiers == 0 {
		t.Error("no config sets a host cache tier")
	}
}

// configFiles returns the path of every model config.
func configFiles(t *testing.T) []string {
	t.Helper()
	paths, err := filepath.Glob(configPattern)
	if err != nil || len(paths) == 0 {
		t.Fatalf("no model configs found at %s (%v)", configPattern, err)
	}
	return paths
}

// readConfig returns the canonical form of a config file (RFC 8785) and the
// config it holds.
func readConfig(t *testing.T, path string) ([]byte, *tinfoilconfig.Config) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	canonical := jsontext.Value(data)
	if err := canonical.Canonicalize(); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	config, err := tinfoilconfig.Decode(canonical, tinfoilconfig.Options{})
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return canonical, config
}

// TestConfigFilesKeepOneForm holds every config file to the one indented form
// of its config; run with -update to rewrite the files in that form.
func TestConfigFilesKeepOneForm(t *testing.T) {
	entries, err := filepath.Glob(filepath.Dir(configPattern) + "/*")
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range entries {
		if filepath.Ext(path) != filepath.Ext(configPattern) {
			t.Errorf("%s: a model config is a %s file", path, filepath.Ext(configPattern))
		}
	}
	for _, path := range configFiles(t) {
		canonical, _ := readConfig(t, path)
		kept, err := readable(canonical)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		again := jsontext.Value(bytes.Clone(kept))
		if err := again.Canonicalize(); err != nil || !bytes.Equal(again, canonical) {
			t.Fatalf("%s: the indented form is not the same config (%v)", path, err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		switch {
		case bytes.Equal(data, kept):
		case *update:
			if err := os.WriteFile(path, kept, 0o644); err != nil {
				t.Fatal(err)
			}
		default:
			t.Errorf("%s is not in the form the configs are kept in; go test -update rewrites it", path)
		}
	}
}

// readable returns a canonical config indented, with the members of each
// object in the order of memberOrder.
func readable(canonical []byte) ([]byte, error) {
	var out bytes.Buffer
	encoder := jsontext.NewEncoder(&out, jsontext.WithIndent("  "))
	if err := writeOrdered(encoder, canonical, ""); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

func writeOrdered(encoder *jsontext.Encoder, value jsontext.Value, place string) error {
	decoder := jsontext.NewDecoder(bytes.NewReader(value))
	switch value.Kind() {
	case '{':
		type member struct {
			name  string
			value jsontext.Value
		}
		var members []member
		if _, err := decoder.ReadToken(); err != nil {
			return err
		}
		for decoder.PeekKind() != '}' {
			token, err := decoder.ReadToken()
			if err != nil {
				return err
			}
			name := token.String()
			inner, err := decoder.ReadValue()
			if err != nil {
				return err
			}
			members = append(members, member{name, inner.Clone()})
		}
		order := memberOrder[place]
		rank := func(name string) int {
			if index := slices.Index(order, name); index >= 0 {
				return index
			}
			return len(order)
		}
		slices.SortStableFunc(members, func(a, b member) int { return cmp.Compare(rank(a.name), rank(b.name)) })
		if err := encoder.WriteToken(jsontext.BeginObject); err != nil {
			return err
		}
		for _, member := range members {
			if err := encoder.WriteToken(jsontext.String(member.name)); err != nil {
				return err
			}
			if err := writeOrdered(encoder, member.value, strings.TrimPrefix(place+"."+member.name, ".")); err != nil {
				return err
			}
		}
		return encoder.WriteToken(jsontext.EndObject)
	case '[':
		if _, err := decoder.ReadToken(); err != nil {
			return err
		}
		if err := encoder.WriteToken(jsontext.BeginArray); err != nil {
			return err
		}
		for decoder.PeekKind() != ']' {
			inner, err := decoder.ReadValue()
			if err != nil {
				return err
			}
			if err := writeOrdered(encoder, inner.Clone(), place+"[]"); err != nil {
				return err
			}
		}
		return encoder.WriteToken(jsontext.EndArray)
	default:
		return encoder.WriteValue(value)
	}
}
