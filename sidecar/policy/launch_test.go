package policy

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const (
	testModel            = "/tinfoil/mpk/mpk-0123"
	shippedDeployConfigs = "../../audio/omni/deploy/*.yaml"
)

var baseEnvironment = []string{"PATH=/usr/bin", "PYTHONNOUSERSITE=1", "VLLM_NO_USAGE_STATS=1"}

func serve(arguments ...string) []string {
	return append([]string{"vllm", "serve", testModel}, arguments...)
}

func TestLaunchAdmitsAnAllowedCommand(t *testing.T) {
	command := serve(
		"--served-model-name", "gpt-oss-120b",
		"--enable-auto-tool-choice",
		"--tool-call-parser=openai",
		"--gpu_memory_utilization", "0.95",
		"--no-enable-prompt-tokens-details",
		"--speculative-config.num_speculative_tokens", "4",
		"--reasoning-effort-map", `{"none":"low","xhigh":"high"}`,
		"--port", "8001",
	)
	if err := CheckLaunch(command, baseEnvironment); err != nil {
		t.Fatalf("allowed command refused: %v", err)
	}
}

func TestLaunchAdmitsATextToSpeechCommand(t *testing.T) {
	for _, command := range [][]string{
		serve("--omni", "--deploy-config", "/opt/tinfoil/omni/deploy/qwen3_tts.yaml", "--port", "8505"),
		serve("--omni", "--deploy_config=/opt/tinfoil/omni/deploy/voxtral_tts.yaml"),
		serve("--omni", "--deploy-config", "/opt/tinfoil/omni/deploy/qwen3_tts.yaml", "--stage-init-timeout", "900", "--init-timeout=1800"),
	} {
		if err := CheckLaunch(command, baseEnvironment); err != nil {
			t.Errorf("%q refused: %v", strings.Join(command, " "), err)
		}
	}
}

func TestLaunchAdmitsAllowedModelOverrides(t *testing.T) {
	for _, command := range [][]string{
		serve("--hf-overrides", `{"is_matryoshka":true}`),
		serve(`--hf_overrides={"matryoshka_dimensions":[256,768]}`),
		serve("--hf-overrides.is_matryoshka", "true"),
		serve("--hf-overrides", `{"moe_router_batch_invariant":true}`),
		serve("--additional-config", `{"decode_backend":"auto","kda_spec_decode_backend":"flashinfer"}`),
		serve("--attention-config", `{"indexer_kv_dtype":"fp8","use_prefill_query_quantization":true}`),
		serve("--attention_config.indexer_kv_dtype=fp8"),
		serve("--kernel-config", `{"flashinfer_sparse_mla_kernel":"trtllm"}`),
	} {
		if err := CheckLaunch(command, baseEnvironment); err != nil {
			t.Errorf("%q refused: %v", strings.Join(command, " "), err)
		}
	}
}

func TestLaunchAdmitsTheAllowedExchange(t *testing.T) {
	for _, command := range [][]string{
		serve("--enable-expert-parallel", "--all2all-backend", "allgather_reducescatter"),
		serve("--all2all_backend=allgather_reducescatter"),
	} {
		if err := CheckLaunch(command, baseEnvironment); err != nil {
			t.Errorf("%q refused: %v", strings.Join(command, " "), err)
		}
	}
}

func TestDeployConfigsMatchTheImage(t *testing.T) {
	paths, err := filepath.Glob(shippedDeployConfigs)
	if err != nil {
		t.Fatal(err)
	}
	var shipped []string
	for _, path := range paths {
		shipped = append(shipped, filepath.Base(path))
	}
	slices.Sort(shipped)
	if !slices.Equal(shipped, deployConfigs) {
		t.Errorf("the image ships %v but the launch rules allow %v", shipped, deployConfigs)
	}
}

func TestLaunchRefusesCommands(t *testing.T) {
	cases := map[string][]string{
		"model override that trusts remote code": serve("--hf-overrides", `{"trust_remote_code":true}`),
		"the same beside an allowed key":         serve("--hf-overrides", `{"is_matryoshka":true,"trust_remote_code":true}`),
		"the same as a dotted key":               serve("--hf-overrides.trust_remote_code", "true"),
		"the same with underscores":              serve("--hf_overrides.trust_remote_code=true"),
		"model override that is not an object":   serve("--hf-overrides", `[1]`),
		"model override with no value":           serve("--hf-overrides"),
		"attention setting outside the list":     serve("--attention-config", `{"indexer_kv_dtype":"fp8","backend":"TRITON_ATTN"}`),
		"attention setting as a dotted key":      serve("--attention-config.backend", "TRITON_ATTN"),
		"kernel setting outside the list":        serve("--kernel-config", `{"moe_backend":"triton"}`),
		"model setting outside the list":         serve("--additional-config", `{"policy":"x"}`),
		"model settings that are not an object":  serve("--additional-config", `"decode_backend"`),
		"deploy config the image does not ship":  serve("--omni", "--deploy-config", "/opt/tinfoil/omni/deploy/other.yaml"),
		"deploy config outside the image":        serve("--omni", "--deploy-config", "/tmp/deploy.yaml"),
		"deploy config that climbs out":          serve("--omni", "--deploy-config=/opt/tinfoil/omni/deploy/../../x.yaml"),
		"deploy config with no value":            serve("--omni", "--deploy-config"),
		"per-stage overrides":                    serve("--omni", "--stage-overrides", `{"0":{"trust_remote_code":true}}`),
		"exchange over NVLink":                   serve("--all2all-backend", "flashinfer_nvlink_one_sided"),
		"exchange left to vLLM":                  serve("--all2all-backend=auto"),
		"exchange given twice":                   serve("--all2all-backend", "allgather_reducescatter", "--all2all_backend=flashinfer_nvlink_two_sided"),
		"exchange with no value":                 serve("--all2all-backend"),
		"exchange with a flag for a value":       serve("--all2all-backend", "--port", "8001"),
		"flag outside the list":                  serve("--trust-remote-code"),
		"abbreviation of a list flag":            serve("--served-model", "x"),
		"abbreviation of another":                serve("--trust-remote"),
		"underscore spelling":                    serve("--trust_remote_code"),
		"value form":                             serve("--middleware=evil.module"),
		"dotted key path":                        serve("--kv-transfer-config.kv_connector", "NixlConnector"),
		"config file":                            serve("--config", "/tmp/args.yaml"),
		"short flag":                             serve("-tp", "2"),
		"bare dashes":                            serve("--"),
		"other program":                          {"python3", "serve", testModel},
		"other subcommand":                       {"vllm", "bench", testModel},
		"no model":                               {"vllm", "serve"},
		"model outside the mount":                {"vllm", "serve", "/root/model"},
		"model from a hub":                       {"vllm", "serve", "openai/gpt-oss-120b"},
		"model path that climbs out":             {"vllm", "serve", "/tinfoil/../etc"},
		"flag in place of the model":             {"vllm", "serve", "--port", "8001"},
	}
	for name, command := range cases {
		if err := CheckLaunch(command, baseEnvironment); err == nil {
			t.Errorf("%s: %q was admitted", name, strings.Join(command, " "))
		}
	}
}

func TestLaunchChecksTheEnvironment(t *testing.T) {
	cases := map[string]struct {
		environment []string
		admitted    bool
	}{
		"baseline":                 {baseEnvironment, true},
		"module search path":       {append(slices.Clone(baseEnvironment), "PYTHONPATH=/tmp"), false},
		"preloaded library":        {append(slices.Clone(baseEnvironment), "LD_PRELOAD=/tmp/x.so"), false},
		"plugin selection":         {append(slices.Clone(baseEnvironment), "VLLM_PLUGINS="), false},
		"user site enabled again":  {append(slices.Clone(baseEnvironment), "PYTHONNOUSERSITE="), false},
		"user site never disabled": {[]string{"PATH=/usr/bin"}, false},
		"usage stats turned on":    {append(slices.Clone(baseEnvironment), "VLLM_NO_USAGE_STATS=0"), false},
		"usage stats never off":    {[]string{"PATH=/usr/bin", "PYTHONNOUSERSITE=1"}, false},
	}
	for name, test := range cases {
		err := CheckLaunch(serve(), test.environment)
		if admitted := err == nil; admitted != test.admitted {
			t.Errorf("%s: admitted=%t, want %t (%v)", name, admitted, test.admitted, err)
		}
	}
}

func TestProcessorArgumentsAndTheFlagThatTrustsThemComeTogether(t *testing.T) {
	const flag = "--trust-request-mm-kwargs"
	with := func(settings ...string) []string { return append(slices.Clone(baseEnvironment), settings...) }
	strict, list := "SIDECAR_REQUEST_POLICY=strict", "SIDECAR_PROCESSOR_ARGUMENTS=max_soft_tokens=280,560"
	cases := map[string]struct {
		command     []string
		environment []string
		admitted    bool
	}{
		"neither":                          {serve(), with(strict), true},
		"a list and the flag":              {serve(flag), with(strict, list), true},
		"the flag with underscores":        {serve("--trust_request_mm_kwargs"), with(strict, list), true},
		"the flag after its negation":      {serve("--no-trust-request-mm-kwargs", flag), with(strict, list), true},
		"a list that is only counted":      {serve(), with("SIDECAR_REQUEST_POLICY=count", list), true},
		"a list without the flag":          {serve(), with(strict, list), false},
		"a list and the negated flag":      {serve(flag, "--no-trust-request-mm-kwargs"), with(strict, list), false},
		"the flag without a list":          {serve(flag), with(strict), false},
		"the flag without a policy":        {serve(flag), with(), false},
		"the flag and the policy off":      {serve(flag), with("SIDECAR_REQUEST_POLICY=off"), false},
		"the flag and a counting policy":   {serve(flag), with("SIDECAR_REQUEST_POLICY=count", list), false},
		"the flag and a list set to none":  {serve(flag), with(strict, list, "SIDECAR_PROCESSOR_ARGUMENTS="), false},
		"the flag and an unreadable list":  {serve(flag), with(strict, "SIDECAR_PROCESSOR_ARGUMENTS=max_soft_tokens"), false},
		"the flag and an unreadable media": {serve(flag), with(strict, list, "SIDECAR_REQUEST_MEDIA=video"), false},
		"an abbreviation of the flag":      {serve("--trust-request-mm"), with(strict, list), false},
	}
	for name, test := range cases {
		err := CheckLaunch(test.command, test.environment)
		if admitted := err == nil; admitted != test.admitted {
			t.Errorf("%s: admitted=%t, want %t (%v)", name, admitted, test.admitted, err)
		}
	}
}

func TestFlagValue(t *testing.T) {
	const flag = "served-model-name"
	for want, command := range map[string][]string{
		"":        {"vllm", "serve", "/tinfoil/mpk/x", "--port", "8000"},
		"alpha":   {"vllm", "serve", "/tinfoil/mpk/x", "--served-model-name", "alpha", "--port", "8000"},
		"beta":    {"vllm", "serve", "/tinfoil/mpk/x", "--served-model-name", "alpha", "--served-model-name=beta"},
		"gamma":   {"vllm", "serve", "/tinfoil/mpk/x", "--served-model-name=beta", "--served_model_name", "gamma"},
		"delta":   {"vllm", "serve", "/tinfoil/mpk/x", "--served_model_name=delta"},
		"a=b":     {"vllm", "serve", "/tinfoil/mpk/x", "--served-model-name=a=b"},
		"epsilon": {"vllm", "serve", "/tinfoil/mpk/x", "--served-model-name", "epsilon", "--served-model-names", "zeta"},
	} {
		if got := FlagValue(command, flag); got != want {
			t.Errorf("FlagValue(%v) = %q, want %q", command, got, want)
		}
	}
	if got := FlagValue([]string{"vllm", "serve", "/tinfoil/mpk/x", "--served-model-name"}, flag); got != "" {
		t.Errorf("a flag without a value gave %q", got)
	}
}

func TestAServerCountsEveryChunkWhenItsCommandForcesUsage(t *testing.T) {
	const flag = "--enable-force-include-usage"
	for name, test := range map[string]struct {
		command []string
		counts  bool
	}{
		"no flag":                     {serve("--port", "8001"), false},
		"the flag":                    {serve(flag), true},
		"the flag with underscores":   {serve("--enable_force_include_usage"), true},
		"the flag after its negation": {serve("--no-enable-force-include-usage", flag), true},
		"the negated flag":            {serve(flag, "--no-enable-force-include-usage"), false},
		"another usage flag":          {serve("--enable-prompt-tokens-details"), false},
	} {
		if counts := CountsEveryChunk(test.command); counts != test.counts {
			t.Errorf("%s: counts every chunk = %t, want %t", name, counts, test.counts)
		}
	}
}
