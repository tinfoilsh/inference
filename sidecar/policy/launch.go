// Package policy holds the rules an inference container must satisfy.
package policy

// Launch policy: the vLLM commands and environments the sidecar will start.

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"path"
	"slices"
	"strings"
)

const (
	serverCommand   = "vllm"
	serveSubcommand = "serve"

	// Model weights are mounted read-only under this directory.
	modelRoot = "/tinfoil/"

	// Text-to-speech deploy configs are built into the image here.
	deployConfigFlag = "deploy-config"
	deployConfigRoot = "/opt/tinfoil/omni/deploy/"

	modelOverridesFlag = "hf-overrides"

	// With this flag a config says how the GPUs of a model with expert
	// parallelism pass tokens to each other.
	exchangeFlag = "all2all-backend"

	// With this flag vLLM takes the processor arguments a request sets.
	trustArgumentsFlag = "trust-request-mm-kwargs"

	// With this flag vLLM counts tokens on every chunk of every stream,
	// whatever the stream options of a request say.
	forcedUsageFlag = "enable-force-include-usage"

	flagPrefix     = "--"
	dashPrefix     = "-"
	negationPrefix = "no-"
)

// launchFlags are the exact names of the vLLM flags a config may pass.
//
//go:embed launch_flags.txt
var launchFlagList string

var launchFlags = strings.Fields(launchFlagList)

// speechFlags are the vllm-omni flags a text-to-speech config may pass: the
// server, its deploy config, and how long one stage and all stages may take to
// start (vllm-omni ends a server whose stage takes longer).
var speechFlags = []string{deployConfigFlag, "omni", "stage-init-timeout", "init-timeout"}

// deployConfigs are the deploy configs the text-to-speech image ships.
var deployConfigs = []string{"qwen3_tts.yaml", "voxtral_tts.yaml"}

// flagKeys are the flags whose value is a JSON object, with the keys a config
// may set in each.
var flagKeys = map[string][]string{
	modelOverridesFlag:  {"is_matryoshka", "matryoshka_dimensions", "moe_router_batch_invariant"},
	"additional-config": {"decode_backend", "kda_spec_decode_backend"},
	"attention-config":  {"indexer_kv_dtype", "use_prefill_query_quantization"},
	"kernel-config":     {"flashinfer_sparse_mla_kernel"},
}

// exchanges are the values a config may give exchangeFlag: what vLLM used
// before its default became a choice of its own.
var exchanges = []string{"allgather_reducescatter"}

// refusedVariables make Python or the dynamic loader run code from elsewhere.
var refusedVariables = []string{
	"LD_AUDIT",
	"LD_PRELOAD",
	"PYTHONHOME",
	"PYTHONPATH",
	"PYTHONSTARTUP",
	"PYTHONUSERBASE",
	"VLLM_PLUGINS",
}

// requiredVariables must be set and not empty.
var requiredVariables = []string{"PYTHONNOUSERSITE"}

// fixedVariables must have exactly these values.
var fixedVariables = map[string]string{
	// vLLM sends usage statistics to its developers unless this is "1".
	"VLLM_NO_USAGE_STATS": "1",
}

// CheckLaunch reports why the sidecar must not start command with
// environment, given as "NAME=value" entries where a later entry wins.
func CheckLaunch(command, environment []string) error {
	if err := checkCommand(command); err != nil {
		return err
	}
	values := environmentValues(environment)
	if err := checkEnvironment(values); err != nil {
		return err
	}
	return checkProcessorArguments(command, values)
}

// checkProcessorArguments ties trustArgumentsFlag to a policy's argument list.
func checkProcessorArguments(command []string, values map[string]string) error {
	options, err := SettingsFrom(func(name string) string { return values[name] }).Options()
	trusted := switchedOn(command, trustArgumentsFlag)
	listed := len(options.ProcessorArguments) != 0 && !options.CountOnly
	switch {
	case trusted && err != nil:
		return err
	case trusted && !listed:
		return fmt.Errorf("flag --%s needs %s=%s and %s", trustArgumentsFlag, RequestPolicyVariable, PolicyStrict, ArgumentsVariable)
	case listed && !trusted:
		return fmt.Errorf("%s needs flag --%s, or vLLM refuses the arguments it lists", ArgumentsVariable, trustArgumentsFlag)
	}
	return nil
}

// switchedOn reports whether command turns switch name on; the last one wins.
func switchedOn(command []string, name string) bool {
	on := false
	for _, argument := range command {
		if resolved, isFlag := flagName(argument); isFlag && resolved == name {
			spelled := strings.ReplaceAll(strings.TrimPrefix(argument, flagPrefix), "_", "-")
			on = !strings.HasPrefix(spelled, negationPrefix)
		}
	}
	return on
}

// CountsEveryChunk reports whether command starts a server that counts tokens
// on every chunk of every stream without being asked to.
func CountsEveryChunk(command []string) bool {
	return switchedOn(command, forcedUsageFlag)
}

func checkCommand(command []string) error {
	if len(command) < 3 || command[0] != serverCommand || command[1] != serveSubcommand {
		return fmt.Errorf("the command must be %q %q followed by the model path", serverCommand, serveSubcommand)
	}
	model := command[2]
	if !strings.HasPrefix(model, modelRoot) || path.Clean(model) != model {
		return fmt.Errorf("the model must be a clean path under %s", modelRoot)
	}
	arguments := command[3:]
	for index, argument := range arguments {
		if !strings.HasPrefix(argument, dashPrefix) {
			continue
		}
		name, isFlag := flagName(argument)
		if !isFlag {
			return fmt.Errorf("%q is not a long flag; write a value that starts with a dash as --flag=value", argument)
		}
		if !slices.Contains(launchFlags, name) && !slices.Contains(speechFlags, name) {
			return fmt.Errorf("flag --%s is not allowed", name)
		}
		switch name {
		case deployConfigFlag:
			config, shipped := strings.CutPrefix(flagValue(arguments[index:]), deployConfigRoot)
			if !shipped || !slices.Contains(deployConfigs, config) {
				return fmt.Errorf("the deploy config must be one of %v under %s", deployConfigs, deployConfigRoot)
			}
		case exchangeFlag:
			if !slices.Contains(exchanges, flagValue(arguments[index:])) {
				return fmt.Errorf("--%s must be one of %v", exchangeFlag, exchanges)
			}
		}
		if allowed, keyed := flagKeys[name]; keyed {
			if err := checkFlagKeys(name, allowed, arguments[index:]); err != nil {
				return err
			}
		}
	}
	return nil
}

// checkFlagKeys refuses a key of flag name outside allowed, JSON or dotted.
func checkFlagKeys(name string, allowed, arguments []string) error {
	flag, _, _ := strings.Cut(arguments[0], "=")
	keys := []string{}
	if _, keyPath, dotted := strings.Cut(flag, "."); dotted {
		key, _, _ := strings.Cut(keyPath, ".")
		keys = append(keys, key)
	} else {
		var object map[string]json.RawMessage
		if err := json.Unmarshal([]byte(flagValue(arguments)), &object); err != nil {
			return fmt.Errorf("--%s must be a JSON object: %w", name, err)
		}
		for key := range object {
			keys = append(keys, key)
		}
	}
	for _, key := range keys {
		if !slices.Contains(allowed, key) {
			return fmt.Errorf("--%s may only set %v, not %q", name, allowed, key)
		}
	}
	return nil
}

// flagValue returns the first argument's value: after "=" or the next argument.
func flagValue(arguments []string) string {
	if _, value, inline := strings.Cut(arguments[0], "="); inline {
		return value
	}
	if len(arguments) > 1 {
		return arguments[1]
	}
	return ""
}

// flagName returns the name vLLM resolves a long flag to: underscores read as
// dashes up to the first dot, and the rest is a key path into the flag's value.
func flagName(argument string) (string, bool) {
	key, isFlag := strings.CutPrefix(argument, flagPrefix)
	if !isFlag || key == "" {
		return "", false
	}
	key, _, _ = strings.Cut(key, "=")
	key, _, _ = strings.Cut(key, ".")
	key = strings.ReplaceAll(key, "_", "-")
	return strings.TrimPrefix(key, negationPrefix), true
}

// FlagValue returns the last value command gives the long flag name, or "".
func FlagValue(command []string, name string) string {
	value := ""
	for index, argument := range command {
		if resolved, isFlag := flagName(argument); !isFlag || resolved != name {
			continue
		}
		if _, setting, inline := strings.Cut(argument, "="); inline {
			value = setting
		} else if index+1 < len(command) {
			value = command[index+1]
		}
	}
	return value
}

// environmentValues reads "NAME=value" entries, where a later entry wins.
func environmentValues(environment []string) map[string]string {
	values := make(map[string]string, len(environment))
	for _, entry := range environment {
		name, value, _ := strings.Cut(entry, "=")
		values[name] = value
	}
	return values
}

func checkEnvironment(values map[string]string) error {
	for _, name := range refusedVariables {
		if _, set := values[name]; set {
			return fmt.Errorf("environment variable %s is not allowed", name)
		}
	}
	for _, name := range requiredVariables {
		if values[name] == "" {
			return fmt.Errorf("environment variable %s must be set", name)
		}
	}
	for name, value := range fixedVariables {
		if values[name] != value {
			return fmt.Errorf("environment variable %s must be %q", name, value)
		}
	}
	return nil
}
