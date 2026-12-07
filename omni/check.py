"""Build-time checks for the text-to-speech image."""

import sys
from pathlib import Path

import vllm_omni.entrypoints.openai.api_server  # noqa: F401
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

LAUNCH_FLAGS = ("--omni", "--deploy-config", "--stage-init-timeout", "--init-timeout")
TRUST_SETTING = "trust_remote_code"
POOL_SETTING = "kv_cache_memory_bytes"
FIRST_STAGE = 0
# Tokens the first stage's KV pool holds per GiB of its budget (the engine's log line "GPU KV cache size").
POOL_TOKENS_PER_GIB = {"qwen3_tts.yaml": 9360, "voxtral_tts.yaml": 10080}


def check_launch_flags() -> None:
    subparsers = TrackingArgumentParser().add_subparsers(dest="subparser")
    parser = OmniServeCommand().subparser_init(subparsers)
    options = {option for action in parser._actions for option in action.option_strings}
    missing = [flag for flag in LAUNCH_FLAGS if flag not in options]
    assert not missing, f"vllm-omni no longer defines {missing}"


def check_deploy_config(path: Path) -> None:
    deploy = load_deploy_config(path)
    assert deploy.stages, f"{path}: no stages"
    trusting = [stage.stage_id for stage in deploy.stages if stage.engine_extras.get(TRUST_SETTING) is not False]
    assert deploy.trust_remote_code is False and not trusting, f"{path}: remote code is not turned off (stages {trusting})"
    unnamed = [name for name, connector in (deploy.connectors or {}).items() if not connector.get("name")]
    assert deploy.connectors and not unnamed, f"{path}: connectors {unnamed} lost upstream's definition"
    first = next(stage for stage in deploy.stages if stage.stage_id == FIRST_STAGE)
    assert path.name in POOL_TOKENS_PER_GIB, f"{path}: measure its first stage's KV pool and list it"
    held = POOL_TOKENS_PER_GIB[path.name] * first.engine_extras[POOL_SETTING] // 2**30
    asked = first.max_num_seqs * first.max_model_len
    assert asked <= held, f"{path}: the first stage admits {asked} tokens of sequences, its pool holds {held}"


def main(directory: str) -> None:
    check_launch_flags()
    configs = sorted(Path(directory).glob("*.yaml"))
    assert configs, f"no deploy configs in {directory}"
    for path in configs:
        check_deploy_config(path)


if __name__ == "__main__":
    main(sys.argv[1])
