"""Check the per-GPU defaults the launcher adds for the models that ship a table."""

import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

import launch

TABLE = json.loads(Path("/opt/tinfoil/models/gemma4-31b/hardware.json").read_text())
BASE_COMMAND = ["/opt/tinfoil/inference-sidecar", "vllm", "serve"]
MODEL_ARGUMENTS = ["/tinfoil/models/gemma-4-31b", "--served-model-name", "gemma4-31b", "--port", "8001"]
MTP_CONFIG = {"method": "mtp", "model": "/tinfoil/models/gemma-4-31b-assistant"}
MTP_ARGUMENTS = [*MODEL_ARGUMENTS, "--speculative-config", json.dumps(MTP_CONFIG)]
HOPPER = (9, 0)
B200 = (10, 0)
B300 = (10, 3)
ALL_GPUS = [HOPPER, B200, B300]
BLACKWELL = [B200, B300]
HOPPER_BACKEND = ["--attention-backend", "FLASH_ATTN"]
BLACKWELL_BACKEND = ["--attention-backend", "TRITON_FLASHINFER"]
REALTIME_TABLE = json.loads(Path("/opt/tinfoil/models/voxtral-mini-4b-realtime/hardware.json").read_text())
REALTIME_ARGUMENTS = ["/tinfoil/models/voxtral-mini-4b-realtime", "--served-model-name", "voxtral-mini-4b-realtime"]
DEEPSEEK_TABLE = json.loads(Path("/opt/tinfoil/models/deepseek-v4-1-flash/hardware.json").read_text())
DEEPSEEK_ARGUMENTS = ["/tinfoil/mpk/x", "--served-model-name", "deepseek-v4-1-flash", "--tensor-parallel-size", "4"]
GRAPHS_FLAG = "--compilation-config"
INTERVAL_FLAG = "--prefill-schedule-interval"
B300_PREFILL_INTERVAL = "4"
DECODE_GRAPHS = '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","pass_config":{"fuse_allreduce_rms":false}}'
PREFILL_GRAPH_SIZES = [512, 1024, 2048, 4096, 8192]
# The configuration hashes of the default config with these graph settings, one per weights pack it has mounted:
# the directories of its kernel choices. A pack stays here while a released config can still mount it.
DEFAULT_CONFIG_HASHES = (
    "87f1cb9699b6ab24c4a84f5b21d4584b6a0f0c65bea40c7efa70814f203a54a3",
    "aa5a98812e0250aa04fca1ab1459eed564013e15ef5bd92ed576d642b45c60e1",
)
BATCH_FLAG = "--max-num-batched-tokens"


@pytest.mark.parametrize("capability,added", [
    (HOPPER, [*HOPPER_BACKEND, "--spec-tokens", "4"]),
    (B200, [*BLACKWELL_BACKEND, "--spec-tokens", "4"]),
    (B300, [*BLACKWELL_BACKEND, "--spec-tokens", "6"]),
])
def test_each_gpu_gets_its_defaults(capability, added):
    assert launch.serving_command(MTP_ARGUMENTS, TABLE, capability) == [
        *BASE_COMMAND, *MTP_ARGUMENTS, *added
    ]


@pytest.mark.parametrize("capability", ALL_GPUS)
def test_every_gpu_names_the_backend(capability):
    # vLLM hands the draft layers the target's backend only when one is named. Left to choose, they take another
    # one on Blackwell, read the shared KV cache with it, and few draft tokens after the first are accepted.
    assert "--attention-backend" in launch.serving_command(MTP_ARGUMENTS, TABLE, capability)


@pytest.mark.parametrize("capability", ALL_GPUS)
@pytest.mark.parametrize("backend", [
    ["--attention-backend", "FLASHINFER"],
    ["--attention-backend=TRITON_ATTN"],
    ["--attention_backend", "TRITON_ATTN"],
])
def test_a_backend_set_by_the_config_is_kept(capability, backend):
    arguments = [*MODEL_ARGUMENTS, *backend, "--spec-tokens", "2"]
    assert launch.serving_command(arguments, TABLE, capability) == [*BASE_COMMAND, *arguments]


@pytest.mark.parametrize("option", [
    ["--spec-tokens", "2"],
    ["--spec-tokens=2"],
    ["--spec_tokens", "2"],
    ["--speculative-config.num_speculative_tokens=2"],
    ["--speculative_config.num_speculative_tokens", "2"],
])
def test_a_proposal_count_set_by_a_flag_is_kept(option):
    arguments = [*MTP_ARGUMENTS, *option]
    assert launch.serving_command(arguments, TABLE, B300) == [
        *BASE_COMMAND, *arguments, *BLACKWELL_BACKEND
    ]


@pytest.mark.parametrize("flag", ["--speculative-config", "--speculative-config=", "--speculative_config"])
@pytest.mark.parametrize("key", ["num_speculative_tokens", "num-speculative-tokens"])
def test_a_proposal_count_set_in_the_json_value_is_kept(flag, key):
    config = json.dumps({**MTP_CONFIG, key: 2})
    option = [flag + config] if flag.endswith("=") else [flag, config]
    arguments = [*MODEL_ARGUMENTS, *option]
    assert launch.serving_command(arguments, TABLE, B300) == [
        *BASE_COMMAND, *arguments, *BLACKWELL_BACKEND
    ]


@pytest.mark.parametrize("capability,added", [
    (HOPPER, []),
    (B200, ["--attention-backend", "FLASH_ATTN"]),
    (B300, ["--attention-backend", "FLASH_ATTN"]),
])
def test_the_realtime_model_gets_a_backend_on_blackwell_only(capability, added):
    assert launch.serving_command(REALTIME_ARGUMENTS, REALTIME_TABLE, capability) == [
        *BASE_COMMAND, *REALTIME_ARGUMENTS, *added
    ]


def test_the_realtime_encoder_supports_the_backend_named_for_blackwell():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    # The list is read from the source: importing vLLM's CUDA platform needs libcuda, which the image build has not.
    source = Path(find_spec("vllm.model_executor.models.whisper_causal").origin).read_text()
    supported = source.split("_SUPPORTED_BACKENDS = tuple(", 1)[1].split(")", 1)[0]

    def class_name(backend):
        return AttentionBackendEnum[backend].value.rsplit(".", 1)[1]

    assert class_name(launch.gpu_value(REALTIME_TABLE["defaults"][0]["by_gpu"], B300)) in supported
    # vLLM's first choice on compute capability 10.x. Once the encoder supports it, the table can go.
    assert class_name("FLASHINFER") not in supported


def graph_settings(capability):
    """The compilation config vLLM builds from what the launcher adds for deepseek-v4-1-flash on a GPU."""
    from vllm.config import CompilationConfig

    added = deepseek_defaults(capability)
    value = added[added.index(GRAPHS_FLAG) + 1]
    # Built from the value itself: vLLM's argument parser needs a device, which the image build has not.
    return value, CompilationConfig(**json.loads(value))


def deepseek_defaults(capability, arguments=DEEPSEEK_ARGUMENTS):
    """What the launcher adds for deepseek-v4-1-flash on a GPU."""
    return launch.serving_command(arguments, DEEPSEEK_TABLE, capability)[len(BASE_COMMAND) + len(arguments):]


def test_deepseek_keeps_decode_graphs_only_before_blackwell():
    value, settings = graph_settings(HOPPER)
    assert deepseek_defaults(HOPPER) == [GRAPHS_FLAG, value]
    assert json.loads(value) == json.loads(DECODE_GRAPHS)
    assert settings.cudagraph_mode.name == "FULL_DECODE_ONLY"
    assert settings.prefill_cudagraph_capture_token_sizes is None


@pytest.mark.parametrize("capability", BLACKWELL)
def test_deepseek_captures_prefill_graphs_on_blackwell(capability):
    value, settings = graph_settings(capability)
    assert json.loads(value) == {
        **json.loads(DECODE_GRAPHS),
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "prefill_cudagraph_capture_token_sizes": PREFILL_GRAPH_SIZES,
        "cudagraph_decode_attn_metadata": True,
    }
    assert settings.cudagraph_mode.name == "FULL_AND_PIECEWISE"
    assert settings.prefill_cudagraph_capture_token_sizes == PREFILL_GRAPH_SIZES
    assert settings.mode == 0 and settings.pass_config.fuse_allreduce_rms is False


@pytest.mark.parametrize("capability", BLACKWELL)
def test_no_step_on_blackwell_holds_more_tokens_than_its_largest_prefill_graph(capability):
    assert deepseek_defaults(capability)[:2] == [BATCH_FLAG, str(max(PREFILL_GRAPH_SIZES))]


@pytest.mark.parametrize("served_name", ["deepseek-v4-1-flash", "deepseek-v4-1-flash-1214"])
@pytest.mark.parametrize("config_hash", DEFAULT_CONFIG_HASHES)
@pytest.mark.parametrize("capability", BLACKWELL)
def test_the_default_deepseek_config_has_kernel_choices_for_blackwell(capability, config_hash, served_name):
    architecture = {B200: "100a", B300: "103a"}[capability]
    pattern = f"{served_name}/{launch.CACHE_FILES}/{launch.KERNEL_CHOICES}/*/{architecture}/{config_hash}/*.json"
    assert list(launch.MODELS_DIRECTORY.glob(pattern))


def test_the_1214_name_gets_what_the_image_ships_for_deepseek():
    arguments = [*DEEPSEEK_ARGUMENTS]
    arguments[arguments.index("deepseek-v4-1-flash")] = "deepseek-v4-1-flash-1214"
    assert launch.model_directory(arguments).resolve() == launch.model_directory(DEEPSEEK_ARGUMENTS).resolve()
    assert json.loads(launch.table_path(arguments).read_text()) == DEEPSEEK_TABLE


@pytest.mark.parametrize("capability", ALL_GPUS)
def test_a_deepseek_config_with_graph_settings_of_its_own_gets_nothing_added(capability):
    arguments = [*DEEPSEEK_ARGUMENTS, GRAPHS_FLAG, DECODE_GRAPHS]
    assert deepseek_defaults(capability, arguments) == []


def test_a_batch_limit_set_by_a_deepseek_config_is_kept():
    arguments = [*DEEPSEEK_ARGUMENTS, BATCH_FLAG, "4096"]
    assert deepseek_defaults(B200, arguments) == deepseek_defaults(B200)[2:]


def test_deepseek_spaces_its_prefill_steps_on_b300_only():
    assert INTERVAL_FLAG not in deepseek_defaults(HOPPER) + deepseek_defaults(B200)
    added = deepseek_defaults(B300)
    assert added[added.index(INTERVAL_FLAG) + 1] == B300_PREFILL_INTERVAL
    assert added.index(INTERVAL_FLAG) < added.index(GRAPHS_FLAG)


def test_a_value_that_looks_like_a_flag_name_is_not_a_flag():
    arguments = [*MODEL_ARGUMENTS, "--chat-template", "attention-backend"]
    assert launch.serving_command(arguments, TABLE, HOPPER)[-4:] == [
        *HOPPER_BACKEND, "--spec-tokens", "4"
    ]


@pytest.mark.parametrize("arguments,expected", [
    (MODEL_ARGUMENTS, Path("/opt/tinfoil/models/gemma4-31b/hardware.json")),
    (["/tinfoil/models/x", "--served-model-name=gemma4-31b"], Path("/opt/tinfoil/models/gemma4-31b/hardware.json")),
    (["/tinfoil/models/x", "--served-model-name", "gpt-oss-120b"], None),
    (["/tinfoil/models/x", "--served-model-name", "../gemma4-31b"], None),
    (["/tinfoil/models/x"], None),
])
def test_the_table_is_found_by_served_model_name(arguments, expected):
    assert launch.table_path(arguments) == expected


def test_shipped_cache_files_are_copied_and_existing_ones_kept(tmp_path):
    source, target = tmp_path / "shipped", tmp_path / "cache"
    (source / "a" / "b").mkdir(parents=True)
    (source / "a" / "b" / "measured.json").write_text("shipped")
    (source / "a" / "kept.json").write_text("shipped")
    (target / "a").mkdir(parents=True)
    (target / "a" / "kept.json").write_text("measured here")

    assert launch.seed_cache(source, target) == ([target / "a" / "b" / "measured.json"], [])
    assert (target / "a" / "b" / "measured.json").read_text() == "shipped"
    assert (target / "a" / "kept.json").read_text() == "measured here"
    assert launch.seed_cache(source, target) == ([], [])
    assert not list(target.rglob("*.partial"))


def test_a_file_for_every_rank_is_written_once_for_each(tmp_path):
    source, target = tmp_path / "shipped", tmp_path / "cache"
    (source / "a").mkdir(parents=True)
    (source / "a" / "choices_rank{rank}.json").write_text("shipped")
    (source / "a" / "one.json").write_text("shipped")
    (target / "a").mkdir(parents=True)
    (target / "a" / "choices_rank1.json").write_text("measured here")

    written, errors = launch.seed_cache(source, target, ranks=3)

    assert not errors
    assert written == [target / "a" / "choices_rank0.json", target / "a" / "choices_rank2.json", target / "a" / "one.json"]
    assert (target / "a" / "choices_rank1.json").read_text() == "measured here"
    assert not (target / "a" / "choices_rank{rank}.json").exists()


@pytest.mark.parametrize("arguments,expected", [
    ([], 1),
    (["--tensor-parallel-size", "4"], 4),
    (["--tensor_parallel_size=8"], 8),
    (["--tensor-parallel-size", "2", "--tensor-parallel-size", "4"], 4),
    (["--tensor-parallel-size", "many"], 1),
    (["--tensor-parallel-size", "0"], 1),
])
def test_the_ranks_are_the_tensor_parallel_size(arguments, expected):
    assert launch.rank_count([*MODEL_ARGUMENTS, *arguments]) == expected


def test_a_file_that_cannot_be_copied_is_left_out(tmp_path):
    source, target = tmp_path / "shipped", tmp_path / "cache"
    source.mkdir()
    (source / "first.json").write_text("shipped")
    (source / "second.json").write_text("shipped")
    target.mkdir()
    # A directory in the place of the first file's partial copy.
    (target / "first.json.partial").mkdir()

    written, errors = launch.seed_cache(source, target)

    assert written == [target / "second.json"]
    assert len(errors) == 1 and isinstance(errors[0], OSError)


def test_shipped_cache_files_can_be_read_by_any_user():
    shipped = [path for path in launch.MODELS_DIRECTORY.glob(f"*/{launch.CACHE_FILES}/**/*") if path.is_file()]
    assert shipped
    for path in shipped:
        # The server runs as a user that owns none of the image's files.
        assert path.stat().st_mode & 0o004, path
        directory = path.parent
        while directory != launch.MODELS_DIRECTORY.parent:
            assert directory.stat().st_mode & 0o005 == 0o005, directory
            directory = directory.parent
        json.loads(path.read_text())


@pytest.mark.parametrize("environment,expected", [
    ({"VLLM_CACHE_ROOT": "/scratch/vllm"}, Path("/scratch/vllm")),
    ({"XDG_CACHE_HOME": "/scratch/cache"}, Path("/scratch/cache/vllm")),
    ({}, Path.home() / ".cache" / "vllm"),
])
def test_the_cache_directory_is_the_one_vllm_uses(environment, expected, monkeypatch):
    import vllm.envs

    assert launch.cache_root(environment) == expected
    for name in ("VLLM_CACHE_ROOT", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert Path(vllm.envs.VLLM_CACHE_ROOT) == expected


def test_a_shipped_managed_store_is_copied_and_flashinfer_is_pointed_at_the_copy(tmp_path, monkeypatch):
    from vllm.model_executor.warmup.flashinfer_autotune_cache import resolve_flashinfer_autotune_v2_root

    shipped = tmp_path / "models" / "some-model" / launch.CACHE_FILES / launch.MANAGED_CHOICES / "v2" / "0123"
    shipped.mkdir(parents=True)
    (shipped / "manifest.json").write_text("{}")
    copied = tmp_path / "cache" / launch.MANAGED_CHOICES
    arguments = ["/tinfoil/models/x", "--served-model-name", "some-model"]
    started = []
    monkeypatch.setattr(launch, "MODELS_DIRECTORY", tmp_path / "models")
    monkeypatch.setattr(sys, "argv", ["launch.py", *arguments])
    monkeypatch.setattr(os, "execv", lambda path, command: started.append(command))
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv(launch.REQUIRE_KERNEL_CHOICES, raising=False)
    # Set by hand first, so that the value the launcher sets is taken back after the test.
    monkeypatch.setenv(launch.MANAGED_CHOICES_ROOT, "/set/by/the/config")

    launch.main()
    assert os.environ[launch.MANAGED_CHOICES_ROOT] == "/set/by/the/config"
    del os.environ[launch.MANAGED_CHOICES_ROOT]
    launch.main()

    assert os.environ[launch.MANAGED_CHOICES_ROOT] == str(copied)
    assert resolve_flashinfer_autotune_v2_root() == copied
    assert (copied / "v2" / "0123" / "manifest.json").read_text() == "{}"
    assert started == [[*launch.SIDECAR_COMMAND, *arguments]] * 2
    assert launch.REQUIRE_KERNEL_CHOICES not in os.environ


def test_the_safeguard_model_gets_the_cache_files_of_gpt_oss(tmp_path):
    copied = {}
    for name in ("gpt-oss-120b", "gpt-oss-safeguard-120b"):
        directory = launch.model_directory(["/tinfoil/models/x", "--served-model-name", name])
        written, errors = launch.seed_cache(directory / launch.CACHE_FILES, tmp_path / name)
        assert written and not errors
        copied[name] = {path.relative_to(tmp_path / name): path.read_bytes() for path in written}
    assert copied["gpt-oss-safeguard-120b"] == copied["gpt-oss-120b"]


def test_a_model_without_shipped_files_has_no_directory():
    assert launch.model_directory(["/tinfoil/models/x", "--served-model-name", "llama3-3-70b"]) is None
    assert launch.model_directory(["/tinfoil/models/x", "--served-model-name", "../gemma4-31b"]) is None
    assert launch.model_directory(MODEL_ARGUMENTS) == Path("/opt/tinfoil/models/gemma4-31b")


def test_a_launcher_that_is_root_for_the_workers_ids_fills_the_home_directory_as_its_owner(tmp_path, monkeypatch):
    ids = launch.ids
    shipped = tmp_path / "models" / "some-model" / launch.CACHE_FILES
    shipped.mkdir(parents=True)
    steps = []
    monkeypatch.setattr(launch, "MODELS_DIRECTORY", tmp_path / "models")
    monkeypatch.setattr(launch, "IMAGE_CACHE_FILES", tmp_path / "absent")
    monkeypatch.setattr(sys, "argv", ["launch.py", "/tinfoil/models/x", "--served-model-name", "some-model"])
    monkeypatch.setattr(launch, "copy_cache", lambda source, ranks=1: steps.append("copy"))
    monkeypatch.setattr(os, "execv", lambda path, command: steps.append("start"))
    monkeypatch.setattr(os, "geteuid", lambda: ids.ROOT)
    monkeypatch.setattr(ids, "home_owner", lambda: (1234, 5678))
    monkeypatch.setattr(ids, "act_as", lambda user, group: steps.append(("act as", user, group)))
    monkeypatch.setattr(ids, "act_as_root", lambda: steps.append("act as root"))
    monkeypatch.setattr(launch.confine, "refuse_new_privileges", lambda: steps.append("no new privileges"))

    def launched() -> list:
        steps.clear()
        launch.main()
        return steps

    monkeypatch.delenv(ids.VARIABLE, raising=False)
    assert launched() == ["copy", "start"]
    monkeypatch.setenv(ids.VARIABLE, ids.UNIQUE)
    assert launched() == [("act as", 1234, 5678), "copy", "act as root", "no new privileges", "start"]
    # The sidecar refuses to go on from a launcher that is not root.
    monkeypatch.setattr(os, "geteuid", lambda: 65534)
    assert launched() == ["copy", "start"]

    def refused(user, group):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "geteuid", lambda: ids.ROOT)
    monkeypatch.setattr(ids, "act_as", refused)
    with pytest.raises(SystemExit) as ended:
        launched()
    assert ids.VARIABLE in str(ended.value.code) and steps == []
