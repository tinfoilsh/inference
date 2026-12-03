"""Check that a model that ships kernel choices fails a start that finds none, before anything is measured."""

import contextlib
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import vllm.envs
import vllm.utils.flashinfer
from vllm.distributed import parallel_state
from vllm.model_executor.warmup import kernel_warmup

import launch

CHOICES_FILE = "autotune_configs_dp0_rank0.json"
SHIPPING_MODEL = ["/tinfoil/models/x", "--served-model-name", "ships-choices", "--tensor-parallel-size", "4"]
OTHER_MODEL = ["/tinfoil/models/x", "--served-model-name", "gpt-oss-120b"]
B200 = (10, 0)


@pytest.fixture
def start(monkeypatch, tmp_path):
    """One rank that looks for its choices in an empty directory, and the runs it measured with."""
    measured = []
    group = SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None)
    tuner = SimpleNamespace(_dirty=False)
    autotuner = SimpleNamespace(AutoTuner=SimpleNamespace(get=lambda: tuner), set_autotune_process_group=lambda group: None)
    runner = SimpleNamespace(
        # An empty model: a base with Kimi's kernels walks its modules once another test has loaded them.
        vllm_config=SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None)), get_model=torch.nn.Module
    )
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", autotuner)
    monkeypatch.setattr(vllm.utils.flashinfer, "autotune", lambda **_: contextlib.nullcontext())
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(kernel_warmup, "_flashinfer_autotune_skip_ops", lambda runner: None)
    monkeypatch.setattr(kernel_warmup, "use_flashinfer_autotune_v2", lambda runner: managed)
    monkeypatch.setattr(kernel_warmup, "resolve_rank_flashinfer_autotune_file", lambda runner: tmp_path / CHOICES_FILE)
    monkeypatch.setattr(kernel_warmup, "_run_flashinfer_autotune_dummy_runs", lambda runner, **_: measured.append(runner))
    # Newer vLLM bases also measure the multimodal encoder on a miss.
    monkeypatch.setattr(kernel_warmup, "_run_flashinfer_autotune_mm_encoder", lambda runner: None, raising=False)
    monkeypatch.setattr(kernel_warmup, "replayssm_autotune_warmup", lambda runner: None)

    managed = False

    def run(managed_cache=False):
        nonlocal managed
        managed = managed_cache
        kernel_warmup.flashinfer_autotune(runner)

    return SimpleNamespace(run=run, measured=measured)


def test_a_start_that_requires_its_choices_fails_without_measuring(start, monkeypatch, tmp_path):
    monkeypatch.setenv(launch.REQUIRE_KERNEL_CHOICES, "1")
    with pytest.raises(RuntimeError, match=str(tmp_path / CHOICES_FILE)):
        start.run()
    assert not start.measured


def test_a_start_that_requires_its_choices_fails_where_no_choice_file_is_read(start, monkeypatch):
    monkeypatch.setenv(launch.REQUIRE_KERNEL_CHOICES, "1")
    with pytest.raises(RuntimeError, match=launch.REQUIRE_KERNEL_CHOICES):
        start.run(managed_cache=True)
    assert not start.measured


def test_a_start_that_does_not_require_them_measures(start, monkeypatch):
    monkeypatch.delenv(launch.REQUIRE_KERNEL_CHOICES, raising=False)
    start.run()
    assert len(start.measured) == 1


@pytest.fixture
def launch_with(monkeypatch, tmp_path):
    """Run the launcher on an environment of its own, up to where it would start the server; returns that environment.

    The models directory is the test's too, with one model that ships a kernel choice file: an image built on
    another vLLM base ships none of them."""
    choices = tmp_path / "models" / SHIPPING_MODEL[2] / launch.CACHE_FILES / launch.KERNEL_CHOICES / "0.7.3" / "100a" / "hash"
    choices.mkdir(parents=True)
    (choices / f"autotune_configs_dp0_rank{launch.RANK}.json").write_text("{}")
    monkeypatch.setattr(launch, "MODELS_DIRECTORY", tmp_path / "models")

    def run(arguments, **environment):
        environment = {"HOME": str(tmp_path), **environment}
        monkeypatch.setattr(os, "environ", environment)
        monkeypatch.setattr(os, "execv", lambda path, command: None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: B200)
        monkeypatch.setattr(sys, "argv", ["launch.py", *arguments])
        launch.main()
        return environment

    return run


def test_the_launcher_requires_the_choices_of_a_model_that_ships_some(launch_with, tmp_path):
    assert launch.REQUIRE_KERNEL_CHOICES in vllm.envs.environment_variables
    assert launch_with(SHIPPING_MODEL)[launch.REQUIRE_KERNEL_CHOICES] == "1"
    assert list(tmp_path.rglob("*_rank3.json"))


def test_the_launcher_keeps_what_the_config_says_about_requiring_them(launch_with):
    environment = launch_with(SHIPPING_MODEL, **{launch.REQUIRE_KERNEL_CHOICES: "0"})
    assert environment[launch.REQUIRE_KERNEL_CHOICES] == "0"


def test_the_launcher_requires_nothing_of_a_model_that_ships_none(launch_with):
    assert launch.REQUIRE_KERNEL_CHOICES not in launch_with(OTHER_MODEL)
