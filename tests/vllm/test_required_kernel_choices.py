"""Check that a model that ships kernel choices fails a start that finds none, before anything is measured."""

import contextlib
import sys
from types import SimpleNamespace

import pytest
import vllm.envs
import vllm.utils.flashinfer
from vllm.distributed import parallel_state
from vllm.model_executor.warmup import kernel_warmup

import launch

CHOICES_FILE = "autotune_configs_dp0_rank0.json"
SHIPPING_MODEL = "deepseek-v4-1-flash"
OTHER_MODEL = "gemma4-31b"


@pytest.fixture
def start(monkeypatch, tmp_path):
    """One rank that looks for its choices in an empty directory, and the runs it measured with."""
    measured = []
    group = SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None)
    tuner = SimpleNamespace(_dirty=False)
    autotuner = SimpleNamespace(AutoTuner=SimpleNamespace(get=lambda: tuner), set_autotune_process_group=lambda group: None)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None)), get_model=lambda: None
    )
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", autotuner)
    monkeypatch.setattr(vllm.utils.flashinfer, "autotune", lambda **_: contextlib.nullcontext())
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(kernel_warmup, "_flashinfer_autotune_skip_ops", lambda runner: None)
    monkeypatch.setattr(kernel_warmup, "use_flashinfer_autotune_v2", lambda runner: False)
    monkeypatch.setattr(kernel_warmup, "resolve_rank_flashinfer_autotune_file", lambda runner: tmp_path / CHOICES_FILE)
    monkeypatch.setattr(kernel_warmup, "_run_flashinfer_autotune_dummy_runs", lambda runner, **_: measured.append(runner))
    monkeypatch.setattr(kernel_warmup, "replayssm_autotune_warmup", lambda runner: None)

    return SimpleNamespace(run=lambda: kernel_warmup.flashinfer_autotune(runner), measured=measured)


def test_a_start_that_requires_its_choices_fails_without_measuring(start, monkeypatch, tmp_path):
    monkeypatch.setenv(launch.REQUIRE_KERNEL_CHOICES, "1")
    with pytest.raises(RuntimeError, match=str(tmp_path / CHOICES_FILE)):
        start.run()
    assert not start.measured


def test_a_start_that_does_not_require_them_measures(start, monkeypatch):
    monkeypatch.delenv(launch.REQUIRE_KERNEL_CHOICES, raising=False)
    start.run()
    assert len(start.measured) == 1


def test_the_launcher_requires_the_choices_of_a_model_that_ships_some():
    assert launch.REQUIRE_KERNEL_CHOICES in vllm.envs.environment_variables
    assert launch.ships_kernel_choices(launch.MODELS_DIRECTORY / SHIPPING_MODEL)
    assert not launch.ships_kernel_choices(launch.MODELS_DIRECTORY / OTHER_MODEL)
