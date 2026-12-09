"""Check that the RunAI loader applies --ignore-patterns to a local model directory."""

from pathlib import Path

import pytest
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.runai_streamer_loader import RunaiModelStreamerLoader

SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
DRAFT = "mtp.safetensors"


@pytest.fixture
def model_directory(tmp_path: Path) -> str:
    """A pack as Inkling 2's is laid out: the target's shards and the draft
    model's weights side by side."""
    for name in [*SHARDS, DRAFT]:
        (tmp_path / name).write_bytes(b"")
    return str(tmp_path)


def files_loaded(model_directory: str, **settings) -> list[str]:
    loader = RunaiModelStreamerLoader(LoadConfig(load_format="runai_streamer", **settings))
    return sorted(Path(file).name for file in loader._prepare_weights(model_directory, None))


def test_a_file_the_flag_names_is_left_out(model_directory):
    assert files_loaded(model_directory, ignore_patterns=[DRAFT]) == SHARDS


def test_one_pattern_given_as_a_string_counts(model_directory):
    assert files_loaded(model_directory, ignore_patterns=DRAFT) == SHARDS


def test_without_the_flag_every_file_is_loaded(model_directory):
    assert files_loaded(model_directory) == sorted([*SHARDS, DRAFT])


def test_a_pattern_is_matched_against_the_path_below_the_directory(model_directory):
    # The directory's own name is in every file's full path and in none of
    # the paths below it, so a pattern that names it leaves nothing out.
    assert files_loaded(model_directory, ignore_patterns=[f"*{Path(model_directory).name}*"]) == sorted([*SHARDS, DRAFT])


def test_a_directory_left_with_no_weights_is_refused(model_directory):
    with pytest.raises(RuntimeError, match="Cannot find any safetensors"):
        files_loaded(model_directory, ignore_patterns=["*.safetensors"])
