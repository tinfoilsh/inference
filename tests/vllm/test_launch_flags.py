"""Check that every flag the launch rules allow is an exact vLLM option."""

from pathlib import Path

import vllm.platforms
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

ALLOWED_FLAGS = Path(__file__).with_name("launch_flags.txt").read_text().split()
SINGLE_USE_ARGUMENTS = Path(__file__).with_name("single_use_arguments.txt").read_text().split()
BUILD_DEVICE = "cuda"


def option_names(monkeypatch) -> set[str]:
    # The image is built without a GPU, and the parser's defaults need a device type.
    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", BUILD_DEVICE)
    parser = make_arg_parser(FlexibleArgumentParser())
    return {option for action in parser._actions for option in action.option_strings}


def test_allowed_flags_are_exact_option_names(monkeypatch):
    options = option_names(monkeypatch)
    unknown = [flag for flag in ALLOWED_FLAGS if f"--{flag}" not in options]
    assert ALLOWED_FLAGS and not unknown


def test_single_use_arguments_are_exact_option_names(monkeypatch):
    options = option_names(monkeypatch)
    flags = [argument for argument in SINGLE_USE_ARGUMENTS if argument.startswith("--")]
    assert flags and not [flag for flag in flags if flag not in options]
    # A config cannot set these itself, so they cannot be given twice.
    assert not {flag.removeprefix("--") for flag in flags} & set(ALLOWED_FLAGS)
