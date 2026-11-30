"""Check that the kernel choices a model ships fit the libraries in the image."""

import json
import re
from importlib.metadata import version

import launch

CACHE_NAME = "flashinfer_autotune_cache"
PINNED_PACKAGE = re.compile(r"([A-Za-z0-9_.-]+)==([^:;]+)")


def shipped_files():
    pattern = f"*/{launch.CACHE_FILES}/{CACHE_NAME}/*/*/*/*.json"
    return sorted(launch.MODELS_DIRECTORY.glob(pattern))


def test_a_model_ships_kernel_choices():
    assert shipped_files()


def test_shipped_kernel_choices_were_measured_with_the_installed_flashinfer():
    installed = version("flashinfer-python")
    for path in shipped_files():
        directory = path.relative_to(launch.MODELS_DIRECTORY).parts[3]
        recorded = json.loads(path.read_text())["_metadata"]["flashinfer_version"]
        assert (directory, recorded) == (installed, installed), (
            f"{path} was measured with FlashInfer {recorded} and the image has {installed}: measure again"
        )


def test_shipped_kernel_choices_were_measured_with_the_installed_packages():
    for path in shipped_files():
        recorded = json.loads(path.read_text())["_metadata"]["cutlass_dsl_version"]
        packages = PINNED_PACKAGE.findall(recorded)
        assert packages, path
        for name, measured_with in packages:
            assert version(name) == measured_with, (
                f"{path} was measured with {name} {measured_with} and the image has {version(name)}: measure again"
            )
