"""Check that the kernel choices a model ships fit the libraries in the image."""

import json
import re
from importlib.metadata import version

import launch

CACHE_NAME = launch.KERNEL_CHOICES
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


# The choices a start of each model asks for, counted when its store was measured.
MANAGED_ENTRIES = {"gpt-oss-120b": 22, "gpt-oss-safeguard-120b": 22}


def managed_stores():
    pattern = f"*/{launch.CACHE_FILES}/{launch.MANAGED_CHOICES}/*/*/manifest.json"
    return sorted(launch.MODELS_DIRECTORY.glob(pattern))


def test_a_model_ships_a_managed_store():
    assert managed_stores()


def test_a_shipped_managed_store_is_the_one_flashinfer_reads_in_this_image():
    from flashinfer.autotune_cache import ManagedAutotuneCache
    from flashinfer.autotuner.autotuner import _collect_metadata

    for path in managed_stores():
        manifest = json.loads(path.read_text())
        # The image build has no GPU: the store names the one it was measured on.
        installed = {**_collect_metadata(), "gpu": manifest["gpu"]}
        store = ManagedAutotuneCache(manifest=installed, root=path.parents[2])
        assert store.manifest == manifest and store.env_dir == path.parent, (
            f"{path.parent} was measured with other libraries than the image has: measure again"
        )
        entries = sorted((path.parent / "entries").glob("*.json"))
        model = path.relative_to(launch.MODELS_DIRECTORY).parts[0]
        assert len(entries) == MANAGED_ENTRIES[model], (
            f"{path.parent} holds {len(entries)} choices: a start would measure the missing ones"
        )
        for entry in entries:
            assert store.lookup(json.loads(entry.read_text())["key"]) is not None, entry


def test_no_model_ships_a_managed_store_beside_kernel_choice_files():
    # The variable that places a managed store also moves where vLLM reads the files of each rank.
    for store in managed_stores():
        model = launch.MODELS_DIRECTORY / store.relative_to(launch.MODELS_DIRECTORY).parts[0]
        assert not (model / launch.CACHE_FILES / CACHE_NAME).exists(), model
