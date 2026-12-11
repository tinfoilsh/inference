"""Copy the served model's cache files, add its per-GPU default flags, then start the sidecar."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from single_use import confine, ids  # noqa: E402

SIDECAR_COMMAND = ("/opt/tinfoil/inference-sidecar", "vllm", "serve")
MODELS_DIRECTORY = Path("/opt/tinfoil/models")
TABLE_NAME = "hardware.json"
CACHE_FILES = "vllm-cache"
IMAGE_CACHE_FILES = Path("/opt/tinfoil") / CACHE_FILES
KERNEL_CHOICES = "flashinfer_autotune_cache"
REQUIRE_KERNEL_CHOICES = "VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE"
MANAGED_CHOICES = "flashinfer_autotune_v2"
MANAGED_CHOICES_ROOT = "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
RANK = "{rank}"
RANKS_FLAG = "--tensor-parallel-size"
SERVED_NAME_FLAG = "--served-model-name"
ANY_GPU = "default"
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def flag_name(argument):
    """Return the flag vLLM resolves an argument to, or None for a value."""
    if not argument.startswith("--"):
        return None
    key = argument.split("=", 1)[0]
    head, dot, path = key.partition(".")
    return head.replace("_", "-") + dot + path


def flag_values(arguments, flag):
    """Yield the values given to a flag, in either `--flag value` form."""
    for index, argument in enumerate(arguments):
        if flag_name(argument) != flag:
            continue
        if "=" in argument:
            yield argument.split("=", 1)[1]
        elif index + 1 < len(arguments):
            yield arguments[index + 1]


def is_set(arguments, reference):
    """Whether the config sets a flag, or one key of a flag's JSON value."""
    if any(flag_name(argument) == reference for argument in arguments):
        return True
    flag, _, key = reference.partition(".")
    if not key:
        return False
    for value in flag_values(arguments, flag):
        try:
            parsed = json.loads(value)
        except ValueError:
            continue
        if isinstance(parsed, dict) and (key in parsed or key.replace("_", "-") in parsed):
            return True
    return False


def gpu_value(by_gpu, capability):
    """Pick the most specific entry for a (major, minor) compute capability."""
    major, minor = capability
    for key in (f"{major}.{minor}", str(major), ANY_GPU):
        if key in by_gpu:
            return by_gpu[key]
    return None


def serving_command(arguments, table, capability):
    arguments = list(arguments)
    for default in table["defaults"]:
        value = gpu_value(default["by_gpu"], capability)
        references = (default["flag"], *default.get("unless_set", ()))
        if value is None or any(is_set(arguments, reference) for reference in references):
            continue
        arguments.extend([default["flag"], value])
    return [*SIDECAR_COMMAND, *arguments]


def model_directory(arguments):
    """The directory of what the image ships for the served model, or None."""
    name = next(flag_values(arguments, SERVED_NAME_FLAG), "")
    if not SAFE_NAME.fullmatch(name):
        return None
    path = MODELS_DIRECTORY / name
    return path if path.is_dir() else None


def table_path(arguments):
    directory = model_directory(arguments)
    if directory is None:
        return None
    path = directory / TABLE_NAME
    return path if path.is_file() else None


def cache_root(environment):
    """vLLM's cache directory, found the way vllm.envs finds it."""
    home_cache = os.path.join(os.path.expanduser("~"), ".cache")
    default = os.path.join(environment.get("XDG_CACHE_HOME", home_cache), "vllm")
    return Path(os.path.expanduser(environment.get("VLLM_CACHE_ROOT", default)))


def rank_count(arguments):
    """The number of tensor-parallel ranks the config asks for."""
    sizes = [value for value in flag_values(arguments, RANKS_FLAG) if value.isdecimal()]
    return max(int(sizes[-1]), 1) if sizes else 1


def seed_cache(source, target, ranks=1):
    """Copy the files under source to the same places under target, once per rank for a name with {rank}."""
    written, errors = [], []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(source))
        names = [relative.replace(RANK, str(rank)) for rank in range(ranks)] if RANK in path.name else [relative]
        for name in names:
            destination = target / name
            if destination.exists():
                continue
            partial = destination.with_name(destination.name + ".partial")
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, partial)
                os.replace(partial, destination)
            except OSError as error:
                errors.append(error)
                continue
            written.append(destination)
    return written, errors


def copy_cache(source, ranks=1):
    """Seed vLLM's cache from a directory the image ships, and say what was copied."""
    written, errors = seed_cache(source, cache_root(os.environ), ranks)
    print(f"launch: {len(written)} cache files copied from {source}", flush=True)
    for error in errors:
        print(f"launch: a cache file was not copied: {error}", flush=True)


def main():
    arguments = sys.argv[1:]
    command = [*SIDECAR_COMMAND, *arguments]
    # A launcher that starts as root, for workers with user ids of their own, fills the home directory as its owner.
    borrows = ids.wanted() and os.geteuid() == ids.ROOT
    if borrows:
        try:
            ids.act_as(*ids.home_owner())
        except OSError as error:
            sys.exit(f"launch: {ids.VARIABLE}={ids.UNIQUE}, but the home directory's owner cannot be acted as: {error}")
    directory = model_directory(arguments)
    if directory is not None and (directory / CACHE_FILES).is_dir():
        copy_cache(directory / CACHE_FILES, rank_count(arguments))
        if (directory / CACHE_FILES / KERNEL_CHOICES).is_dir():
            # A start that finds no kernel choices for its configuration fails, unless the config says otherwise.
            os.environ.setdefault(REQUIRE_KERNEL_CHOICES, "1")
        if (directory / CACHE_FILES / MANAGED_CHOICES).is_dir():
            # The store FlashInfer keeps by itself is read where it was just copied.
            os.environ.setdefault(MANAGED_CHOICES_ROOT, str(cache_root(os.environ) / MANAGED_CHOICES))
    if IMAGE_CACHE_FILES.is_dir():
        copy_cache(IMAGE_CACHE_FILES)
    path = table_path(arguments)
    if path is not None:
        import torch

        table = json.loads(path.read_text())
        command = serving_command(arguments, table, torch.cuda.get_device_capability())
    if borrows:
        ids.act_as_root()
        # The container's capabilities are for the supervisor: no program file that asks for root may hand
        # them to whoever starts it.
        confine.refuse_new_privileges()
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
