"""Check that the image ships compiled files and current model inspection results for vLLM."""

from importlib.util import cache_from_source
from pathlib import Path

import vllm
from vllm.model_executor.models import registry

import launch


def test_vllm_has_compiled_files():
    assert Path(cache_from_source(vllm.__file__)).is_file()


def test_shipped_inspection_results_are_current(monkeypatch):
    """vLLM reads every shipped result instead of inspecting the class again."""
    lazy = registry._LazyRegisteredModel
    models = [model for model in registry.ModelRegistry.models.values() if isinstance(model, lazy)]

    def stale():
        shipped = [model for model in models if (model._get_cache_dir() / model._get_cache_filename()).is_file()]
        return len(shipped), [
            model.class_name for model in shipped if model._load_modelinfo_from_cache(model._get_module_hash()) is None
        ]

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(launch.IMAGE_CACHE_FILES))
    # Resolving a model's module imports its package, which other tests expect not to be loaded.
    shipped, stale_classes = registry._run_in_subprocess(stale)
    assert shipped > 0
    assert stale_classes == []
