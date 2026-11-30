"""Check that the image ships its build of Kimi K3's native AttnRes kernel and which kernel is taken."""

import importlib
from pathlib import Path

import pytest
import torch
from vllm import _custom_ops

attn_res = importlib.import_module("vllm.models.kimi_k3.nvidia.ops.attn_res")

HIDDEN = 7168
SWITCH = "VLLM_KIMI_K3_NATIVE_ATTN_RES"


class TritonKernel:
    def __init__(self, taken):
        self.taken = taken

    def __getitem__(self, grid):
        return lambda *arguments, **options: self.taken.append("triton")


def kernels_taken(monkeypatch, blocks=6, family=100, shipped=True):
    """Call attn_res as a device of this capability family would."""
    taken = []
    platform = attn_res.current_platform
    monkeypatch.setattr(platform, "is_device_capability_family", lambda wanted: wanted == family, raising=False)
    monkeypatch.setattr(platform, "is_arch_support_pdl", lambda: False, raising=False)
    # Without a GPU vLLM stands in for Triton with a placeholder that lacks this.
    monkeypatch.setattr(attn_res.triton, "next_power_of_2", lambda size: 8192, raising=False)
    monkeypatch.setattr(_custom_ops, "kimi_k3_attn_res", lambda *arguments: taken.append("upstream"))
    monkeypatch.setattr(torch.ops._C, "kimi_k3_attn_res", lambda *arguments: taken.append("upstream"), raising=False)
    image = (lambda *arguments: taken.append("image")) if shipped else None
    monkeypatch.setattr(attn_res, "_native_attn_res", image)
    monkeypatch.setattr(attn_res, "_attn_res_kernel", TritonKernel(taken))
    prefix = torch.zeros(2, HIDDEN, dtype=torch.bfloat16)
    weight = torch.zeros(HIDDEN, dtype=torch.bfloat16)
    attn_res.attn_res(
        prefix,
        torch.zeros_like(prefix),
        torch.zeros(2, 8, HIDDEN, dtype=torch.bfloat16),
        weight,
        weight,
        weight,
        num_blocks=blocks,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=1e-6,
    )
    return taken


def test_the_image_ships_its_build_of_the_native_kernel():
    assert Path(attn_res._NATIVE_KERNEL_LIBRARY).is_file()
    assert attn_res._native_attn_res is torch.ops.tinfoil.kimi_k3_attn_res
    arguments = torch.ops.tinfoil.kimi_k3_attn_res.default._schema.arguments
    assert [argument.name for argument in arguments] == [
        "prefix",
        "delta",
        "blocks",
        "norm_weight",
        "qk_weight",
        "output_norm_weight",
        "output",
        "num_blocks",
        "block_write_idx",
        "eps",
        "output_norm_eps",
    ]


@pytest.mark.parametrize("blocks", [0, 5, 6, 8])
def test_the_images_kernel_is_taken_on_blackwell(monkeypatch, blocks):
    monkeypatch.delenv(SWITCH, raising=False)
    assert kernels_taken(monkeypatch, blocks) == ["image"]
    monkeypatch.setenv(SWITCH, "1")
    assert kernels_taken(monkeypatch, blocks) == ["image"]


def test_the_switch_takes_the_triton_kernel(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert kernels_taken(monkeypatch) == ["triton"]


def test_the_triton_kernel_is_taken_where_the_images_kernel_cannot_be(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert kernels_taken(monkeypatch, shipped=False) == ["triton"]
    assert kernels_taken(monkeypatch, family=90) == ["triton"]
