"""Check the FP32 router a model can opt in to: its weight, its kernel choice and its matmul tile on Blackwell."""

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed import parallel_state
from vllm.model_executor.determinism import batch_invariant_configs as configs
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

HIDDEN, EXPERTS = 6144, 256
DEFAULT = {"BLOCK_SIZE_K": 32}


def kernel_choices(gate: GateLinear) -> list[bool]:
    return [
        gate.allow_specialized_router_gemm,
        gate.allow_fp32_router_gemm,
        gate.allow_bf16x3_router_gemm,
        gate.allow_cublas_router_gemm,
        gate.allow_rocm_bf16x3_router_gemm,
        gate.allow_ll_bf16_gemm,
        gate.allow_ll_fp32w_gemm,
    ]


def alone(monkeypatch):
    """A layer is built here without the group of ranks it would belong to."""
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))


def test_an_opted_in_gate_keeps_fp32_and_takes_no_kernel_by_batch_size(monkeypatch):
    alone(monkeypatch)
    gate = GateLinear(64, 16, params_dtype=torch.bfloat16, batch_invariant=True)
    assert gate.weight.dtype == torch.float32 and gate.out_dtype == torch.float32
    assert not any(kernel_choices(gate))


def test_a_gate_is_unchanged_unless_it_opts_in(monkeypatch):
    alone(monkeypatch)
    gate = GateLinear(64, 16, params_dtype=torch.bfloat16, out_dtype=torch.float32)
    assert gate.weight.dtype == torch.bfloat16 and not gate.batch_invariant_router


def test_an_opted_in_gate_refuses_a_bias(monkeypatch):
    alone(monkeypatch)
    with pytest.raises(ValueError):
        GateLinear(64, 16, bias=True, batch_invariant=True)


def test_the_router_tile_is_for_small_fp32_batches_on_blackwell(monkeypatch):
    blackwell = configs._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["blackwell"]
    monkeypatch.setattr(configs, "_TUNED_MATMUL_CONFIGS_RESOLVED", True)
    monkeypatch.setattr(configs, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", blackwell)
    small = configs._get_matmul_config(192, EXPERTS, HIDDEN, torch.float32, DEFAULT)
    assert small["BLOCK_SIZE_K"] == 256
    # Larger batches, other shapes and other devices keep what they had.
    assert configs._get_matmul_config(4096, EXPERTS, HIDDEN, torch.float32, DEFAULT) is DEFAULT
    assert configs._get_matmul_config(192, EXPERTS, 4096, torch.float32, DEFAULT) is DEFAULT
    monkeypatch.setattr(configs, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", configs._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["hopper"])
    assert configs._get_matmul_config(192, EXPERTS, HIDDEN, torch.float32, DEFAULT) is DEFAULT
