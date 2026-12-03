"""Check that Kimi K3's delta attention gives a zero output on a step without attention metadata."""

from types import SimpleNamespace

import pytest
import torch
from vllm.models.kimi_k3.nvidia import kda

LAYER = "model.layers.0.self_attn"
TOKENS, HEADS, HEAD_SIZE = 4, 2, 128


@pytest.mark.parametrize("metadata", [None, {}])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_step_without_metadata_gives_a_zero_output(monkeypatch, metadata, dtype):
    monkeypatch.setattr(kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))
    layer = kda.KimiK3DeltaAttention.__new__(kda.KimiK3DeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = LAYER
    output = torch.full((1, TOKENS, HEADS, HEAD_SIZE), float("nan"), dtype=dtype)
    unused = torch.empty(0, dtype=dtype)
    layer._forward(unused, unused, unused, unused, output)
    assert torch.equal(output, torch.zeros_like(output))
