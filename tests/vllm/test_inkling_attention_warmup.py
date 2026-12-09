"""Check that Inkling 2's attention warm-up asks for the kernels its requests use."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.triton_utils import HAS_TRITON, gl, gluon, triton

# Without a GPU vLLM stands in for Triton with placeholders, which lack two names the module uses while it loads.
if not HAS_TRITON:
    gl.nvidia = SimpleNamespace(blackwell=None)
    gluon.jit = triton.jit

from vllm.models.inkling2.nvidia import attention as layers  # noqa: E402
from vllm.models.inkling2.nvidia.ops import attention as ops  # noqa: E402

HEADS, KV_HEADS, HEAD_SIZE, RANKS = 48, 8, 128, 4
MAX_REQUESTS, MAX_TOKENS, CONFIGURED_BLOCK = 64, 8192, 64
EXTENT, COMPUTE_UNITS = 1024, 148
# tml_fa4 compiles one merge kernel for every split count up to two to this power, at this head size.
SMALLEST_MERGE_KERNEL = 5


def layer(is_local, block_size):
    made = layers.Inkling2Attention.__new__(layers.Inkling2Attention)
    torch.nn.Module.__init__(made)
    made.is_local, made.fp8_kv, made.head_dim = is_local, False, HEAD_SIZE
    made.kv_cache = torch.empty(1, KV_HEADS // RANKS, block_size, 2 * HEAD_SIZE)
    return made


def warmup_keys(bound):
    text = SimpleNamespace(
        num_attention_heads=HEADS,
        swa_num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        swa_num_key_value_heads=KV_HEADS,
        head_dim=HEAD_SIZE,
        swa_head_dim=HEAD_SIZE,
        rel_extent=EXTENT,
        sliding_window_size=EXTENT,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(get_text_config=lambda: text), dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_seqs=MAX_REQUESTS, max_num_batched_tokens=MAX_TOKENS),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=CONFIGURED_BLOCK),
        compilation_config=SimpleNamespace(static_forward_context=bound),
    )
    return ops._INKLING2_FA4_REL_ATTENTION_KERNEL.get_warmup_keys(config)


@pytest.fixture(autouse=True)
def four_ranks(monkeypatch):
    monkeypatch.setattr(ops, "get_tensor_model_parallel_world_size", lambda: RANKS)
    monkeypatch.setattr(ops, "kv_cache_dtype_str_to_dtype", lambda *arguments: torch.bfloat16)
    monkeypatch.setattr(ops, "num_compute_units", lambda: COMPUTE_UNITS)


def test_the_warm_up_builds_for_the_block_size_of_the_bound_caches():
    keys = warmup_keys({"full": layer(False, 128), "window": layer(True, 256), "other": object()})
    assert {key.block_size for key in keys if not key.is_local} == {128}
    assert {key.block_size for key in keys if key.is_local} == {256}


def test_the_warm_up_builds_for_the_configured_block_size_while_no_cache_is_bound():
    unbound = layer(False, 128)
    unbound.kv_cache = torch.tensor([])
    assert {key.block_size for key in warmup_keys({"full": unbound})} == {CONFIGURED_BLOCK}


def merge_kernel(num_splits):
    """The split count class tml_fa4 compiles its merge kernel for, at this head size."""
    return max(SMALLEST_MERGE_KERNEL, (num_splits - 1).bit_length())


def test_the_warm_up_has_the_merge_kernel_of_every_launch_the_scheduler_serves():
    keys = warmup_keys({"full": layer(False, 128)})
    warmed = {
        (key.max_seqlen_q, merge_kernel(key.num_splits))
        for key in keys
        if not key.is_local and key.num_warps_bucket is not None
    }
    kv_heads = KV_HEADS // RANKS
    served = 0
    # Every launch size the split scheduler takes, and the first one it does not.
    for num_tokens in range(1, ops._FA4_SCHEDULER_MAX_ROWS // kv_heads + 2):
        for longest in range(1, num_tokens + 1):
            lengths = np.array([longest] + [1] * (num_tokens - longest))
            num_splits, scheduler = ops.plan_attention(False, lengths, lengths, HEADS // RANKS, kv_heads)
            if not scheduler:
                continue
            served += 1
            assert (ops.bucket_max_seqlen_q(longest), merge_kernel(num_splits)) in warmed, (num_tokens, longest)
    assert served
