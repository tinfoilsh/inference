"""Check what a sparse MLA layer hands its kernels on a step that carries a new prompt."""

from types import SimpleNamespace

import flashinfer.decode
import pytest
import torch
from vllm.model_executor.layers.attention.mla_attention import MLACommonBaseImpl
from vllm.models.deepseek_v32 import attention
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as sparse

HEADS, RANK, NOPE, ROPE, VALUE = 2, 8, 6, 4, 5
TOPK, BLOCK = 128, 64
TOKENS, DECODES = 6, 2


@pytest.fixture
def launches(monkeypatch):
    """The decode kernel's launches, with no counters reserved."""
    seen = []
    monkeypatch.setattr(
        flashinfer.decode, "trtllm_batch_decode_with_kv_cache_mla", lambda **kwargs: seen.append(kwargs), raising=False
    )
    monkeypatch.setattr(sparse, "_fi_sparse_kv_counters", None)
    return seen


def launch(tokens):
    impl = object.__new__(sparse.FlashInferMLASparseImpl)
    impl._workspace_buffer = torch.zeros(16, dtype=torch.int8)
    impl.bmm1_scale = impl.bmm2_scale = 1.0
    impl.is_nope_mla = impl.need_to_return_lse_for_decode = impl.use_prims_ts = False
    impl.index_group = None
    impl.kv_lora_rank, impl.qk_nope_head_dim, impl.qk_rope_head_dim = RANK, NOPE, ROPE
    impl._forward_mqa_kernel(
        torch.zeros(tokens, HEADS, RANK + ROPE),
        torch.zeros(2, BLOCK, RANK + ROPE),
        torch.zeros(tokens, TOPK, dtype=torch.int32),
        torch.zeros(tokens, dtype=torch.int32),
        layer=None,
        block_size=BLOCK,
        is_decode=True,
    )


def test_the_decode_kernel_is_named_so_that_no_launch_searches_for_it(launches):
    launch(TOKENS)
    assert [kwargs["backend"] for kwargs in launches] == ["trtllm-gen"]


def mixed_step(monkeypatch, mqa_q, context_ranks=1):
    """Run the eager part of a layer on a step of two decode rows and four rows of a new prompt."""
    calls = []
    layer = SimpleNamespace(
        indexer=None,
        skip_topk=False,
        layer_name="layer",
        use_pcp=False,
        impl=SimpleNamespace(
            record_logical_topk_ready=lambda: None,
            prepare_for_batch=lambda metadata: None,
            dcp_world_size=context_ranks,
        ),
        _use_sparse_mha=lambda metadata: True,
        rotary_emb=lambda positions, q_pe: (q_pe, None),
        forward_impl=lambda *args, **kwargs: calls.append(kwargs),
    )
    metadata = SimpleNamespace(num_actual_tokens=TOKENS, num_decode_tokens=DECODES)
    monkeypatch.setattr(attention, "get_attention_context", lambda name: (metadata, None, None, None))
    attention.DeepseekV32Attention._sparse_indexer_and_attn(
        layer,
        torch.arange(TOKENS),
        None,
        torch.zeros(TOKENS, HEADS, NOPE, dtype=torch.bfloat16),
        torch.zeros(TOKENS, HEADS, ROPE, dtype=torch.bfloat16),
        None,
        None,
        None,
        torch.zeros(TOKENS, RANK),
        torch.zeros(TOKENS, ROPE),
        None,
        mqa_q,
        torch.zeros(TOKENS, HEADS * VALUE),
    )
    (kwargs,) = calls
    return kwargs


def test_a_mixed_step_attends_its_decode_rows_with_the_query_the_graph_packed(monkeypatch):
    packed = torch.zeros(TOKENS, HEADS, RANK + ROPE, dtype=torch.float8_e4m3fn)
    assert mixed_step(monkeypatch, packed)["mqa_q_prepared"] is packed


def test_a_mixed_step_without_a_packed_query_prepares_it_as_before(monkeypatch):
    rotated = torch.zeros(TOKENS, HEADS, ROPE, dtype=torch.bfloat16)
    assert mixed_step(monkeypatch, rotated)["mqa_q_prepared"] is None


def test_a_mixed_step_whose_ranks_share_the_context_prepares_the_query_as_before(monkeypatch):
    packed = torch.zeros(TOKENS, HEADS, RANK + ROPE, dtype=torch.float8_e4m3fn)
    assert mixed_step(monkeypatch, packed, context_ranks=2)["mqa_q_prepared"] is None


class PrefillKernel:
    """A prefill backend that answers with ones."""

    def __init__(self, writes_out):
        self.writes_out = writes_out
        self.outs = []

    def supports_out(self):
        return self.writes_out

    def run_prefill_new_tokens(self, q, k, v, return_softmax_lse, out=None, output_scale=None):
        self.outs.append(out)
        if out is None:
            out = torch.empty(q.shape[0], HEADS, VALUE)
        return out.fill_(1.0)


def new_prompt_rows(kernel, output):
    impl = SimpleNamespace(
        num_heads=HEADS,
        qk_nope_head_dim=NOPE,
        v_head_dim=VALUE,
        dcp_world_size=1,
        kv_b_proj=lambda kv_c: (torch.zeros(kv_c.shape[0], HEADS * (NOPE + VALUE)),),
        _concat_k_nope_k_pe=lambda k_nope, k_pe: k_nope,
    )
    prefill = SimpleNamespace(
        prefill_backend=kernel, q_data_type=torch.float32, output_dtype=torch.float32, chunked_context=None
    )
    MLACommonBaseImpl.forward_mha(
        impl,
        torch.zeros(TOKENS, HEADS, NOPE + ROPE),
        torch.zeros(TOKENS, RANK),
        torch.zeros(TOKENS, 1, ROPE),
        None,
        SimpleNamespace(prefill=prefill),
        None,
        output,
    )


def test_a_prefill_kernel_that_takes_an_output_writes_the_layers_rows_in_place():
    kernel, output = PrefillKernel(writes_out=True), torch.zeros(TOKENS, HEADS * VALUE)
    new_prompt_rows(kernel, output)
    (out,) = kernel.outs
    assert out.shape == (TOKENS, HEADS, VALUE) and out.data_ptr() == output.data_ptr()
    assert output.eq(1.0).all()


@pytest.mark.parametrize("output_dtype", [torch.float32, torch.float64])
def test_any_other_prefill_result_is_copied_as_before(output_dtype):
    # A kernel without the argument, and one whose result is of another type than the layer's rows.
    kernel = PrefillKernel(writes_out=output_dtype is not torch.float32)
    output = torch.zeros(TOKENS, HEADS * VALUE, dtype=output_dtype)
    new_prompt_rows(kernel, output)
    assert kernel.outs == [None]
    assert output.eq(1.0).all()
