"""Check that the cache blocks a request is given are cleared before it uses them, for a model of any kind."""

import json

import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import KVCacheConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

CONTEXT_LENGTH = 64
BLOCK_SIZE = 16
KV_BLOCKS = 32
# A prompt that ends inside its second block.
PROMPT = list(range(3, 3 + BLOCK_SIZE + 4))


def cache_of_a_plain_model() -> KVCacheConfig:
    """The cache of a model with attention layers of one precision, whose blocks vLLM does not clear by itself."""
    attention = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
    group = KVCacheGroup({"layer": attention}, FullAttentionManager.config(), attention.block_size, attention.dcp_sharded)
    return KVCacheConfig(num_blocks=KV_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[group])


def scheduler(model_directory) -> Scheduler:
    """A scheduler for a model that exists only as a configuration."""
    configuration = {
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "n_embd": 8,
        "n_head": 2,
        "n_layer": 1,
        "n_positions": CONTEXT_LENGTH,
        "vocab_size": 32,
        "bos_token_id": 1,
        "eos_token_id": 1,
    }
    (model_directory / "config.json").write_text(json.dumps(configuration))
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(model_directory), skip_tokenizer_init=True, dtype="float32", seed=0),
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=CONTEXT_LENGTH,
            max_model_len=CONTEXT_LENGTH,
            is_encoder_decoder=False,
        ),
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
        # Named, since the machine the image is built on has no device to infer.
        device_config=DeviceConfig(device="cpu"),
    )
    vllm_config.cache_config.num_gpu_blocks = KV_BLOCKS
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=cache_of_a_plain_model(),
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )


def test_a_plain_model_has_its_new_blocks_cleared():
    cache = cache_of_a_plain_model()
    assert not cache.has_mamba_layers and not cache.has_mixed_precision_kv_cache
    assert cache.needs_kv_cache_zeroing


def test_the_runner_is_told_every_block_a_request_is_given(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = scheduler(tmp_path)
    engine.add_request(Request("first", PROMPT, SamplingParams(max_tokens=1), None))
    scheduled = engine.schedule()
    given = scheduled.scheduled_new_reqs[0].block_ids[0]
    # A prompt that fills one block and part of the next.
    assert len(given) == 2 and sorted(scheduled.new_block_ids_to_zero) == sorted(given)

    # The request ends and gives its blocks back; the next one is given the same blocks, cleared again.
    ended = ModelRunnerOutput(req_ids=["first"], sampled_token_ids=[[7]])
    engine.update_from_output(scheduled, ended)
    engine.add_request(Request("second", PROMPT[: BLOCK_SIZE // 2], SamplingParams(max_tokens=1), None))
    again = engine.schedule()
    reused = again.scheduled_new_reqs[0].block_ids[0]
    assert set(reused) <= set(given)
    assert sorted(again.new_block_ids_to_zero) == sorted(reused)
