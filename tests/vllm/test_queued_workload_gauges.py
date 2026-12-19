"""Check the queued work an engine reports, and the prompt tokens its requests have yet to compute."""

import json

import pytest
import torch
from prometheus_client import REGISTRY, generate_latest
from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorMetadata
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import KVCacheConfig, get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager

CONTEXT_LENGTH = 128
BLOCK_SIZE = 16
KV_BLOCKS = 32
# A cache that two running requests and the load of a third fill: it has no block for a fourth request, nor a
# fifth one for a request that runs.
SCARCE_KV_BLOCKS = 11
# The most tokens one step computes.
STEP_TOKENS = 16
SAMPLED = 7
MODEL_NAME = "lab"
# A prompt of two full blocks and half of a third: three steps compute it.
PROMPT = list(range(2, 42))
# The same prompt and twenty tokens more.
LONGER = PROMPT + list(range(42, 62))
# Prompts that share no block with those or with each other.
OTHER = list(range(70, 110))
STORED = list(range(120, 180))
LATE = list(range(190, 230))
# What the stand-in for a cache outside the GPU holds of a prompt.
TIER_TOKENS = 2 * BLOCK_SIZE

REMAINING = "vllm:remaining_uncached_prefill_tokens"


class Tier(KVConnectorBase_V1):
    """Stands in for a cache outside the GPU: it holds the first blocks of prompts and loads them between steps."""

    # The requests whose prompts it holds; every one when None.
    stored: set[str] | None = None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self.stored is not None and request.request_id not in self.stored:
            return 0, False
        held = max(0, TIER_TOKENS - num_computed_tokens)
        return held, held > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def request_finished(self, request, block_ids):
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


def configuration(model_directory, running: int = 2, tier: bool = False, blocks: int = KV_BLOCKS) -> VllmConfig:
    """The configuration of a model that exists only as one."""
    model = {
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "n_embd": 8,
        "n_head": 2,
        "n_layer": 1,
        "n_positions": CONTEXT_LENGTH,
        "vocab_size": 256,
        "bos_token_id": 1,
        "eos_token_id": 1,
    }
    (model_directory / "config.json").write_text(json.dumps(model))
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(model_directory),
            served_model_name=MODEL_NAME,
            skip_tokenizer_init=True,
            dtype="float32",
            seed=0,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=running,
            max_num_batched_tokens=STEP_TOKENS,
            max_model_len=CONTEXT_LENGTH,
            is_encoder_decoder=False,
            # The stand-in tier keeps one list of blocks per request.
            disable_hybrid_kv_cache_manager=True if tier else None,
        ),
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
        # Named, since the machine the image is built on has no device to infer.
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=(
            KVTransferConfig(kv_connector=Tier.__name__, kv_role="kv_both", kv_connector_module_path=__name__)
            if tier
            else None
        ),
    )
    vllm_config.cache_config.num_gpu_blocks = blocks
    return vllm_config


class Engine:
    """A scheduler that makes statistics, and the outputs a model runner would give it."""

    def __init__(self, model_directory, ahead: bool = False, **options) -> None:
        self.vllm_config = configuration(model_directory, **options)
        attention = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
        group = KVCacheGroup(
            {"layer": attention}, FullAttentionManager.config(), attention.block_size, attention.dcp_sharded
        )
        # With `ahead` the scheduler is the one that schedules a step before the last one's output is in.
        self.scheduler = (AsyncScheduler if ahead else Scheduler)(
            vllm_config=self.vllm_config,
            kv_cache_config=KVCacheConfig(
                num_blocks=self.vllm_config.cache_config.num_gpu_blocks, kv_cache_tensors=[], kv_cache_groups=[group]
            ),
            structured_output_manager=StructuredOutputManager(self.vllm_config),
            block_size=BLOCK_SIZE,
            collect_stats=True,
        )
        init_none_hash(sha256)
        self.block_hasher = get_request_block_hasher(BLOCK_SIZE, sha256)

    def add(self, name: str, prompt: list[int], max_tokens: int = 8) -> None:
        params = SamplingParams(max_tokens=max_tokens)
        self.scheduler.add_request(Request(name, prompt, params, None, block_hasher=self.block_hasher))

    def schedule(self):
        """Schedule a step: what the scheduler made of it, and the requests that sample a token at its end."""
        scheduled = self.scheduler.schedule()
        requests = self.scheduler.requests
        sampling = [name for name in scheduled.num_scheduled_tokens if not requests[name].is_prefill_chunk]
        return scheduled, sampling

    def finish(self, step, loaded: tuple[str, ...] = ()) -> tuple[int, int]:
        """Give the scheduler a step's output, and return the tokens it then reports to compute: running, queued.

        `loaded` names the requests whose blocks the tier has loaded meanwhile.
        """
        scheduled, sampling = step
        names = list(scheduled.num_scheduled_tokens)
        output = ModelRunnerOutput(
            req_ids=names,
            sampled_token_ids=[[SAMPLED] if name in sampling else [] for name in names],
            kv_connector_output=KVConnectorOutput(finished_recving=set(loaded)) if loaded else None,
        )
        outputs = self.scheduler.update_from_output(scheduled, output)
        (self.statistics,) = [sent.scheduler_stats for sent in outputs.values() if sent.scheduler_stats]
        (self.sent,) = outputs.values()
        return remaining(self.statistics)

    def step(self, loaded: tuple[str, ...] = ()) -> tuple[int, int]:
        return self.finish(self.schedule(), loaded)

    def counted_now(self) -> tuple[int, int]:
        """The tokens to compute in statistics made between two steps."""
        return remaining(self.scheduler.make_stats())

    def preempt(self) -> None:
        """Preempt every running request, as the scheduler does when it resets its cache."""
        assert self.scheduler.reset_prefix_cache(reset_running_requests=True)


def remaining(statistics) -> tuple[int, int]:
    """The tokens that the running and the queued requests have yet to compute."""
    queued = statistics.queued_workload.sum_remaining_uncached_prefill_tokens
    return statistics.running_remaining_uncached_prefill_tokens, queued


def summary(statistics) -> tuple[int, int, int, int]:
    """The engine's own summary of its queue: prefill requests and tokens, decode requests and tokens."""
    queued = statistics.queued_workload
    return (
        queued.num_prefill_requests,
        queued.sum_prefill_tokens,
        queued.num_decode_requests,
        queued.sum_decode_kv_tokens,
    )


@pytest.fixture
def metrics_page():
    """Reads the lines of the server's metrics page; vLLM's metrics are taken off it afterwards."""
    yield lambda: generate_latest(REGISTRY).decode().splitlines()
    unregister_vllm_metrics()


def test_a_running_request_counts_the_prompt_tokens_no_step_has_computed(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path)
    engine.add("long", PROMPT)
    assert engine.step() == (len(PROMPT) - STEP_TOKENS, 0)
    assert engine.step() == (len(PROMPT) - 2 * STEP_TOKENS, 0)
    # The step that computes the end of the prompt, then a step that only samples.
    assert engine.step() == (0, 0)
    assert engine.step() == (0, 0)


def test_tokens_taken_from_the_cache_count_as_computed(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path)
    engine.add("first", PROMPT, max_tokens=1)
    while engine.scheduler.requests:
        engine.step()

    # The two full blocks of the first prompt are in the cache, and the step computes one block more.
    engine.add("second", LONGER)
    assert engine.step() == (len(LONGER) - 2 * BLOCK_SIZE - STEP_TOKENS, 0)


def test_a_step_in_flight_has_computed_nothing_yet(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path, ahead=True)
    engine.add("long", PROMPT)
    first, second = engine.schedule(), engine.schedule()
    # The second step's tokens are scheduled, and counted as still to compute until its output is in.
    assert second[0].num_scheduled_tokens == {"long": STEP_TOKENS}
    assert engine.finish(first) == (len(PROMPT) - STEP_TOKENS, 0)
    assert engine.finish(second) == (len(PROMPT) - 2 * STEP_TOKENS, 0)


def test_a_queued_request_counts_its_whole_prompt_until_it_is_scheduled(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path, running=1)
    engine.add("first", PROMPT, max_tokens=1)
    engine.add("second", PROMPT)
    assert engine.step() == (len(PROMPT) - STEP_TOKENS, len(PROMPT))
    assert engine.step() == (len(PROMPT) - 2 * STEP_TOKENS, len(PROMPT))
    # The first request ends. The second still waits, and counts whole though its first blocks are in the cache.
    assert engine.step() == (0, len(PROMPT))
    assert list(engine.scheduler.requests) == ["second"]
    scheduled, sampling = engine.schedule()
    assert scheduled.num_scheduled_tokens == {"second": len(PROMPT) - 2 * BLOCK_SIZE}
    assert engine.finish((scheduled, sampling)) == (0, 0)


def test_a_preempted_request_counts_the_output_tokens_it_replays(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path)
    engine.add("long", PROMPT)
    for _ in range(5):
        engine.step()
    request = engine.scheduler.requests["long"]
    assert request.num_output_tokens == 3

    # All but the last sampled token is computed again before the request samples its next one.
    engine.preempt()
    assert request.status == RequestStatus.PREEMPTED
    replayed = len(PROMPT) + 2
    assert engine.counted_now() == (0, replayed)
    assert engine.step() == (replayed - STEP_TOKENS, 0)
    assert engine.step() == (replayed - 2 * STEP_TOKENS, 0)
    assert engine.step() == (0, 0)
    assert request.num_output_tokens == 4


def test_a_step_that_a_preemption_left_in_flight_computes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path, ahead=True)
    engine.add("long", PROMPT)
    first, second = engine.schedule(), engine.schedule()
    engine.preempt()
    assert engine.counted_now() == (0, len(PROMPT))

    # The request runs again while the two steps of before are still in flight: their outputs change nothing.
    again = engine.schedule()
    assert again[0].num_scheduled_tokens == {"long": STEP_TOKENS}
    assert engine.finish(first) == (len(PROMPT), 0)
    assert engine.finish(second) == (len(PROMPT), 0)
    assert engine.finish(again) == (len(PROMPT) - STEP_TOKENS, 0)


def test_a_request_that_loads_cached_blocks_counts_what_the_load_leaves(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path, tier=True)
    engine.add("long", LONGER)
    # The tier's blocks load between steps: the request waits for them, and its cache lookup is done.
    assert engine.step() == (0, len(LONGER) - TIER_TOKENS)
    assert engine.scheduler.requests["long"].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.step(loaded=("long",)) == (0, len(LONGER) - TIER_TOKENS)
    assert engine.step() == (len(LONGER) - TIER_TOKENS - STEP_TOKENS, 0)


def test_the_engine_summary_and_the_tokens_to_compute_count_a_queue_differently(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(Tier, "stored", {"loading"})
    engine = Engine(tmp_path, running=3, tier=True, blocks=SCARCE_KV_BLOCKS)
    engine.add("ahead", PROMPT, max_tokens=CONTEXT_LENGTH)
    engine.add("preempted", OTHER, max_tokens=CONTEXT_LENGTH)
    for _ in range(5):
        engine.step()
    engine.add("loading", STORED)
    engine.add("fresh", LATE)
    # The load of the one takes the last blocks that the other would need.
    assert engine.step() == (0, 40 + 28)
    assert summary(engine.statistics) == (1, 40, 1, 32)

    # The request ahead grows until no block is left for it, and the engine preempts the one behind it.
    preempted = engine.scheduler.requests["preempted"]
    for _ in range(CONTEXT_LENGTH):
        if preempted.status != RequestStatus.RUNNING:
            break
        engine.step()
    assert preempted.status == RequestStatus.PREEMPTED and preempted.num_output_tokens == 22
    # The engine's summary: the request of 40 tokens that no step has reached as prefill work; the two others as
    # decode work, with the 32 tokens that the load brings and none of the preempted request.
    assert summary(engine.statistics) == (1, 40, 2, 32)
    # To compute: that prompt, the 28 tokens the load leaves of 60, and the preempted prompt of 40 tokens with 21 of
    # its output tokens.
    assert remaining(engine.statistics) == (0, 40 + 28 + 61)


def test_the_queue_is_summarized_without_iteration_details(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path, running=1)
    assert not engine.vllm_config.observability_config.enable_logging_iteration_details
    engine.add("first", PROMPT)
    engine.add("second", PROMPT)
    step = engine.schedule()
    engine.finish(step)
    assert summary(engine.statistics) == (1, len(PROMPT), 0, 0)
    # Nothing is counted for the lines that logging of iteration details prints.
    assert step[0].iteration_details is None


def test_the_metrics_page_shows_the_queue_and_the_tokens_to_compute(tmp_path, monkeypatch, metrics_page):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(Tier, "stored", {"loading"})
    engine = Engine(tmp_path, tier=True)
    logger = PrometheusStatLogger(engine.vllm_config, [0, 1])
    idle, busy = (f'engine="{index}",model_name="{MODEL_NAME}"' for index in (0, 1))
    families = ["queued_prefill_requests", "queued_prefill_tokens", "queued_decode_requests", "queued_decode_kv_tokens"]
    # Every series is on the page, as a gauge, before an engine reports anything.
    lines = metrics_page()
    for family in families:
        assert f"# TYPE vllm:{family} gauge" in lines and f"vllm:{family}{{{busy}}} 0.0" in lines
    assert f"# TYPE {REMAINING} gauge" in lines
    assert f'{REMAINING}{{{busy},state="running"}} 0.0' in lines
    assert f'{REMAINING}{{{busy},state="queued"}} 0.0' in lines

    # A request that runs and one that starts to; behind them a load, and two requests that no step has reached.
    engine.add("first", PROMPT)
    engine.add("loading", STORED)
    engine.add("second", OTHER)
    for _ in range(3):
        engine.step()
    engine.add("third", LATE)
    engine.add("fourth", LATE[:BLOCK_SIZE])
    engine.step()
    # The statistics reach the server as the engine's process sends them.
    received = MsgpackDecoder(EngineCoreOutputs).decode(MsgpackEncoder().encode(engine.sent))
    logger.record(scheduler_stats=received.scheduler_stats, iteration_stats=None, engine_idx=1)

    lines = metrics_page()
    assert f"vllm:queued_prefill_requests{{{busy}}} 2.0" in lines
    assert f"vllm:queued_prefill_tokens{{{busy}}} 56.0" in lines
    assert f"vllm:queued_decode_requests{{{busy}}} 1.0" in lines
    assert f"vllm:queued_decode_kv_tokens{{{busy}}} 32.0" in lines
    assert f'{REMAINING}{{{busy},state="running"}} 17.0' in lines
    assert f'{REMAINING}{{{busy},state="queued"}} 84.0' in lines
    # The other engine has reported nothing.
    assert f"vllm:queued_prefill_tokens{{{idle}}} 0.0" in lines and f'{REMAINING}{{{idle},state="queued"}} 0.0' in lines
