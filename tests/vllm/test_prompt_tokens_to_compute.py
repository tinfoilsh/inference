"""Check the prompt tokens an engine reports that its running and its waiting requests have yet to compute."""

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
# The most tokens one step computes.
STEP_TOKENS = 16
SAMPLED = 7
MODEL_NAME = "lab"
# A prompt of two full blocks and half of a third: three steps compute it.
PROMPT = list(range(2, 42))
# The same prompt and twenty tokens more.
LONGER = PROMPT + list(range(42, 62))
# What the stand-in for a cache outside the GPU holds of every prompt.
TIER_TOKENS = 2 * BLOCK_SIZE

RUNNING = "vllm:num_prompt_tokens_to_compute_running"
WAITING = "vllm:num_prompt_tokens_to_compute_waiting"


class Tier(KVConnectorBase_V1):
    """Stands in for a cache outside the GPU: it holds the first blocks of every prompt and loads them between steps."""

    # Whether a finished request's blocks stay held, as while they are saved.
    holds_finished = False

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        held = max(0, TIER_TOKENS - num_computed_tokens)
        return held, held > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def request_finished(self, request, block_ids):
        return self.holds_finished, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


def configuration(model_directory, running: int = 2, tier: bool = False) -> VllmConfig:
    """The configuration of a model that exists only as one."""
    model = {
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "n_embd": 8,
        "n_head": 2,
        "n_layer": 1,
        "n_positions": CONTEXT_LENGTH,
        "vocab_size": 64,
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
    vllm_config.cache_config.num_gpu_blocks = KV_BLOCKS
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
            kv_cache_config=KVCacheConfig(num_blocks=KV_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[group]),
            structured_output_manager=StructuredOutputManager(self.vllm_config),
            block_size=BLOCK_SIZE,
            collect_stats=True,
        )
        init_none_hash(sha256)
        self.block_hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
        self.outputs: dict[int, EngineCoreOutputs] = {}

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
        """Give the scheduler a step's output, and return the counts it then reports: running, waiting.

        `loaded` names the requests whose blocks the tier has loaded meanwhile.
        """
        scheduled, sampling = step
        names = list(scheduled.num_scheduled_tokens)
        output = ModelRunnerOutput(
            req_ids=names,
            sampled_token_ids=[[SAMPLED] if name in sampling else [] for name in names],
            kv_connector_output=KVConnectorOutput(finished_recving=set(loaded)) if loaded else None,
        )
        self.outputs = self.scheduler.update_from_output(scheduled, output)
        return self.reported()

    def step(self, loaded: tuple[str, ...] = ()) -> tuple[int, int]:
        return self.finish(self.schedule(), loaded)

    def reported(self) -> tuple[int, int]:
        """The counts in the statistics of the last output."""
        (statistics,) = [outputs.scheduler_stats for outputs in self.outputs.values() if outputs.scheduler_stats]
        return statistics.num_prompt_tokens_to_compute_running, statistics.num_prompt_tokens_to_compute_waiting

    def counted_now(self) -> tuple[int, int]:
        """The counts of statistics made between two steps."""
        statistics = self.scheduler.make_stats()
        return statistics.num_prompt_tokens_to_compute_running, statistics.num_prompt_tokens_to_compute_waiting

    def preempt(self) -> None:
        """Preempt every running request, as the scheduler does when it resets its cache."""
        assert self.scheduler.reset_prefix_cache(reset_running_requests=True)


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


def test_a_waiting_request_counts_its_whole_prompt(tmp_path, monkeypatch):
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


def test_a_finished_request_whose_blocks_are_held_counts_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(Tier, "holds_finished", True)
    engine = Engine(tmp_path, tier=True)
    engine.add("long", LONGER)
    engine.step()
    engine.step(loaded=("long",))
    assert engine.step() == (len(LONGER) - TIER_TOKENS - STEP_TOKENS, 0)

    # Aborted with part of its prompt to compute; the scheduler keeps the request while the tier holds its blocks.
    engine.scheduler.finish_requests("long", RequestStatus.FINISHED_ABORTED)
    assert engine.step() == (0, 0)
    assert engine.scheduler.requests["long"].is_finished()


def test_the_metrics_page_shows_both_counts_for_each_engine(tmp_path, monkeypatch, metrics_page):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = Engine(tmp_path, running=1)
    logger = PrometheusStatLogger(engine.vllm_config, [0, 1])
    idle, busy = (f'{{engine="{index}",model_name="{MODEL_NAME}"}}' for index in (0, 1))
    # Both series are on the page, as gauges, before an engine reports anything.
    lines = metrics_page()
    assert f"# TYPE {RUNNING} gauge" in lines and f"# TYPE {WAITING} gauge" in lines
    assert f"{RUNNING}{busy} 0.0" in lines and f"{WAITING}{busy} 0.0" in lines

    engine.add("first", PROMPT)
    engine.add("second", PROMPT + [42])
    engine.step()
    # The statistics reach the server as the engine's process sends them.
    (sent,) = engine.outputs.values()
    received = MsgpackDecoder(EngineCoreOutputs).decode(MsgpackEncoder().encode(sent))
    logger.record(scheduler_stats=received.scheduler_stats, iteration_stats=None, engine_idx=1)

    lines = metrics_page()
    assert f"{RUNNING}{busy} {len(PROMPT) - STEP_TOKENS}.0" in lines
    assert f"{WAITING}{busy} {len(PROMPT) + 1}.0" in lines
    # The other engine has reported nothing.
    assert f"{RUNNING}{idle} 0.0" in lines and f"{WAITING}{idle} 0.0" in lines
