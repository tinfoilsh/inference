"""Check the limits on the time a request's grammar may take in an engine step."""

import json
import threading
import time

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.kv_cache_utils import KVCacheConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.request import Request

from vllm.v1 import structured_output
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.structured_output import StructuredOutputManager

CONTEXT_LENGTH = 64
BLOCK_SIZE = 16
KV_BLOCKS = 32
SAMPLED = 7
# Generous, since the machine the image is built on may be busy.
STEP_LIMIT = 0.3
# How long the stand-in for a grammar that passes the step limit waits.
LONG = 3.0
EVERY_TOKEN = -1


class Grammar:
    """Stands in for a compiled grammar: allows one token, after a wait."""

    def __init__(self, allowed: int, seconds: float = 0.0) -> None:
        self.row = 1 << allowed
        self.seconds = seconds
        self.fill_threads: list[str] = []
        self.accepted: list[int] = []

    def fill_bitmask(self, bitmask: torch.Tensor, index: int) -> None:
        self.fill_threads.append(threading.current_thread().name)
        time.sleep(self.seconds)
        bitmask[index] = self.row

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        self.accepted.extend(tokens)
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        return tokens

    def rollback(self, num_tokens: int) -> None:
        pass

    def is_terminated(self) -> bool:
        return False

    def reset(self) -> None:
        pass


class Engine:
    """A scheduler for a model that exists only as a configuration, and the steps a model runner would take."""

    def __init__(self, model_directory) -> None:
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
        attention = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
        group = KVCacheGroup(
            {"layer": attention}, FullAttentionManager.config(), attention.block_size, attention.dcp_sharded
        )
        self.manager = StructuredOutputManager(vllm_config)
        self.scheduler = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=KVCacheConfig(num_blocks=KV_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[group]),
            structured_output_manager=self.manager,
            block_size=BLOCK_SIZE,
        )

    def add(self, name: str, grammar: Grammar | None = None) -> None:
        params = SamplingParams(max_tokens=32)
        if grammar is not None:
            params.structured_outputs = StructuredOutputsParams(json_object=True)
        request = Request(name, [3, 4, 5], params, None)
        if grammar is not None:
            # The engine core has a backend compile the constraint; here the request gets the stand-in.
            request.structured_output_request.grammar = grammar
        self.scheduler.add_request(request)

    def step(self):
        """One engine step: the names scheduled, the rows of the constrained ones, the outputs, the mask's time."""
        scheduled = self.scheduler.schedule()
        names = list(scheduled.num_scheduled_tokens)
        began = time.perf_counter()
        grammar_output = self.scheduler.get_grammar_bitmask(scheduled)
        seconds = time.perf_counter() - began
        rows = {}
        if grammar_output is not None:
            constrained = grammar_output.structured_output_request_ids
            rows = {name: int(grammar_output.grammar_bitmask[index][0]) for index, name in enumerate(constrained)}
        ran = ModelRunnerOutput(req_ids=names, sampled_token_ids=[[SAMPLED] for _ in names])
        outputs = {}
        for client in self.scheduler.update_from_output(scheduled, ran).values():
            outputs.update({output.request_id: output for output in client.outputs})
        return names, rows, outputs, seconds


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def limits(monkeypatch, step: float, mean: float = 0.0) -> None:
    monkeypatch.setenv("VLLM_STRUCTURED_OUTPUT_STEP_SECONDS", str(step))
    monkeypatch.setenv("VLLM_STRUCTURED_OUTPUT_MEAN_SECONDS", str(mean))


def test_without_a_limit_the_scheduler_thread_does_the_grammar_work(tmp_path, offline):
    engine = Engine(tmp_path)
    first, second = Grammar(3), Grammar(4)
    engine.add("plain")
    engine.add("first", first)
    engine.add("second", second)
    for _ in range(3):
        names, rows, outputs, _ = engine.step()
        assert sorted(names) == ["first", "plain", "second"]
        assert rows == {"first": first.row, "second": second.row}
        assert all(output.finish_reason is None and output.new_token_ids == [SAMPLED] for output in outputs.values())
    assert engine.manager._grammar_worker is None
    assert set(first.fill_threads) == {threading.current_thread().name}
    assert first.accepted == [SAMPLED] * 3


def test_with_a_limit_the_masks_and_the_tokens_are_the_same(tmp_path, offline, monkeypatch):
    limits(monkeypatch, STEP_LIMIT, STEP_LIMIT / 3)
    engine = Engine(tmp_path)
    first, second = Grammar(3), Grammar(4)
    engine.add("plain")
    engine.add("first", first)
    engine.add("second", second)
    for _ in range(3):
        names, rows, outputs, _ = engine.step()
        assert sorted(names) == ["first", "plain", "second"]
        assert rows == {"first": first.row, "second": second.row}
        assert all(output.finish_reason is None and output.new_token_ids == [SAMPLED] for output in outputs.values())
    worker = engine.manager._grammar_worker
    assert set(first.fill_threads) == {worker.name} != {threading.current_thread().name}
    assert first.accepted == [SAMPLED] * 3
    state = engine.scheduler.requests["first"].structured_output_request
    assert state.grammar_steps == 3 and 0 < state.grammar_seconds < STEP_LIMIT
    assert state.time_limit_error is None
    # The worker ends with the manager's other threads.
    engine.manager.clear_backend()
    worker.join(STEP_LIMIT)
    assert not worker.is_alive()


def test_a_grammar_that_takes_too_long_ends_its_own_request_and_no_other(tmp_path, offline, monkeypatch):
    limits(monkeypatch, STEP_LIMIT)
    engine = Engine(tmp_path)
    before, slow, after = Grammar(3), Grammar(5, LONG), Grammar(4)
    engine.add("plain")
    engine.add("before", before)
    engine.add("slow", slow)
    engine.add("after", after)
    names, rows, outputs, seconds = engine.step()
    assert sorted(names) == ["after", "before", "plain", "slow"]
    # The step waited for the limit, not for the grammar.
    assert STEP_LIMIT <= seconds < LONG / 2
    assert rows == {"before": before.row, "slow": EVERY_TOKEN, "after": after.row}
    assert outputs["slow"].finish_reason == FinishReason.ERROR
    assert outputs["slow"].error.code == "validation_error" and not outputs["slow"].error.retryable
    for name in ("plain", "before", "after"):
        assert outputs[name].finish_reason is None and outputs[name].new_token_ids == [SAMPLED]
        assert outputs[name].error is None
    # The grammar that is still at work was not handed the token.
    assert slow.accepted == [] and len(slow.fill_threads) == 1

    # The others go on, on another thread, while the first one finishes its call.
    (abandoned,) = engine.manager._abandoned_grammar_workers
    names, rows, outputs, seconds = engine.step()
    assert sorted(names) == ["after", "before", "plain"]
    assert rows == {"before": before.row, "after": after.row} and seconds < STEP_LIMIT
    assert abandoned.is_alive() and engine.manager._grammar_worker is not abandoned
    # What the abandoned call writes when it ends reaches no later step.
    current = engine.manager._grammar_bitmask
    kept = current.clone()
    abandoned.join(LONG * 2)
    assert not abandoned.is_alive()
    assert torch.equal(current, kept)
    names, rows, outputs, _ = engine.step()
    assert rows == {"before": before.row, "after": after.row}
    assert len(slow.fill_threads) == 1 and slow.accepted == []


def test_grammar_time_adds_up_over_the_steps_of_a_request(tmp_path, offline, monkeypatch):
    # Each mask takes a sixth of the step limit; the total may be the step limit plus a hundredth of it per step.
    limits(monkeypatch, STEP_LIMIT, STEP_LIMIT / 100)
    engine = Engine(tmp_path)
    quick, steady = Grammar(3), Grammar(5, STEP_LIMIT / 6)
    engine.add("quick", quick)
    engine.add("steady", steady)
    ended_at = None
    for number in range(1, 12):
        names, rows, outputs, seconds = engine.step()
        assert seconds < STEP_LIMIT
        assert outputs["quick"].finish_reason is None and rows["quick"] == quick.row
        if outputs["steady"].finish_reason is not None:
            ended_at = number
            break
        assert rows["steady"] == steady.row
    # Six masks reach the step limit; the allowance grows by less than one mask over these steps.
    assert ended_at in (6, 7, 8)
    assert outputs["steady"].finish_reason == FinishReason.ERROR
    assert outputs["steady"].error.code == "validation_error"
    assert engine.manager._abandoned_grammar_workers == []
    names, rows, outputs, _ = engine.step()
    assert names == ["quick"] and rows == {"quick": quick.row}


def test_requests_end_as_retryable_while_no_thread_is_free(tmp_path, offline, monkeypatch):
    limits(monkeypatch, STEP_LIMIT)
    monkeypatch.setattr(structured_output, "_MAX_ABANDONED_GRAMMAR_WORKERS", 1)
    engine = Engine(tmp_path)
    engine.add("plain")
    engine.add("slow", Grammar(5, LONG))
    names, rows, outputs, _ = engine.step()
    assert outputs["slow"].error.code == "validation_error"
    (abandoned,) = engine.manager._abandoned_grammar_workers

    waiting = Grammar(3)
    engine.add("next", waiting)
    names, rows, outputs, seconds = engine.step()
    assert sorted(names) == ["next", "plain"] and seconds < STEP_LIMIT
    assert rows == {"next": EVERY_TOKEN}
    assert outputs["next"].finish_reason == FinishReason.ERROR
    assert outputs["next"].error.code == "structured_output_busy" and outputs["next"].error.retryable
    assert outputs["plain"].finish_reason is None
    assert waiting.fill_threads == []

    abandoned.join(LONG * 2)
    later = Grammar(4)
    engine.add("later", later)
    names, rows, outputs, _ = engine.step()
    assert sorted(names) == ["later", "plain"] and rows == {"later": later.row}
    assert outputs["later"].finish_reason is None and outputs["later"].error is None
