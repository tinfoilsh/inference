"""Check that a multimodal input the encoder cannot use fails its own request."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import KVCacheConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm.multimodal import utils as batching
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.mm import encoder_runner
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.model_states.encoder_decoder import EncoderDecoderModelState

HIDDEN_SIZE = 8
PLACEHOLDER_LENGTH = 6
PROMPT_LENGTH = 10
# The tokens a Voxtral realtime session starts with.
FIRST_TURN = 39
CONTEXT_LENGTH = 64
BLOCK_SIZE = 16
KV_BLOCKS = 32
# What the stand-in encoder does with an input, by the value it carries.
ENCODE, RAISE, TOO_FEW, TOO_MANY = 0, 1, 2, 3


@pytest.fixture(autouse=True)
def unpinned_memory(monkeypatch):
    """The image is built and tested on a machine without an accelerator."""
    monkeypatch.setattr(encoder_runner, "PIN_MEMORY", False)


@pytest.fixture(autouse=True)
def shared_batches(monkeypatch):
    """Lists the stand-in encoder for batches that requests share."""
    monkeypatch.setattr(batching, "SHARED_BATCHES", {Encoder.__name__: ("image", "audio")})


class Encoder:
    """Stands in for a model: one embedding per placeholder position."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def embed_multimodal(self, behavior: torch.Tensor) -> list[torch.Tensor]:
        self.batches.append(len(behavior))
        if (behavior == RAISE).any():
            raise RuntimeError("the encoder cannot process this input")
        lengths = {TOO_FEW: PLACEHOLDER_LENGTH - 1, TOO_MANY: PLACEHOLDER_LENGTH + 1}
        rows = [lengths.get(value, PLACEHOLDER_LENGTH) for value in behavior.tolist()]
        return [torch.full((count, HIDDEN_SIZE), float(index + 1)) for index, count in enumerate(rows)]


def feature(name: str, behavior: int, **position) -> MultiModalFeatureSpec:
    item = MultiModalKwargsItem(
        {"behavior": MultiModalFieldElem(data=torch.tensor(behavior), field=MultiModalBatchedField())}
    )
    placeholder = PlaceholderRange(offset=2, length=PLACEHOLDER_LENGTH, **position)
    return MultiModalFeatureSpec(data=item, modality="image", identifier=name, mm_hash=name, mm_position=placeholder)


def runner_with(**requests: MultiModalFeatureSpec) -> tuple[EncoderRunner, Encoder]:
    encoder, cache = Encoder(), EncoderCache()
    for name, mm_feature in requests.items():
        cache.add_request(name, [mm_feature])
    runner = EncoderRunner(
        model=encoder,
        max_num_tokens=64,
        hidden_size=HIDDEN_SIZE,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    return runner, encoder


def encode_inputs(runner: EncoderRunner, names: list[str]) -> None:
    """Encode the one input of each named request, as the model state does."""
    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({name: [0] for name in names})
    if mm_kwargs:
        runner.encode_mm_inputs(mm_hashes, mm_kwargs)


def step(runner: EncoderRunner, names: list[str], encode: bool = True) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Run the encoder half of one step with every named request's whole prompt scheduled."""
    if encode:
        encode_inputs(runner, names)
    count = len(names)
    return runner.gather_mm_embeddings(
        req_ids=names,
        total_num_scheduled_tokens=count * PROMPT_LENGTH,
        num_scheduled_tokens=np.full(count, PROMPT_LENGTH),
        query_start_loc=np.arange(count) * PROMPT_LENGTH,
        prefill_lens=np.full(count, PROMPT_LENGTH),
        num_computed_tokens=np.zeros(count, dtype=np.int64),
    )


def marked(is_mm_embed: torch.Tensor, index: int) -> int:
    """How many of a request's prompt positions take an encoder output."""
    return int(is_mm_embed[index * PROMPT_LENGTH : (index + 1) * PROMPT_LENGTH].sum())


def test_inputs_the_encoder_can_use_are_merged():
    runner, encoder = runner_with(first=feature("a", ENCODE), second=feature("b", ENCODE))
    embeds, is_mm_embed = step(runner, ["first", "second"])
    assert [len(item) for item in embeds] == [PLACEHOLDER_LENGTH, PLACEHOLDER_LENGTH]
    assert [marked(is_mm_embed, index) for index in range(2)] == [PLACEHOLDER_LENGTH, PLACEHOLDER_LENGTH]
    assert runner.take_failed_req_ids() is None
    assert encoder.batches == [2]


@pytest.mark.parametrize("behavior", (RAISE, TOO_FEW))
def test_an_input_the_encoder_cannot_use_fails_its_own_request(behavior):
    runner, encoder = runner_with(first=feature("a", ENCODE), broken=feature("b", behavior), last=feature("c", ENCODE))
    names = ["first", "broken", "last"]
    embeds, is_mm_embed = step(runner, names)
    # The other requests get their embeddings; the broken one keeps its tokens.
    assert [len(item) for item in embeds] == [PLACEHOLDER_LENGTH, PLACEHOLDER_LENGTH]
    assert [marked(is_mm_embed, index) for index in range(3)] == [PLACEHOLDER_LENGTH, 0, PLACEHOLDER_LENGTH]
    assert runner.take_failed_req_ids() == {"broken"}
    # It is reported once, and stays out of the steps it is still part of.
    embeds, is_mm_embed = step(runner, names, encode=False)
    assert marked(is_mm_embed, 1) == 0 and len(embeds) == 2
    assert runner.take_failed_req_ids() is None
    # After a failure every input was tried on its own.
    assert encoder.batches == ([3, 1, 1, 1] if behavior == RAISE else [3])


def test_a_failed_request_is_forgotten_once_it_is_removed():
    runner, _ = runner_with(broken=feature("b", RAISE), other=feature("a", ENCODE))
    step(runner, ["broken", "other"])
    assert runner.unusable_req_ids == {"broken"}
    runner.encoder_cache.remove_request("broken")
    step(runner, ["other"], encode=False)
    assert not runner.unusable_req_ids


def test_a_mask_that_does_not_fit_its_placeholder_fails_the_request():
    short = torch.ones(PLACEHOLDER_LENGTH - 2, dtype=torch.bool)
    runner, _ = runner_with(broken=feature("b", ENCODE, is_embed=short), other=feature("a", ENCODE))
    embeds, is_mm_embed = step(runner, ["broken", "other"])
    assert [marked(is_mm_embed, index) for index in range(2)] == [0, PLACEHOLDER_LENGTH]
    assert runner.take_failed_req_ids() == {"broken"}


def test_an_input_without_an_encoder_output_fails_the_request():
    runner, _ = runner_with(missing=feature("b", ENCODE), other=feature("a", ENCODE))
    encode_inputs(runner, ["other"])
    embeds, is_mm_embed = step(runner, ["missing", "other"], encode=False)
    assert [marked(is_mm_embed, index) for index in range(2)] == [0, PLACEHOLDER_LENGTH]
    assert runner.take_failed_req_ids() == {"missing"}


def test_a_placeholder_part_without_embeddings_needs_no_encoder_output():
    """An input is encoded only once a step reaches a placeholder position that takes an embedding."""
    lead = 2
    mask = torch.tensor([False] * lead + [True] * (PLACEHOLDER_LENGTH - lead))
    runner, encoder = runner_with(only=feature("a", ENCODE, is_embed=mask))
    # The step ends inside the placeholder, before its first embedding.
    scheduled = 2 + lead
    embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["only"],
        total_num_scheduled_tokens=scheduled,
        num_scheduled_tokens=np.array([scheduled]),
        query_start_loc=np.array([0]),
        prefill_lens=np.array([PROMPT_LENGTH]),
        num_computed_tokens=np.array([0]),
    )
    assert not embeds and not is_mm_embed.any()
    assert runner.take_failed_req_ids() is None and not encoder.batches


def scheduler(model_directory) -> Scheduler:
    """A scheduler for a model that exists only as a configuration."""
    configuration = {
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "n_embd": HIDDEN_SIZE,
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
    group = KVCacheGroup({"layer": attention}, FullAttentionManager.config(), attention.block_size, attention.dcp_sharded)
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=KVCacheConfig(num_blocks=KV_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[group]),
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )


def test_the_scheduler_finishes_a_failed_request_and_no_other(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = scheduler(tmp_path)
    for name in ("first", "broken"):
        engine.add_request(Request(name, [3, 4, 5], SamplingParams(max_tokens=4), None))
    scheduled = engine.schedule()
    names = list(scheduled.num_scheduled_tokens)
    assert sorted(names) == ["broken", "first"]
    # The runner sampled for both, on a stand-in for what could not be encoded.
    ran = ModelRunnerOutput(req_ids=names, sampled_token_ids=[[7] for _ in names], failed_encoder_req_ids={"broken"})
    (outputs,) = engine.update_from_output(scheduled, ran).values()
    by_name = {output.request_id: output for output in outputs.outputs}
    assert by_name["broken"].finish_reason == FinishReason.ERROR
    assert not by_name["broken"].new_token_ids
    assert by_name["first"].new_token_ids == [7] and by_name["first"].finish_reason is None
    # The failed request is gone; the other one is scheduled again.
    assert list(engine.schedule().num_scheduled_tokens) == ["first"]


def test_a_runner_output_names_no_failed_request_by_default():
    assert ModelRunnerOutput(req_ids=[]).failed_encoder_req_ids is None


def with_decoder(**requests: list[MultiModalFeatureSpec]) -> EncoderDecoderModelState:
    """The encoding part of an encoder-decoder model's state; a clip gives PLACEHOLDER_LENGTH encoder states."""
    runner, _ = runner_with()
    for name, mm_features in requests.items():
        runner.encoder_cache.add_request(name, mm_features)
    state = EncoderDecoderModelState.__new__(EncoderDecoderModelState)
    state.encoder_runner, state.encoder_cache, state.device = runner, runner.encoder_cache, torch.device("cpu")
    state.max_encoder_len = PLACEHOLDER_LENGTH
    state.encoder_state_shape = (HIDDEN_SIZE,)
    state.supports_mm_inputs = True
    return state


def clip(name: str, behavior: int = ENCODE, length: int = PLACEHOLDER_LENGTH, **position) -> MultiModalFeatureSpec:
    """A recording for the encoder, whose placeholder is not in the prompt."""
    item = MultiModalKwargsItem(
        {"behavior": MultiModalFieldElem(data=torch.tensor(behavior), field=MultiModalBatchedField())}
    )
    placeholder = PlaceholderRange(offset=0, length=length, **position)
    return MultiModalFeatureSpec(data=item, modality="audio", identifier=name, mm_hash=name, mm_position=placeholder)


def handed_to_the_decoder(state: EncoderDecoderModelState, names: list[str], computed: int = 0) -> list[torch.Tensor]:
    """Run the encoder half of one step for the named requests, after `computed` tokens of each prompt."""
    count = len(names)
    batch = SimpleNamespace(
        req_ids=names,
        query_start_loc_np=np.arange(count + 1) * PROMPT_LENGTH,
        seq_lens_cpu_upper_bound=torch.full((count,), computed + PROMPT_LENGTH),
    )
    scheduled = {} if computed else {name: list(range(len(state.encoder_cache.mm_features[name]))) for name in names}
    state.prepare_inputs_embeds(scheduled, batch, None)
    return state.prepare_inputs(batch, None)["encoder_outputs"]


def test_encoder_states_as_many_as_their_placeholders_take_are_handed_on_as_they_are():
    state = with_decoder(first=[clip("a")], second=[clip("b")])
    first, second = handed_to_the_decoder(state, ["first", "second"])
    assert first.shape == second.shape == (PLACEHOLDER_LENGTH, HIDDEN_SIZE)
    assert first.eq(1).all() and second.eq(2).all()
    assert state.take_failed_encoder_req_ids() is None
    # A later step of the same requests writes no states.
    assert handed_to_the_decoder(state, ["first", "second"], computed=PROMPT_LENGTH) == []
    assert state.take_failed_encoder_req_ids() is None


def test_encoder_states_of_another_number_than_the_placeholder_takes_fail_their_request():
    part = torch.arange(PLACEHOLDER_LENGTH) < PLACEHOLDER_LENGTH - 2
    none = torch.zeros(PLACEHOLDER_LENGTH, dtype=torch.bool)
    for name, odd, expected in (
        ("more states than the placeholder takes", [clip("b", TOO_MANY)], PLACEHOLDER_LENGTH),
        ("fewer states than the placeholder takes", [clip("b", TOO_FEW)], PLACEHOLDER_LENGTH),
        ("a placeholder shorter than a clip", [clip("b", length=PLACEHOLDER_LENGTH - 2)], PLACEHOLDER_LENGTH - 2),
        ("a mask over part of the placeholder", [clip("b", is_embed=part)], PLACEHOLDER_LENGTH - 2),
        ("a mask over none of the placeholder", [clip("b", is_embed=none)], 0),
    ):
        state = with_decoder(first=[clip("a")], odd=odd, last=[clip("c")])
        states = handed_to_the_decoder(state, ["first", "odd", "last"])
        # The others keep their own states; the stand-in for the odd one has a row for each position that takes one.
        assert [len(item) for item in states] == [
            PLACEHOLDER_LENGTH,
            *([expected] if expected else []),
            PLACEHOLDER_LENGTH,
        ], name
        assert states[0].eq(1).all() and states[-1].ne(0).all(), name
        assert expected == 0 or states[1].eq(0).all(), name
        assert state.take_failed_encoder_req_ids() == {"odd"}, name


def test_a_request_with_nothing_to_encode_goes_on_with_a_stand_in():
    # As the requests the engine warms up with: a placeholder and no data.
    empty = MultiModalFeatureSpec(None, "", "_warmup_encoder", clip("w").mm_position)
    state = with_decoder(warm=[empty], other=[empty])
    warm, other = handed_to_the_decoder(state, ["warm", "other"])
    assert warm.shape == other.shape == (PLACEHOLDER_LENGTH, HIDDEN_SIZE) and warm.eq(0).all()
    assert state.take_failed_encoder_req_ids() is None
    # Beside a request that has something, each keeps to its own places.
    state = with_decoder(warm=[empty], first=[clip("a")])
    warm, first = handed_to_the_decoder(state, ["warm", "first"])
    assert warm.eq(0).all() and first.eq(1).all() and len(warm) == len(first) == PLACEHOLDER_LENGTH
    assert state.take_failed_encoder_req_ids() is None


def test_an_input_that_is_not_scheduled_still_counts():
    # Two inputs, of which the step encodes one.
    state = with_decoder(first=[clip("a")], odd=[clip("b", length=2), clip("c", length=3)])
    batch = SimpleNamespace(
        req_ids=["first", "odd"],
        query_start_loc_np=np.arange(3) * PROMPT_LENGTH,
        seq_lens_cpu_upper_bound=torch.full((2,), PROMPT_LENGTH),
    )
    state.prepare_inputs_embeds({"first": [0], "odd": [0]}, batch, None)
    first, odd = state.prepare_inputs(batch, None)["encoder_outputs"]
    assert len(first) == PLACEHOLDER_LENGTH and first.eq(1).all()
    assert odd.shape == (5, HIDDEN_SIZE) and odd.eq(0).all()
    assert state.take_failed_encoder_req_ids() == {"odd"}


@pytest.mark.parametrize("length", (-1, PLACEHOLDER_LENGTH + 1))
def test_a_placeholder_for_states_the_model_does_not_have_takes_none(length):
    state = with_decoder(first=[clip("a")], odd=[clip("b", length=length)])
    # Known before the encoder runs, where the cache slots are counted.
    assert [state._num_encoder_states(name) for name in ("first", "odd")] == [PLACEHOLDER_LENGTH, 0]
    assert state.take_failed_encoder_req_ids() == {"odd"}
    (first,) = handed_to_the_decoder(state, ["first", "odd"])
    assert len(first) == PLACEHOLDER_LENGTH and first.eq(1).all()
    assert state.take_failed_encoder_req_ids() == {"odd"}


def test_an_input_that_is_already_embedded_is_not_an_encoder_output():
    embedded = MultiModalKwargsItem(
        {
            "embedding": MultiModalFieldElem(
                data=torch.ones(PLACEHOLDER_LENGTH, HIDDEN_SIZE), field=MultiModalBatchedField()
            )
        }
    )
    # Under the identifier of another request's recording.
    odd = MultiModalFeatureSpec(embedded, "prompt_embeds", "a", clip("a").mm_position)
    state = with_decoder(odd=[odd], first=[clip("a")])
    stand_in, first = handed_to_the_decoder(state, ["odd", "first"])
    assert stand_in.eq(0).all() and first.shape == stand_in.shape == (PLACEHOLDER_LENGTH, HIDDEN_SIZE)
    assert first.eq(1).all() and not state.encoder_cache.encoder_outputs
    assert state.take_failed_encoder_req_ids() == {"odd"}


def in_turns(**rows: int | None) -> EncoderRunner:
    """A realtime runner; a request's encoder output has the given rows, each holding its place; None is no output."""
    runner, _ = runner_with()
    runner.is_realtime = True
    for place, (name, count) in enumerate(rows.items(), start=1):
        position = PlaceholderRange(offset=0, length=PROMPT_LENGTH)
        runner.encoder_cache.add_request(name, [MultiModalFeatureSpec(None, "audio", name, position)])
        if count is not None:
            runner.encoder_cache.encoder_outputs[name] = torch.full((count, HIDDEN_SIZE), float(place))
    return runner


def handed_in_turns(
    runner: EncoderRunner, names: list[str], scheduled: int = PROMPT_LENGTH, computed: dict[str, int] | None = None
) -> list[list[float]]:
    """The first number of the row the Voxtral realtime model is handed at every position, request by request."""
    from vllm.model_executor.models.voxtral_realtime import VoxtralRealtimeGeneration

    count = len(names)
    before = np.array([(computed or {}).get(name, 0) for name in names], dtype=np.int64)
    embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=names,
        total_num_scheduled_tokens=count * scheduled,
        num_scheduled_tokens=np.full(count, scheduled),
        query_start_loc=np.arange(count) * scheduled,
        prefill_lens=before + scheduled,
        num_computed_tokens=before,
    )
    # As many rows as marked positions, which a model that merges by them needs.
    assert sum(len(rows) for rows in embeds) == int(is_mm_embed.sum())
    input_ids = torch.zeros(count * scheduled, dtype=torch.long)
    # What the model reads of itself, which it does when a step has no rows.
    audio = SimpleNamespace(block_pool_size=1, d_model=HIDDEN_SIZE)
    model = SimpleNamespace(config=SimpleNamespace(audio_config=audio), whisper_encoder=torch.zeros(()))
    inputs = VoxtralRealtimeGeneration.embed_input_ids(model, input_ids, embeds, is_multimodal=is_mm_embed)
    handed = inputs[:, 0].tolist()
    assert len(handed) == count * scheduled
    return [handed[index * scheduled : (index + 1) * scheduled] for index in range(count)]


def session(runner: EncoderRunner, name: str, place: int, turns: int, frame_rows: int = 1) -> int:
    """Add a Voxtral realtime session of `turns` turns; return how many positions come before the last turn's."""
    features = []
    for turn in range(turns):
        offset, length, rows = (0, FIRST_TURN, FIRST_TURN) if turn == 0 else (FIRST_TURN + turn - 1, 2, frame_rows)
        frame = f"{name}-{turn}"
        features.append(MultiModalFeatureSpec(None, "audio", frame, PlaceholderRange(offset=offset, length=length)))
        runner.encoder_cache.encoder_outputs[frame] = torch.full((rows, HIDDEN_SIZE), float(100 * place + turn))
    runner.encoder_cache.add_request(name, features)
    return features[-1].mm_position.offset


def test_a_model_that_takes_its_input_in_turns_is_handed_each_requests_own_rows():
    runner = in_turns(first=PROMPT_LENGTH, second=PROMPT_LENGTH)
    assert handed_in_turns(runner, ["first", "second"]) == [[1.0] * PROMPT_LENGTH, [2.0] * PROMPT_LENGTH]
    assert runner.take_failed_req_ids() is None


def test_an_encoder_output_shorter_than_a_step_takes_leaves_its_last_positions_zeros():
    # The first request's last two positions do not take rows of the second.
    runner = in_turns(first=PROMPT_LENGTH - 2, second=PROMPT_LENGTH)
    names = ["first", "second"]
    assert handed_in_turns(runner, names) == [[1.0] * (PROMPT_LENGTH - 2) + [0.0, 0.0], [2.0] * PROMPT_LENGTH]
    assert runner.take_failed_req_ids() is None


def test_a_request_set_aside_leaves_the_rows_of_the_others_in_their_places():
    runner = in_turns(first=None, second=PROMPT_LENGTH, third=PROMPT_LENGTH)
    names = ["first", "second", "third"]
    assert handed_in_turns(runner, names) == [[0.0] * PROMPT_LENGTH, [2.0] * PROMPT_LENGTH, [3.0] * PROMPT_LENGTH]
    assert runner.take_failed_req_ids() == {"first"}


def test_positions_past_a_placeholder_are_zeros_and_the_request_goes_on():
    # A step that goes on two positions after the first request's placeholder.
    longer = PROMPT_LENGTH + 2
    runner = in_turns(first=PROMPT_LENGTH, second=longer)
    whole = PlaceholderRange(offset=0, length=longer)
    runner.encoder_cache.mm_features["second"][0] = MultiModalFeatureSpec(None, "audio", "second", whole)
    first, second = handed_in_turns(runner, ["first", "second"], scheduled=longer)
    assert first == [1.0] * PROMPT_LENGTH + [0.0, 0.0]
    assert second == [2.0] * longer
    assert runner.take_failed_req_ids() is None


def test_a_step_may_take_less_than_a_whole_placeholder_of_a_model_that_takes_its_input_in_turns():
    # The output has fewer rows than its placeholder is long, and the step takes no more than there are.
    runner = in_turns(only=PROMPT_LENGTH - 2)
    assert handed_in_turns(runner, ["only"], scheduled=PROMPT_LENGTH - 2) == [[1.0] * (PROMPT_LENGTH - 2)]
    assert runner.take_failed_req_ids() is None


def test_a_session_whose_frames_are_encoded_into_fewer_rows_than_their_placeholders_is_served():
    runner = in_turns()
    assert session(runner, "session", place=1, turns=1) == 0
    assert handed_in_turns(runner, ["session"], scheduled=FIRST_TURN) == [[100.0] * FIRST_TURN]
    # From the third turn on, the placeholder of the frame before reaches the turn's position without a row for it.
    for turns in (2, 3, 4):
        runner = in_turns()
        before = session(runner, "session", place=1, turns=turns)
        assert before == FIRST_TURN + turns - 2
        handed = handed_in_turns(runner, ["session"], scheduled=1, computed={"session": before})
        assert handed == [[100.0 + turns - 1]]
        assert runner.take_failed_req_ids() is None


def test_a_session_beside_other_requests_is_handed_what_it_is_handed_alone():
    # Recordings past their placeholder, at its last position and past their rows, among two sessions.
    runner = in_turns(past=PROMPT_LENGTH, last=PROMPT_LENGTH, short=PROMPT_LENGTH - 2)
    computed = {"past": PROMPT_LENGTH + 2, "last": PROMPT_LENGTH - 1, "short": PROMPT_LENGTH - 1}
    computed["early"] = session(runner, "early", place=4, turns=3)
    computed["late"] = session(runner, "late", place=5, turns=9)
    names = ["past", "early", "short", "last", "late"]
    alone = [handed_in_turns(runner, [name], scheduled=1, computed=computed)[0] for name in names]
    assert alone == [[0.0], [402.0], [0.0], [2.0], [508.0]]
    assert handed_in_turns(runner, names, scheduled=1, computed=computed) == alone
    assert runner.take_failed_req_ids() is None


def test_rows_past_the_positions_of_a_request_are_dropped():
    # Frames encoded into as many rows as their placeholders are long: the frame before also has a row for the turn.
    runner = in_turns(other=PROMPT_LENGTH)
    computed = {"session": session(runner, "session", place=2, turns=3, frame_rows=2)}
    handed = handed_in_turns(runner, ["session", "other"], scheduled=1, computed=computed)
    assert handed == [[201.0], [1.0]]
    assert runner.take_failed_req_ids() is None
