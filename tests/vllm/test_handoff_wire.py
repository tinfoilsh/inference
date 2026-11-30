"""Check that vLLM still encodes engine requests the way the gate reads them."""

import dataclasses
from pathlib import Path

import pytest
from handoff_requests import encoded
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import RepetitionDetectionParams, SamplingParams, StructuredOutputsParams
from vllm.v1.engine import EngineCoreRequest

HERE = Path(__file__).parent
STRUCTURES = (
    EngineCoreRequest,
    SamplingParams,
    StructuredOutputsParams,
    RepetitionDetectionParams,
    PoolingParams,
    MultiModalFeatureSpec,
    PlaceholderRange,
)
# Sent as a list in field order; the others are sent as maps keyed by name.
POSITIONAL = (EngineCoreRequest, PoolingParams)


def field_names(structure) -> list[str]:
    if dataclasses.is_dataclass(structure):
        return [field.name for field in dataclasses.fields(structure)]
    return list(structure.__struct_fields__)


def known_fields() -> dict[str, list[str]]:
    lines = (HERE / "handoff_fields.txt").read_text().splitlines()
    return {words[0]: words[1:] for words in map(str.split, lines) if words and not words[0].startswith("#")}


def test_the_gate_knows_every_field():
    assert known_fields() == {structure.__name__: field_names(structure) for structure in STRUCTURES}


def test_field_names_are_sent_unchanged():
    for structure in (EngineCoreRequest, SamplingParams, PoolingParams):
        assert structure.__struct_encode_fields__ == structure.__struct_fields__


@pytest.mark.parametrize("structure", (EngineCoreRequest, SamplingParams, PoolingParams))
def test_layout(structure):
    assert structure.__struct_config__.array_like == (structure in POSITIONAL)


@pytest.mark.parametrize("name", sorted(encoded()))
def test_requests_encode_as_the_fixtures(name):
    assert encoded()[name] == (HERE / "handoff" / f"{name}.hex").read_text()


def test_the_gate_knows_the_sampler_limits():
    from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
    from vllm.v1.worker.gpu.sample import logit_bias

    lines = (HERE / "engine_limits.txt").read_text().splitlines()
    known = {words[0]: int(words[1]) for words in map(str.split, lines) if words and not words[0].startswith("#")}
    assert known == {
        "allowed_token_ids": logit_bias.MAX_NUM_ALLOWED_TOKEN_IDS,
        "logit_bias": logit_bias.MAX_NUM_LOGIT_BIAS_TOKENS,
        "stop_token_ids": logit_bias.MAX_NUM_STOP_TOKEN_IDS,
        "logprob_token_ids": MAX_LOGPROB_TOKEN_IDS,
    }


def test_a_requests_own_stop_tokens_are_among_all_its_stop_tokens():
    # The gate bounds the full list and asks that the request's own list is inside it.
    import msgspec

    for ignore_eos in (False, True):
        params = SamplingParams(stop_token_ids=[5, 6], ignore_eos=ignore_eos)
        params.update_from_generation_config({"eos_token_id": [7, 8]}, eos_token_id=7)
        assert set(params.stop_token_ids) <= params.all_stop_token_ids
        received = msgspec.msgpack.decode(msgspec.msgpack.encode(params), type=SamplingParams)
        assert received.all_stop_token_ids == params.all_stop_token_ids == {5, 6, 7, 8}


def test_a_banned_word_becomes_at_least_one_token():
    from types import SimpleNamespace

    from vllm.exceptions import VLLMValidationError

    tokenless = SimpleNamespace(encode=lambda text, add_special_tokens: [])
    with pytest.raises(VLLMValidationError):
        SamplingParams(bad_words=["word"]).update_from_tokenizer(tokenless)


def test_the_gate_knows_what_vllm_takes_for_repetition_detection():
    from vllm.exceptions import VLLMValidationError

    # minRepetitionCount in the sidecar.
    RepetitionDetectionParams(max_pattern_size=1, min_pattern_size=1, min_count=2)
    with pytest.raises(VLLMValidationError):
        RepetitionDetectionParams(max_pattern_size=1, min_pattern_size=1, min_count=1)
    with pytest.raises(VLLMValidationError):
        RepetitionDetectionParams(max_pattern_size=1, min_pattern_size=2, min_count=2)
