"""Engine requests in vLLM's wire encoding, the fixtures of the hand-off gate's tests.

To write the fixtures again:

    PYTHONPATH=/opt/tinfoil python3 handoff_requests.py <directory>
"""

import sys
from pathlib import Path

import torch
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import RequestOutputKind, SamplingParams, StructuredOutputsParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.serial_utils import MsgpackEncoder

COLOR = {"type": "string", "pattern": "^[a-z]{3,8}$"}
SCHEMA = {"type": "object", "properties": {"color": COLOR}, "required": ["color"]}
PATCHES, CHANNELS, SIDE = 2, 3, 8
PLACEHOLDER_MASK = [True, False, True, True, True, False, True, True]
BACKEND = "xgrammar"


def request(**changes) -> EngineCoreRequest:
    fields = dict(
        request_id="chatcmpl-0123456789abcdef-01234567",
        prompt_token_ids=list(range(1, 13)),
        mm_features=None,
        sampling_params=SamplingParams(temperature=0.0, max_tokens=24, output_kind=RequestOutputKind.DELTA),
        pooling_params=None,
        arrival_time=1.5,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        external_req_id="chatcmpl-0123456789abcdef",
    )
    fields.update(changes)
    return EngineCoreRequest(**fields)


def image_feature() -> MultiModalFeatureSpec:
    pixels = torch.arange(PATCHES * CHANNELS * SIDE * SIDE, dtype=torch.float32).reshape(PATCHES, CHANNELS, SIDE, SIDE)
    whole = [[slice(0, PATCHES)]]
    item = MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=(pixels / pixels.numel()).to(torch.bfloat16), field=MultiModalFlatField(slices=whole, dim=0)
            ),
            "pixel_attention_mask": MultiModalFieldElem(
                data=torch.ones(PATCHES, SIDE, SIDE, dtype=torch.int64), field=MultiModalFlatField(slices=whole, dim=0)
            ),
            "num_patches": MultiModalFieldElem(data=torch.tensor(PATCHES), field=MultiModalBatchedField()),
            "image_sizes": MultiModalFieldElem(
                data=torch.tensor([SIDE, SIDE]), field=MultiModalSharedField(batch_size=1)
            ),
        }
    )
    position = PlaceholderRange(offset=2, length=len(PLACEHOLDER_MASK), is_embed=torch.tensor(PLACEHOLDER_MASK))
    return MultiModalFeatureSpec(
        data=item, modality="image", identifier="worker-chosen", mm_hash="worker-chosen", mm_position=position
    )


def requests() -> dict[str, EngineCoreRequest]:
    constraint = StructuredOutputsParams(json=SCHEMA)
    # vLLM's request validation records the backend it resolved.
    constraint._backend = BACKEND
    constraint._backend_was_auto = True
    constrained = SamplingParams(
        temperature=0.0,
        max_tokens=24,
        logprobs=3,
        stop=["a", "b"],
        seed=7,
        logit_bias={5: 1.5},
        allowed_token_ids=[1, 2, 3],
        structured_outputs=constraint,
    )
    return {
        "text": request(),
        "long": request(prompt_token_ids=list(range(1, 301))),
        "schema": request(sampling_params=constrained),
        "image": request(mm_features=[image_feature()]),
        "pooling": request(sampling_params=None, pooling_params=PoolingParams(task="classify")),
    }


def encoded() -> dict[str, str]:
    """Each request as the text of its fixture file."""
    encoder = MsgpackEncoder()
    return {
        name: "".join(bytes(part).hex() + "\n" for part in encoder.encode(_with_packed_prompt(built)))
        for name, built in requests().items()
    }


if __name__ == "__main__":
    for name, text in encoded().items():
        Path(sys.argv[1], f"{name}.hex").write_text(text)
