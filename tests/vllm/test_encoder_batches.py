"""Check that media items are encoded in a batch per request, and across requests only for a listed class."""

import pytest
import torch
from vllm.multimodal import utils as batching
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.worker.cpu import encoder_cache as cpu_cache
from vllm.v1.worker.cpu import encoder_runner as cpu_runner
from vllm.v1.worker.gpu.mm import encoder_cache as gpu_cache
from vllm.v1.worker.gpu.mm import encoder_runner as gpu_runner

HIDDEN_SIZE = 8
EMBEDDINGS = 2  # of a picture, and of each crop of a picture made of crops
PATCHES, PATCH = 4, 3


class Encoder:
    """Stands in for two kinds of model: one takes a picture as patches, the other all crops in one tensor."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def embed_multimodal(self, pixel_values, pixel_position_ids=None, num_patches=None) -> list[torch.Tensor]:
        if num_patches is not None:
            self.calls.append(len(num_patches))
            features = pixel_values.float().mean(dim=1, keepdim=True).expand(-1, HIDDEN_SIZE)
            return [crops.repeat_interleave(EMBEDDINGS, dim=0) for crops in features.split(num_patches.tolist())]
        self.calls.append(len(pixel_values))
        return [torch.full((EMBEDDINGS, HIDDEN_SIZE), float(picture.float().sum())) for picture in pixel_values]


def feature(name: str, item: MultiModalKwargsItem, embeddings: int, kind: str = "image") -> MultiModalFeatureSpec:
    placeholder = PlaceholderRange(offset=0, length=embeddings)
    return MultiModalFeatureSpec(data=item, modality=kind, identifier=name, mm_hash=name, mm_position=placeholder)


def picture(name: str, value: int, patches: int = PATCHES, element=torch.uint8, **more) -> MultiModalFeatureSpec:
    """A picture as the gemma4 class takes one: batched fields only."""
    fields = {
        "pixel_values": torch.full((patches, PATCH), value, dtype=element),
        "pixel_position_ids": torch.zeros((patches, 2), dtype=torch.int64),
    }
    item = {key: MultiModalFieldElem(data=data, field=MultiModalBatchedField()) for key, data in fields.items()}
    return feature(name, MultiModalKwargsItem(item), EMBEDDINGS, **more)


def cropped(name: str, values: list[int], stated: int | None = None) -> MultiModalFeatureSpec:
    """A picture made of crops, one per value, as the idefics3 class takes one."""
    count = len(values) if stated is None else stated
    crops = torch.tensor(values, dtype=torch.float32)[:, None].expand(-1, PATCH).contiguous()
    item = {
        "pixel_values": MultiModalFieldElem(data=crops, field=MultiModalFlatField(slices=[slice(0, len(values))])),
        "num_patches": MultiModalFieldElem(data=torch.tensor(count), field=MultiModalBatchedField(keep_on_cpu=True)),
    }
    return feature(name, MultiModalKwargsItem(item), count * EMBEDDINGS)


@pytest.fixture(params=("gpu", "cpu"))
def runner_with(request, monkeypatch):
    """Builds the GPU or the CPU encoder runner; `listed` is the kinds of media whose batches requests share."""
    # The image is built and tested on a machine without an accelerator.
    monkeypatch.setattr(gpu_runner, "PIN_MEMORY", False)
    runners, caches = (gpu_runner, gpu_cache) if request.param == "gpu" else (cpu_runner, cpu_cache)

    def build(listed: tuple[str, ...] = (), encoder: Encoder | None = None, **requests: list[MultiModalFeatureSpec]):
        encoder = encoder or Encoder()
        monkeypatch.setattr(batching, "SHARED_BATCHES", {type(encoder).__name__: listed} if listed else {})
        cache = caches.EncoderCache()
        for name, features in requests.items():
            cache.add_request(name, features)
        runner = runners.EncoderRunner(
            model=encoder,
            max_num_tokens=64,
            hidden_size=HIDDEN_SIZE,
            encoder_cache=cache,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        return runner, encoder

    return build


def encode(runner, **scheduled: int) -> dict[str, torch.Tensor]:
    """Encode the first inputs of each named request in one step and return the outputs by input."""
    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({name: list(range(count)) for name, count in scheduled.items()})
    return dict(zip(mm_hashes, runner.execute_mm_encoder(mm_kwargs)))


def sums(outputs: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(output[0, 0]) for name, output in outputs.items()}


def requests() -> dict[str, list[MultiModalFeatureSpec]]:
    return {"first": [picture("a", 1), picture("b", 2)], "second": [picture("c", 3)], "third": [picture("d", 4)]}


def test_a_request_is_a_batch(runner_with):
    runner, encoder = runner_with(**requests())
    outputs = encode(runner, first=2, second=1, third=1)
    assert encoder.calls == [2, 1, 1]
    assert sums(outputs) == {"a": 12.0, "b": 24.0, "c": 36.0, "d": 48.0}


def test_inputs_listed_by_another_caller_are_batched_by_request_too(runner_with):
    """The encoder-decoder state lists the inputs of a step itself."""
    pictures = requests()
    runner, encoder = runner_with(**pictures)
    listed = [("image", feature.data) for features in pictures.values() for feature in features]
    assert len(runner.execute_mm_encoder(listed)) == 4 and encoder.calls == [2, 1, 1]


def test_a_listed_class_shares_a_batch_across_requests(runner_with):
    runner, encoder = runner_with(("image",), **requests())
    outputs = encode(runner, first=2, second=1, third=1)
    assert encoder.calls == [4]
    assert sums(outputs) == {"a": 12.0, "b": 24.0, "c": 36.0, "d": 48.0}


def test_only_the_kind_a_class_is_listed_with_shares_a_batch(runner_with):
    sounds = {name: [picture(name, value, kind="audio")] for name, value in (("first", 1), ("second", 2))}
    runner, encoder = runner_with(("image",), **sounds)
    encode(runner, first=1, second=1)
    assert encoder.calls == [1, 1]
    runner, encoder = runner_with(("image", "audio"), **sounds)
    encode(runner, first=1, second=1)
    assert encoder.calls == [2]


def test_the_gemma4_class_is_listed_with_its_pictures_only():
    assert batching.SHARED_BATCHES == {"Gemma4ForConditionalGeneration": ("image",)}


@pytest.mark.parametrize("odd", ({"patches": PATCHES + 1}, {"element": torch.int8}))
def test_an_input_of_another_form_is_encoded_apart(runner_with, odd):
    """Another shape, or another element type, which stacking would convert."""
    pictures = {
        "first": [picture("a", 1)],
        "second": [picture("b", 2)],
        "odd": [picture("c", 3, **odd)],
        "last": [picture("d", 4)],
    }
    runner, encoder = runner_with(("image",), **pictures)
    outputs = encode(runner, first=1, second=1, odd=1, last=1)
    assert encoder.calls == [2, 1, 1]
    assert sums(outputs) == {"a": 12.0, "b": 24.0, "c": 3.0 * PATCH * odd.get("patches", PATCHES), "d": 48.0}


def test_a_request_keeps_its_own_inputs_together_whatever_their_form(runner_with):
    """The next request's input does not join them, though it has the form of the last."""
    pictures = {
        "first": [picture("a", 1), picture("b", 2, patches=PATCHES + 1)],
        "second": [picture("c", 3, patches=PATCHES + 1)],
    }
    runner, encoder = runner_with(("image",), **pictures)
    encode(runner, first=2, second=1)
    assert encoder.calls == [2, 1]


@pytest.mark.parametrize("listed", ((), ("image",)))
def test_pictures_made_of_crops_never_share_a_batch_across_requests(runner_with, listed):
    """Not for a listed class either: the crops are a flat field."""
    crops = {"first": [cropped("a", [1, 2])], "second": [cropped("b", [3])], "third": [cropped("c", [4, 5, 6])]}
    runner, encoder = runner_with(listed, **crops)
    outputs = encode(runner, first=1, second=1, third=1)
    assert encoder.calls == [1, 1, 1]
    assert {name: output[:, 0].tolist() for name, output in outputs.items()} == {
        "a": [1.0, 1.0, 2.0, 2.0],
        "b": [3.0, 3.0],
        "c": [4.0, 4.0, 5.0, 5.0, 6.0, 6.0],
    }


def uneven() -> dict[str, list[MultiModalFeatureSpec]]:
    """Three requests whose first and last state another number of crops than they carry; the sums agree."""
    return {
        "more": [cropped("a", [9], stated=3)],
        "between": [cropped("b", [1, 2])],
        "fewer": [cropped("c", [7, 7, 7], stated=1)],
    }


@pytest.mark.parametrize("listed", ((), ("image",)))
def test_an_output_is_made_of_its_own_requests_crops(runner_with, listed):
    """A request that states another number of crops than it has is refused; the one between keeps its own."""
    runner, _ = runner_with(listed, **uneven())
    with pytest.raises(RuntimeError, match="split"):
        encode(runner, more=1, between=1, fewer=1)
    assert encode(runner, between=1)["b"][:, 0].tolist() == [1.0, 1.0, 2.0, 2.0]


@pytest.mark.parametrize("listed", ((), ("image",)))
def test_a_request_the_encoder_refuses_fails_alone(monkeypatch, listed):
    """The inputs are then encoded one by one, and the request between keeps its own."""
    monkeypatch.setattr(gpu_runner, "PIN_MEMORY", False)
    monkeypatch.setattr(batching, "SHARED_BATCHES", {Encoder.__name__: listed} if listed else {})
    encoder, cache = Encoder(), gpu_cache.EncoderCache()
    for name, features in uneven().items():
        cache.add_request(name, features)
    runner = gpu_runner.EncoderRunner(
        model=encoder,
        max_num_tokens=64,
        hidden_size=HIDDEN_SIZE,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({name: [0] for name in uneven()})
    runner.encode_mm_inputs(mm_hashes, mm_kwargs)
    assert list(cache.encoder_outputs) == ["b"]
    assert cache.encoder_outputs["b"][:, 0].tolist() == [1.0, 1.0, 2.0, 2.0]


def test_inputs_of_no_request_batch_as_before(runner_with):
    """The encoder is profiled at start with a batch of stand-in inputs."""
    runner, encoder = runner_with(**requests())
    stand_ins = [("image", picture(str(index), index).data) for index in range(3)]
    assert len(runner.execute_mm_encoder(stand_ins)) == 3 and encoder.calls == [3]


def test_beside_a_requests_input_one_of_no_request_is_a_request_of_its_own(runner_with):
    pictures = requests()
    runner, encoder = runner_with(**pictures)
    listed = [("image", pictures["second"][0].data), ("image", picture("x", 5).data), ("image", picture("y", 6).data)]
    assert len(runner.execute_mm_encoder(listed)) == 3 and encoder.calls == [1, 1, 1]


def test_inputs_of_two_kinds_keep_their_requests(runner_with):
    """The runner sorts a step's inputs by kind and hands the outputs back in the order they were listed in."""
    mixed = {"first": [picture("a", 1), picture("s", 5, kind="audio")], "second": [picture("b", 2)]}
    runner, encoder = runner_with(**mixed)
    outputs = encode(runner, first=2, second=1)
    assert encoder.calls == [1, 1, 1] and list(outputs) == ["a", "s", "b"]
    assert sums(outputs) == {"a": 12.0, "s": 60.0, "b": 24.0}


def test_a_listed_class_batches_by_request_on_the_paths_that_were_not_read(monkeypatch):
    """A tower whose data is spread over devices, and one that is run through encoder CUDA graphs."""
    monkeypatch.setattr(gpu_runner, "PIN_MEMORY", False)

    class Spread(Encoder):
        use_data_parallel = True

    class Graphs:
        def is_captured(self) -> bool:
            return False

    monkeypatch.setattr(batching, "SHARED_BATCHES", {"Encoder": ("image",), "Spread": ("image",)})
    for encoder, graphs in ((Spread(), None), (Encoder(), Graphs())):
        cache = gpu_cache.EncoderCache()
        for name, features in requests().items():
            cache.add_request(name, features)
        runner = gpu_runner.EncoderRunner(
            model=encoder,
            max_num_tokens=64,
            hidden_size=HIDDEN_SIZE,
            encoder_cache=cache,
            dtype=torch.float32,
            device=torch.device("cpu"),
            cudagraph_manager=graphs,
        )
        encode(runner, first=2, second=1, third=1)
        assert encoder.calls == [2, 1, 1]
