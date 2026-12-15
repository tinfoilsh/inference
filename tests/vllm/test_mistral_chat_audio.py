"""Check that Voxtral is given a chat request's audio as the mono samples vLLM decoded, whatever its channels and format."""

import asyncio
import base64
import io
import math
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.renderers.mistral import MistralRenderer
from vllm.renderers.params import ChatParams
from vllm.tokenizers import cached_tokenizer_from_config

# The served model's settings and tokenizer, which the image build adds beside the tests.
MODEL = Path(__file__).parent / "voxtral_small"
# A rate the model does not take, so that the audio is resampled.
RATE = 48000
SHORT_SECONDS, SHORTER_SECONDS = 3, 2
# Longer than the 30 seconds the model hears at a time, so the clip takes twice the tokens of a short one.
LONG_SECONDS = 35
# How much a codec may add to a recording, by padding it to whole frames.
CODEC_PADDING = RATE // 10
# The pitch and amplitude of the tone in each channel.
TONES = ((440, 0.4), (660, 0.3))
MONO, STEREO = 1, 2
QUESTION = "What do you hear?"
RENDERINGS = ["sync", "async"]


@pytest.fixture(scope="module")
def renderer() -> MistralRenderer:
    patch = pytest.MonkeyPatch()
    patch.setenv("HF_HUB_OFFLINE", "1")
    try:
        model_config = ModelConfig(
            model=str(MODEL), tokenizer_mode="mistral", config_format="mistral", dtype="float32", seed=0
        )
        config = VllmConfig(model_config=model_config, device_config=DeviceConfig(device="cpu"))
        return MistralRenderer(config, cached_tokenizer_from_config(model_config))
    finally:
        patch.undo()


def channels(seconds: int, count: int) -> np.ndarray:
    """A tone in each channel, one row per channel."""
    time = np.arange(RATE * seconds) / RATE
    tones = [amplitude * np.sin(2 * math.pi * pitch * time) for pitch, amplitude in TONES[:count]]
    return np.stack(tones).astype(np.float32)


def mono_mix(samples: np.ndarray) -> np.ndarray:
    return samples.mean(axis=0, keepdims=True)


def written(samples: np.ndarray, kind: str, subtype: str | None = None) -> bytes:
    """A file libsndfile writes."""
    file = io.BytesIO()
    soundfile.write(file, samples.T, RATE, format=kind, subtype=subtype)
    return file.getvalue()


def encoded(samples: np.ndarray, container: str, codec: str) -> bytes:
    """A file FFmpeg writes, in a container libsndfile does not read."""
    layout = "stereo" if len(samples) == STEREO else "mono"
    file = io.BytesIO()
    with av.open(file, "w", format=container) as output:
        stream = output.add_stream(codec, rate=RATE, layout=layout)
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples), format="fltp", layout=layout)
        frame.sample_rate = RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            output.mux(packet)
    return file.getvalue()


def lossless(samples: np.ndarray) -> bytes:
    return written(samples, "WAV", "FLOAT")


def input_audio(sound: bytes, kind: str = "wav") -> dict:
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(sound).decode(), "format": kind}}


def audio_url(sound: bytes) -> dict:
    return {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{base64.b64encode(sound).decode()}"}}


def question(*parts: dict) -> list[dict]:
    return [{"role": "user", "content": [*parts, {"type": "text", "text": QUESTION}]}]


def rendered(renderer: MistralRenderer, messages: list[dict], rendering: str) -> dict:
    if rendering == "async":
        _, prompt = asyncio.run(renderer.render_messages_async(messages, ChatParams()))
    else:
        _, prompt = renderer.render_messages(messages, ChatParams())
    return prompt


def own_tokens(renderer: MistralRenderer, messages: list[dict]) -> list[int]:
    """The prompt mistral-common makes of the messages when it decodes each file itself."""
    return renderer.get_tokenizer().apply_chat_template(messages)


def heard(prompt: dict) -> list[np.ndarray]:
    audios = prompt["multi_modal_data"]["audio"]
    assert all(rate == RATE for _, rate in audios)
    return [samples for samples, _ in audios]


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_stereo_audio_is_heard_as_its_mono_mix(renderer, rendering):
    stereo = channels(SHORT_SECONDS, STEREO)
    prompt = rendered(renderer, question(input_audio(lossless(stereo))), rendering)
    mono = rendered(renderer, question(input_audio(lossless(mono_mix(stereo)))), rendering)
    assert prompt["prompt_token_ids"] == mono["prompt_token_ids"]
    (samples,), (mixed,) = heard(prompt), heard(mono)
    assert samples.ndim == 1
    np.testing.assert_array_equal(samples, mixed)


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_a_mono_file_makes_the_prompt_mistral_common_makes_of_it(renderer, rendering):
    messages = question(input_audio(written(channels(SHORT_SECONDS, MONO), "WAV", "PCM_16")))
    assert rendered(renderer, messages, rendering)["prompt_token_ids"] == own_tokens(renderer, messages)


@pytest.mark.parametrize("rendering", RENDERINGS)
@pytest.mark.parametrize(
    "kind, encode",
    [
        ("mp3", lambda samples: written(samples, "MP3")),
        ("m4a", lambda samples: encoded(samples, "ipod", "aac")),
        ("webm", lambda samples: encoded(samples, "webm", "libopus")),
    ],
)
def test_compressed_stereo_audio_is_heard_as_its_mono_mix(renderer, rendering, kind, encode):
    stereo = channels(SHORT_SECONDS, STEREO)
    prompt = rendered(renderer, question(input_audio(encode(stereo), kind)), rendering)
    mono = rendered(renderer, question(input_audio(lossless(mono_mix(stereo)))), rendering)
    assert prompt["prompt_token_ids"] == mono["prompt_token_ids"]
    (samples,) = heard(prompt)
    assert samples.ndim == 1 and abs(len(samples) - stereo.shape[1]) < CODEC_PADDING


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_each_audio_part_is_given_the_audio_decoded_from_it(renderer, rendering):
    clips = [
        channels(SHORT_SECONDS, STEREO),
        channels(SHORTER_SECONDS, STEREO),
        mono_mix(channels(LONG_SECONDS, STEREO)),
    ]

    def conversation(first: bytes, second: bytes, third: bytes) -> list[dict]:
        return [
            {"role": "user", "content": [{"type": "text", "text": QUESTION}, input_audio(first)]},
            {"role": "assistant", "content": "A tone."},
            {"role": "user", "content": [input_audio(second), {"type": "text", "text": QUESTION}, audio_url(third)]},
        ]

    prompt = rendered(renderer, conversation(*map(lossless, clips)), rendering)
    mixed = conversation(*(lossless(mono_mix(clip)) for clip in clips))
    assert prompt["prompt_token_ids"] == own_tokens(renderer, mixed)
    for samples, clip in zip(heard(prompt), clips, strict=True):
        np.testing.assert_array_equal(samples, mono_mix(clip)[0])
