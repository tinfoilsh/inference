"""Check that decoded audio is refused when its samples are not finite or lie far beyond full scale."""

import importlib.util
import io
import math
import struct

import numpy as np
import pytest
from vllm.multimodal.media.audio import MAX_SAMPLE_MAGNITUDE, AudioMediaIO, load_audio, validate_decoded_audio

RATE = 16000
SECOND = RATE
FLOAT_FORMAT = 3
LARGEST = float(np.finfo(np.float32).max)
BACKENDS = [None] + [name for name, module in (("soundfile", "soundfile"), ("pyav", "av")) if importlib.util.find_spec(module)]


def recording(samples) -> bytes:
    """A WAV file of 32-bit floating-point samples, which holds any number."""
    data = struct.pack(f"<{len(samples)}f", *samples)
    form = struct.pack("<IHHIIHH", 16, FLOAT_FORMAT, 1, RATE, RATE * 4, 4, 32)
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + form + b"data" + struct.pack("<I", len(data)) + data


TONE = [0.5 * math.sin(index / 20) for index in range(SECOND)]
TAKEN = {
    "a tone": TONE,
    "silence": [0.0] * SECOND,
    "a tone at full scale": [2 * sample for sample in TONE],
    "a tone over full scale": [5 * sample for sample in TONE],
    "samples left as 16-bit integers": [MAX_SAMPLE_MAGNITUDE * 2 * sample for sample in TONE],
}
REFUSED = {
    "every sample far beyond full scale": [1e30] * SECOND,
    "every sample the largest number": [LARGEST] * SECOND,
    "the largest number with either sign": [LARGEST if index % 2 else -LARGEST for index in range(SECOND)],
    "silence with one sample far beyond full scale": [0.0] * (SECOND - 1) + [LARGEST],
    "silence with one sample just beyond the bound": [0.0] * (SECOND - 1) + [-2 * MAX_SAMPLE_MAGNITUDE],
    "samples that are no number": [float("nan")] * SECOND,
    "silence with one sample that is no number": [0.0] * (SECOND - 1) + [float("nan")],
    "samples without end": [float("inf")] * SECOND,
    "samples without end below": [float("-inf")] * SECOND,
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", TAKEN)
def test_audio_is_taken(backend, name):
    samples, rate = load_audio(io.BytesIO(recording(TAKEN[name])), sr=None, backend=backend)
    assert rate == RATE and len(samples) == SECOND
    np.testing.assert_allclose(samples, np.asarray(TAKEN[name], dtype=np.float32), rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", REFUSED)
def test_what_is_not_audio_is_refused(backend, name):
    with pytest.raises(ValueError, match="Invalid audio"):
        load_audio(io.BytesIO(recording(REFUSED[name])), sr=None, backend=backend)


def test_a_chat_message_and_an_upload_load_audio_the_same_way():
    from vllm.entrypoints.speech_to_text.base import serving

    # The reader of audio in a chat message, and the function an upload to transcribe is decoded with.
    with pytest.raises(ValueError, match="Invalid audio"):
        AudioMediaIO().load_bytes(recording(REFUSED["every sample far beyond full scale"]))
    samples, rate = AudioMediaIO().load_bytes(recording(TONE))
    assert rate == RATE and len(samples) == SECOND
    assert serving.load_audio is load_audio


def test_the_bound_is_part_of_what_is_taken():
    validate_decoded_audio(np.array([MAX_SAMPLE_MAGNITUDE, -MAX_SAMPLE_MAGNITUDE], dtype=np.float32))
    validate_decoded_audio(np.array([], dtype=np.float32))
    over = np.nextafter(np.float32(MAX_SAMPLE_MAGNITUDE), np.float32(np.inf))
    for samples in ([over], [-over], [0.0, float("nan")]):
        with pytest.raises(ValueError, match="Invalid audio"):
            validate_decoded_audio(np.array(samples, dtype=np.float32))
