"""Nemotron 3 Diarization fed chunk by chunk through its streaming forward."""

import numpy as np
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

SAMPLE_RATE = 16000
FRAME_SECONDS = 0.01
# The streaming modes of the processor, by the latency a client names.
MODES = {"0.32s": "ultra_low_latency", "0.64s": "very_low_latency", "1.04s": "low_latency"}
DEFAULT_LATENCY = "0.32s"
WARM_UP_STEPS = 3
# Largest difference accepted between this file's features and the processor's.
FEATURE_TOLERANCE = 1e-3


class Sizes:
    """The chunk sizes of one streaming mode, as the processor derives them."""

    def __init__(self, processor, mode):
        extractor = processor.feature_extractor
        chunk, self.lookahead = processor.streaming_modes[mode]
        self.mode = mode
        self.hop, self.half_window = extractor.hop_length, extractor.n_fft // 2
        # Output frames of 10 ms per step.
        self.step_frames = chunk * processor.subsampling_factor
        frames = (chunk + self.lookahead) * processor.subsampling_factor
        self.first_samples = (frames - 1) * extractor.hop_length + extractor.win_length // 2
        self.chunk_samples = frames * extractor.hop_length + extractor.win_length
        self.step_seconds = self.step_frames * FRAME_SECONDS
        self.latency_seconds = frames * FRAME_SECONDS

    def chunk_start(self, step):
        """First sample of the chunk of a step."""
        return 0 if step == 0 else step * self.step_frames * self.hop - self.half_window

    def chunk_end(self, step):
        """Samples that must have arrived before a step can run."""
        return self.first_samples if step == 0 else self.chunk_start(step) + self.chunk_samples


class Engine:
    def __init__(self, directory, device, dtype):
        self.device, self.dtype = device, dtype
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForAudioFrameClassification.from_pretrained(directory, dtype=dtype, local_files_only=True)
        self.model = self.model.eval().to(device)
        self.speakers = self.model.config.head_config.num_speakers
        self.sizes = {latency: Sizes(self.processor, mode) for latency, mode in MODES.items()}

    def features(self, chunk, sizes, first, last):
        """Log-mel features of one chunk in 32-bit floats, computed on the model's device.

        The computation is the processor's streaming call: pre-emphasis per
        chunk, the extractor's own transform and filters, no normalization.
        """
        extractor = self.processor.feature_extractor
        wave = torch.from_numpy(chunk).to(self.device, dtype=torch.float32)[None]
        length = wave.shape[1]
        wave = torch.cat([wave[:, :1], wave[:, 1:] - extractor.preemphasis * wave[:, :-1]], dim=1)
        if last and not first:
            padding = extractor.n_fft // 2 - extractor.hop_length
            wave = torch.nn.functional.pad(wave, (0, padding))
            length += padding
        mel = extractor._torch_extract_fbank_features(wave, self.device, center=first)
        frames = length // extractor.hop_length if first else (length - extractor.n_fft) // extractor.hop_length + 1
        mel = mel[:, :frames]
        inputs = {"input_features": mel, "attention_mask": torch.ones(mel.shape[:2], dtype=torch.bool, device=self.device)}
        if not last:
            inputs["num_lookahead_frames"] = sizes.lookahead
        return inputs

    @torch.inference_mode()
    def step(self, chunk, cache, sizes, first, last=False):
        """Run one step of a session: (probabilities [frames, speakers], cache)."""
        inputs = self.features(chunk, sizes, first, last)
        inputs["input_features"] = inputs["input_features"].to(self.dtype)
        outputs = self.model(**inputs, speaker_cache=cache)
        return outputs.logits[0].float().sigmoid().cpu().numpy(), outputs.speaker_cache

    def check_features(self):
        """Raise unless features() matches the processor on a first, a middle and a last chunk."""
        audio = np.random.default_rng(0).standard_normal(SAMPLE_RATE * 2).astype(np.float32) * 0.1
        for sizes in self.sizes.values():
            self.processor.set_streaming_mode(sizes.mode)
            for step, last in ((0, False), (1, False), (2, True)):
                chunk = audio[sizes.chunk_start(step):sizes.chunk_end(step) - (1000 if last else 0)]
                mine = self.features(chunk, sizes, step == 0, last)
                theirs = self.processor([chunk], sampling_rate=SAMPLE_RATE, is_streaming=True, is_first_audio_chunk=step == 0,
                                        is_last_audio_chunk=last, return_tensors="pt")
                ours = mine["input_features"].cpu()
                if ours.shape != theirs["input_features"].shape or mine.get("num_lookahead_frames") != theirs.get("num_lookahead_frames"):
                    raise RuntimeError(f"{sizes.mode}: the features have another shape than the processor's")
                difference = float((ours - theirs["input_features"]).abs().max())
                if difference > FEATURE_TOLERANCE:
                    raise RuntimeError(f"{sizes.mode}: the features differ from the processor's by {difference:.2e}")

    def warm_up(self):
        """Run the first steps of every latency, which take seconds in a new process."""
        for sizes in self.sizes.values():
            cache = None
            for step in range(WARM_UP_STEPS):
                silence = np.zeros(sizes.chunk_end(step) - sizes.chunk_start(step), dtype=np.float32)
                _, cache = self.step(silence, cache, sizes, first=step == 0)
