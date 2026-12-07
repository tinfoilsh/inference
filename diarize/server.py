"""Streaming speaker diarization with Nemotron 3 Diarization.

GET /v1/audio/diarization opens a WebSocket (query `latency`: 0.32s, 0.64s or 1.04s).
The client sends 16 kHz mono 16-bit little-endian PCM in binary messages of
whole samples, 1 MiB at most, and {"type": "end"} to have the rest of its audio
processed and the session closed. The server sends {"type": "ready"} once, then
for each step {"type": "activity", "start": seconds, "end": seconds,
"probabilities": [...]} with one row per 10 ms frame and one value in percent
per speaker, speakers in the order they were first heard, and {"type": "done"}
after the end message.

Each session has its own speaker cache. The steps of all sessions run one after
another on one thread. Nothing of a request is logged.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The directory of the packages this image adds comes before the vLLM image's.
sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from aiohttp import WSMsgType, web  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemotron import DEFAULT_LATENCY, FRAME_SECONDS, MODES, SAMPLE_RATE, Engine  # noqa: E402

TRANSFORMERS_VERSION = "5.26.0"
DIARIZATION_PATH = "/v1/audio/diarization"
MAX_MESSAGE_BYTES = 1 << 20
HEARTBEAT_SECONDS = 20
SAMPLE_BYTES = 2
PCM_SCALE = 32768.0
# Less audio than this at the end of a session is not a chunk the model can take.
MIN_LAST_SAMPLES = 400
PERCENT = 100
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

log = logging.getLogger("diarize")


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", help="directory of the model's files")
    parser.add_argument("--served-model-name", default="nemotron-3-diarization")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-sessions", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--check", action="store_true", help="check the image's packages and exit")
    return parser.parse_args()


class Server:
    def __init__(self, engine, options):
        self.engine, self.options = engine, options
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.open = self.sessions = self.steps = 0
        self.step_seconds = self.wait_seconds = 0.0

    def routes(self):
        return [web.get("/health", self.health), web.get("/v1/models", self.models), web.get("/metrics", self.metrics),
                web.get(DIARIZATION_PATH, self.diarize)]

    async def health(self, request):
        return web.json_response({"status": "ok"})

    async def models(self, request):
        return web.json_response({"object": "list", "data": [{"id": self.options.served_model_name, "object": "model"}]})

    async def metrics(self, request):
        label = f'{{model_name="{self.options.served_model_name}"}}'
        values = {"sessions_open": self.open, "sessions_total": self.sessions, "steps_total": self.steps,
                  "step_seconds_total": self.step_seconds, "step_wait_seconds_total": self.wait_seconds}
        return web.Response(text="".join(f"diarization:{name}{label} {value}\n" for name, value in values.items()))

    def run_step(self, chunk, cache, sizes, first, last):
        begun = time.perf_counter()
        probabilities, cache = self.engine.step(chunk.astype(np.float32) / PCM_SCALE, cache, sizes, first, last)
        return probabilities, cache, time.perf_counter() - begun

    async def diarize(self, request):
        latency = request.query.get("latency", DEFAULT_LATENCY)
        if latency not in self.engine.sizes:
            return web.json_response({"error": f"latency must be one of {', '.join(MODES)}"}, status=400)
        if self.open >= self.options.max_sessions:
            return web.json_response({"error": "too many sessions"}, status=503)
        # The place is taken before the handshake, during which other requests arrive.
        self.open += 1
        try:
            socket = web.WebSocketResponse(max_msg_size=MAX_MESSAGE_BYTES, heartbeat=HEARTBEAT_SECONDS)
            await socket.prepare(request)
            self.sessions += 1
            try:
                await self.session(socket, self.engine.sizes[latency])
            except (ConnectionError, asyncio.CancelledError):
                pass
            await socket.close()
            return socket
        finally:
            self.open -= 1

    async def session(self, socket, sizes):
        await socket.send_json({"type": "ready", "model": self.options.served_model_name, "sample_rate": SAMPLE_RATE,
                                "frame": FRAME_SECONDS, "speakers": self.engine.speakers,
                                "latency": sizes.latency_seconds, "step": sizes.step_seconds})
        loop = asyncio.get_running_loop()
        buffer = np.zeros(0, dtype="<i2")    # the samples from `offset` on, but for those in `arrived`
        arrived = []
        offset = received = step = frames = 0
        cache = None

        async def emit(chunk, last):
            nonlocal cache, step, frames
            queued = time.perf_counter()
            probabilities, cache, taken = await loop.run_in_executor(self.worker, self.run_step, chunk, cache, sizes, step == 0, last)
            self.steps += 1
            self.step_seconds += taken
            self.wait_seconds += time.perf_counter() - queued - taken
            start, frames, step = frames, frames + len(probabilities), step + 1
            await socket.send_json({"type": "activity", "start": round(start * FRAME_SECONDS, 2),
                                    "end": round(frames * FRAME_SECONDS, 2),
                                    "probabilities": np.rint(probabilities * PERCENT).astype(int).tolist()})

        async for message in socket:
            if message.type == WSMsgType.BINARY:
                if len(message.data) % SAMPLE_BYTES:
                    await socket.send_json({"type": "error", "code": "invalid_event", "error": "a binary message must hold whole 16-bit samples"})
                    continue
                arrived.append(np.frombuffer(message.data, dtype="<i2"))
                received += len(arrived[-1])
                while received >= sizes.chunk_end(step):
                    buffer, arrived = np.concatenate([buffer, *arrived]), []
                    await emit(buffer[sizes.chunk_start(step) - offset:sizes.chunk_end(step) - offset], last=False)
                    keep = sizes.chunk_start(step)
                    buffer, offset = buffer[keep - offset:], keep
            elif message.type == WSMsgType.TEXT:
                try:
                    kind = json.loads(message.data).get("type")
                except (ValueError, AttributeError):
                    kind = None
                if kind != "end":
                    await socket.send_json({"type": "error", "code": "invalid_event", "error": 'a text message must be {"type":"end"}'})
                    continue
                buffer = np.concatenate([buffer, *arrived])
                rest = buffer[max(sizes.chunk_start(step) - offset, 0):]
                if len(rest) >= MIN_LAST_SAMPLES:
                    await emit(rest, last=True)
                await socket.send_json({"type": "done", "audio": round(received / SAMPLE_RATE, 3)})
                return


def check():
    """Fail unless the image's packages are the ones this server was written for."""
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise SystemExit(f"transformers is {transformers.__version__}, not {TRANSFORMERS_VERSION}")
    from transformers.models.auto.modeling_auto import MODEL_FOR_AUDIO_FRAME_CLASSIFICATION_MAPPING_NAMES as classes
    if "nemotron3_diarization" not in classes:
        raise SystemExit("this transformers has no Nemotron 3 Diarization model")
    print(f"transformers {transformers.__version__}, torch {torch.__version__}, numpy {np.__version__}")


def main():
    options = arguments()
    if options.check:
        return check()
    if not options.model:
        raise SystemExit("the model directory is missing")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    engine = Engine(options.model, options.device, DTYPES[options.dtype])
    engine.check_features()
    engine.warm_up()
    log.info("model loaded on %s as %s; serving %s on port %d", options.device, options.dtype, options.served_model_name, options.port)
    application = web.Application()
    application.add_routes(Server(engine, options).routes())
    web.run_app(application, host="0.0.0.0", port=options.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
