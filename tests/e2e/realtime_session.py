"""Hold realtime sessions with the model server in this container.

Run inside the serving container, once the server is healthy:

    python3 -I realtime_session.py <sidecar port> <served model name>
"""

import asyncio
import base64
import json
import math
import struct
import sys

import websockets

RATE = 16000
SESSION_SECONDS = 6
COMMITS = 2
PIECE_SECONDS = 0.25
ANSWER_SECONDS = 120
TONE_AMPLITUDE = 8000
TONE_PERIOD = 20
VLLM, OPENAI = "vllm", "openai"


def tone(seconds: float) -> bytes:
    """16-bit samples of a steady tone."""
    samples = (int(TONE_AMPLITUDE * math.sin(index / TONE_PERIOD)) for index in range(int(RATE * seconds)))
    return b"".join(struct.pack("<h", sample) for sample in samples)


async def session(port: int, model: str, dialect: str) -> dict:
    url = f"ws://127.0.0.1:{port}/v1/realtime" + ("?intent=transcription" if dialect == OPENAI else "")
    seen = {"deltas": 0, "answers": 0, "errors": []}
    answered = asyncio.Event()
    async with websockets.connect(url, additional_headers={"Authorization": "Bearer realtime-session"}) as connection:

        async def read() -> None:
            async for raw in connection:
                event = json.loads(raw)
                kind = event.get("type", "")
                if kind.endswith(".delta"):
                    seen["deltas"] += 1
                elif kind == "transcription.done" or kind.endswith(".completed"):
                    seen["answers"] += 1
                    answered.set()
                elif kind == "error":
                    seen["errors"].append(event)
                    answered.set()

        reader = asyncio.create_task(read())
        if dialect == VLLM:
            await connection.send(json.dumps({"type": "session.update", "model": model}))
            await connection.send(json.dumps({"type": "input_audio_buffer.commit"}))
        else:
            sound = {"format": {"type": "audio/pcm", "rate": RATE}, "transcription": {"model": model}}
            sound["turn_detection"] = None
            update = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": sound}}}
            await connection.send(json.dumps(update))
        piece = int(RATE * PIECE_SECONDS) * 2
        for commit in range(COMMITS):
            samples = tone(SESSION_SECONDS / COMMITS)
            for start in range(0, len(samples), piece):
                audio = base64.b64encode(samples[start : start + piece]).decode()
                await connection.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio}))
            last = commit == COMMITS - 1
            answered.clear()
            # vLLM's dialect answers once, when the last commit says so.
            ending = {"final": True} if dialect == VLLM and last else {}
            await connection.send(json.dumps({"type": "input_audio_buffer.commit", **ending}))
            if dialect == OPENAI or last:
                await asyncio.wait_for(answered.wait(), ANSWER_SECONDS)
        reader.cancel()
    seen["expected"] = COMMITS if dialect == OPENAI else 1
    return seen


def main() -> None:
    port, model = int(sys.argv[1]), sys.argv[2]
    failed = False
    for dialect in (VLLM, OPENAI):
        try:
            seen = asyncio.run(session(port, model, dialect))
            passed = not seen["errors"] and seen["answers"] == seen["expected"] and seen["deltas"] > 1
        except Exception as error:  # report both sessions, then fail
            seen, passed = repr(error), False
        failed = failed or not passed
        print(f"{'ok  ' if passed else 'FAIL'}  realtime session, {dialect} dialect: {seen}"[:600])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
