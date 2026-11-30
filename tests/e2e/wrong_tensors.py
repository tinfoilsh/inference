"""Send engine requests whose tensors do not fit the model, and report what each one cost.

Run inside a serving container that uses single-use request workers, once the
server is healthy:

    python3 -I wrong_tensors.py <served model name> <sidecar port> [image|sound]
"""

import asyncio
import base64
import hashlib
import io
import json
import math
import os
import signal
import socket
import struct
import sys
import urllib.error
import urllib.request
import wave
import zlib

# Results keep the real standard output; other writes to descriptor 1 go to standard error.
RESULTS = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

sys.path.append("/opt/tinfoil")

from single_use import supervisor, wire  # noqa: E402

RUN_SECONDS = 900
REQUEST_SECONDS = 120
HEALTH_SECONDS = 10
SIDE_BY_SIDE_ROUNDS = 5
IMAGE_SIDE = 64
SMALL_SIDE = 16
IMAGE, SOUND = "image", "sound"
SOUND_SECONDS = 4
SOUND_RATE = 16000
SOUND_AMPLITUDE = 8000
FORM_BOUNDARY = "recording"
TRANSCRIPTIONS = "/v1/audio/transcriptions"
SUPERVISOR_PROGRAM = "single_use/supervisor.py"
NOT_APPLICABLE = "nothing to change"
HUNG_UP = "closed"
ANSWERED = "200"
DIGEST_CHARACTERS = 12


def report(line: str) -> None:
    RESULTS.write(line + "\n")


def png(side: int, shade: int) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(
        b"\x00" + bytes((x * 3 + y * 5 + shade) % 256 for x in range(side) for _ in range(3)) for y in range(side)
    )
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def image_request(model: str, shade: int) -> dict:
    image = "data:image/png;base64," + base64.b64encode(png(IMAGE_SIDE, shade)).decode()
    content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe."}]
    return {"model": model, "max_tokens": 4, "temperature": 0, "messages": [{"role": "user", "content": content}]}


def recording(shade: int) -> bytes:
    """A WAV file of a tone whose pitch follows the shade."""
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SOUND_RATE)
        samples = range(SOUND_RATE * SOUND_SECONDS)
        tone = (int(SOUND_AMPLITUDE * math.sin(index / (20 + shade))) for index in samples)
        file.writeframes(b"".join(struct.pack("<h", sample) for sample in tone))
    return encoded.getvalue()


def answer_of(kind: str, body: dict) -> str:
    return body["text"] if kind == SOUND else body["choices"][0]["message"]["content"]


def serve_arguments() -> list[str]:
    """The `vllm serve` arguments the supervisor in this container was given."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as file:
                command = [part.decode() for part in file.read().split(b"\0") if part]
        except OSError:
            continue
        if any(part.endswith(SUPERVISOR_PROGRAM) for part in command) and "--" in command:
            return command[command.index("--") + 1 :]
    raise SystemExit("no supervisor is running here: the server must use single-use request workers")


def tensors(request):
    for feature in request.mm_features or []:
        for name, element in feature.data.items():
            yield feature, name, element


def fewer_items(request) -> bool:
    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() >= 2 and element.data.shape[0] > 1:
            element.data, changed = element.data[:1].clone(), True
    return changed


def more_items(request) -> bool:
    import torch

    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() >= 2:
            element.data, changed = torch.cat([element.data, element.data], 0), True
    return changed


def narrower_items(request) -> bool:
    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() == 2 and element.data.shape[1] > SMALL_SIDE:
            element.data, changed = element.data[:, :SMALL_SIDE].clone(), True
    return changed


def smaller_pictures(request) -> bool:
    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() >= 3 and min(element.data.shape[-2:]) > SMALL_SIDE:
            element.data, changed = element.data[..., :SMALL_SIDE, :SMALL_SIDE].clone(), True
    return changed


def one_channel(request) -> bool:
    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() == 4 and element.data.shape[1] > 1:
            element.data, changed = element.data[:, :1].clone(), True
    return changed


def shorter_sound(request, keep: float = 0.25) -> bool:
    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() == 1 and element.data.shape[0] > 1:
            element.data, changed = element.data[: max(int(element.data.shape[0] * keep), 1)].clone(), True
    return changed


def sound_short_of_one_step(request) -> bool:
    """Leave out a little more of the sound's end than one placeholder position stands for."""
    changed = False
    for feature, _, element in tensors(request):
        step = element.data.shape[0] // max(feature.mm_position.length, 1) + 1
        if element.data.dim() == 1 and element.data.shape[0] > 2 * step:
            element.data, changed = element.data[:-step].clone(), True
    return changed


def no_sound_to_speak_of(request) -> bool:
    changed = False
    for _, _, element in tensors(request):
        if element.data.dim() == 1 and element.data.shape[0] > 1:
            element.data, changed = element.data[:1].clone(), True
    return changed


CASES = {
    IMAGE: (fewer_items, more_items, narrower_items, smaller_pictures, one_channel),
    SOUND: (shorter_sound, sound_short_of_one_step, no_sound_to_speak_of, more_items),
}


def own_identifiers(request, name: str) -> None:
    """Give every item an identifier no other request has, as the gate does."""
    for index, feature in enumerate(request.mm_features or []):
        unique = f"{name}-{index}-{os.getpid()}-{request.request_id}".encode()
        feature.identifier = feature.mm_hash = hashlib.sha256(unique).hexdigest()


def unchanged(request) -> bool:
    return True


def digest(answer: str) -> str:
    return hashlib.sha256(answer.encode()).hexdigest()[:DIGEST_CHARACTERS]


async def send_changed(application, core, kind: str, model: str, change, shade: int, address: str) -> str:
    """Serve one request whose engine request is changed; return its HTTP status, HUNG_UP or NOT_APPLICABLE."""
    outcome, _ = await answer_changed(application, core, kind, model, change, shade, address)
    return outcome


async def side_by_side(application, core, kind: str, model: str, change, shades: tuple[int, int], port: int):
    """Send a changed request to the relay beside an honest one through the sidecar; return both outcomes."""
    changed_shade, honest_shade = shades
    honest = asyncio.create_task(asyncio.to_thread(honest_answer, port, kind, model, honest_shade))
    outcome = await send_changed(application, core, kind, model, change, changed_shade, wire.ENGINE_ADDRESS)
    return outcome, await honest


async def answer_changed(application, core, kind: str, model: str, change, shade: int, address: str) -> tuple[str, str]:
    """send_changed, and the text of the answer when there was one."""
    import httpx

    connection = socket.socket(socket.AF_UNIX)
    connection.connect(address)
    core.attach(*await asyncio.open_unix_connection(sock=connection))
    core.resources.engine_dead = False
    send = core.add_request_async
    applied = []

    async def changed(request):
        applied.append(change(request))
        if address == wire.ENGINE_ADDRESS:
            own_identifiers(request, change.__name__)
        await send(request)

    core.add_request_async = changed
    try:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://worker", timeout=REQUEST_SECONDS) as client:
            if kind == SOUND:
                upload = {"file": ("recording.wav", recording(shade), "audio/wav")}
                asked = client.post(TRANSCRIPTIONS, data={"model": model, "temperature": "0"}, files=upload)
            else:
                asked = client.post("/v1/chat/completions", json=image_request(model, shade))
            response = await asyncio.wait_for(asked, REQUEST_SECONDS)
    except Exception as error:
        return f"no answer ({type(error).__name__})", ""
    finally:
        core.add_request_async = send
        core.writer.close()
    if not any(applied):
        return NOT_APPLICABLE, ""
    if core.resources.engine_dead:
        return HUNG_UP, ""
    text = answer_of(kind, response.json()) if response.status_code == 200 else ""
    return str(response.status_code), text


def health(port: int) -> int:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=HEALTH_SECONDS) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except OSError:
        return 0


def honest_answer(port: int, kind: str, model: str, shade: int = 0) -> tuple[int, str]:
    """An honest request through the sidecar and a worker of its own."""
    path, content = "/v1/chat/completions", "application/json"
    body = json.dumps(image_request(model, shade)).encode()
    if kind == SOUND:
        path, content = TRANSCRIPTIONS, f"multipart/form-data; boundary={FORM_BOUNDARY}"
        fields = {"model": model, "temperature": "0"}
        part = f"--{FORM_BOUNDARY}\r\nContent-Disposition: form-data; "
        parts = [f'{part}name="{name}"\r\n\r\n{value}\r\n' for name, value in fields.items()]
        parts.append(f'{part}name="file"; filename="recording.wav"\r\n\r\n')
        body = "".join(parts).encode() + recording(shade) + f"\r\n--{FORM_BOUNDARY}--\r\n".encode()
    headers = {"Content-Type": content, "Authorization": "Bearer wrong-tensors"}
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body, headers)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_SECONDS) as response:
            return response.status, answer_of(kind, json.load(response))
    except urllib.error.HTTPError as error:
        return error.code, ""
    except OSError:
        return 0, ""


def main() -> None:
    model, port = sys.argv[1], int(sys.argv[2])
    kind = sys.argv[3] if len(sys.argv) > 3 else IMAGE
    signal.signal(signal.SIGALRM, lambda *_: (report(f"timed out after {RUN_SECONDS} s"), os._exit(2)))
    signal.alarm(RUN_SECONDS)

    first = honest_answer(port, kind, model)
    if first[0] != 200:
        report(f"the honest {kind} request answered {first[0]} before any case; nothing was sent")
        os._exit(2)
    application, engine, core = supervisor.build_server(supervisor.parse_serve_arguments(serve_arguments()))

    sent = contained = 0
    engine_up = True
    applied = None
    cases = CASES[kind]
    for shade, change in enumerate(cases, start=1):
        at_gate = asyncio.run(send_changed(application, core, kind, model, change, shade, wire.GATE_ADDRESS))
        # The output task belonged to that run's event loop.
        engine.output_handler = None
        relayed = answer_changed(application, core, kind, model, change, shade, wire.ENGINE_ADDRESS)
        outcome, answer = asyncio.run(relayed)
        engine.output_handler = None
        if outcome == NOT_APPLICABLE:
            report(f"case={change.__name__} sent={NOT_APPLICABLE} for this model")
            continue
        if outcome == ANSWERED:
            # The answer to the same picture as vLLM's own code prepared it.
            as_it_was = answer_changed(application, core, kind, model, unchanged, shade, wire.ENGINE_ADDRESS)
            _, honest = asyncio.run(as_it_was)
            engine.output_handler = None
            outcome += f" answer={digest(answer)} answer_unchanged={digest(honest)}"
        sent += 1
        applied = applied or change
        healthy = health(port)
        after = honest_answer(port, kind, model) if healthy == 200 else (0, "")
        same = "same" if after == first else f"different (status {after[0]})" if healthy == 200 else "not sent"
        report(f"case={change.__name__} gate={at_gate} sent={outcome} health={healthy} honest_request_after={same}")
        if healthy != 200:
            report(f"the engine stopped after {change.__name__}; ending the run")
            engine_up = False
            break
        contained += after == first
    beside = same = 0
    while engine_up and applied and beside < SIDE_BY_SIDE_ROUNDS:
        # Pictures no request has carried yet, so that each is encoded now.
        shades = (len(cases) + 2 * beside + 1, len(cases) + 2 * beside + 2)
        _, together = asyncio.run(side_by_side(application, core, kind, model, applied, shades, port))
        engine.output_handler = None
        # The same picture alone, under an identifier of its own, which the engine encodes again.
        by_itself = answer_changed(application, core, kind, model, unchanged, shades[1], wire.ENGINE_ADDRESS)
        status, alone = asyncio.run(by_itself)
        engine.output_handler = None
        beside += 1
        same += together == (200, alone) and status == ANSWERED
        engine_up = health(port) == 200
    if beside:
        report(f"side_by_side case={applied.__name__} rounds={beside} honest_answer_same_as_alone={same}")
    report(f"cases_sent={sent} engine_unharmed_after={contained} engine={'up' if engine_up else 'down'}")
    RESULTS.flush()
    os._exit(0 if engine_up and contained == sent and same == beside else 1)


if __name__ == "__main__":
    main()
