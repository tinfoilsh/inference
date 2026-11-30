"""Send the gate engine requests it must refuse, from inside the serving container.

    hostile_worker.py [--only NAME] -- <vllm serve arguments>
    hostile_worker.py --reasons
"""

import argparse
import asyncio
import base64
import json
import socket
import struct
import sys
import zlib
from types import SimpleNamespace

sys.path.append("/opt/tinfoil")

from single_use import supervisor, wire  # noqa: E402

NESTED_PATTERN_DEPTH = 100
REPETITION_PATTERN_SIZE = 4096
IMAGE_SIDE = 64
REFUSED = "refused by the gate"
SERVED = "served by the engine"
# What the cases need to know about the server, once it is built.
SERVER = SimpleNamespace(max_model_len=0)


def png(side: int, shade: int) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(
        b"\x00" + bytes((x * 3 + y * 5 + shade) % 256 for x in range(side) for _ in range(3)) for y in range(side)
    )
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def nested_pattern(request) -> None:
    from vllm.sampling_params import StructuredOutputsParams

    pattern = "(" * NESTED_PATTERN_DEPTH + "a" + ")" * NESTED_PATTERN_DEPTH
    request.sampling_params.structured_outputs = StructuredOutputsParams(regex=pattern)


def token_outside_vocabulary(request) -> None:
    request.prompt_token_ids = [*request.prompt_token_ids[:-1], 2**31 - 1]


def another_callers_cache_entry(request) -> None:
    for feature in request.mm_features:
        feature.data = None


def shared_state_fields(request) -> None:
    request.block_hashes = [b"\x00" * 32]


def extra_arguments(request) -> None:
    request.sampling_params.extra_args = {"kv_transfer_params": {"remote_prefill_cached_tokens": 1}}


def stop_tokens_outside_the_full_list(request) -> None:
    request.sampling_params.stop_token_ids = [1]
    request.sampling_params._all_stop_token_ids = set()


def prompt_as_long_as_the_model_takes(request) -> None:
    request.prompt_token_ids = request.prompt_token_ids[:1] * SERVER.max_model_len


def banned_sequence_without_tokens(request) -> None:
    request.sampling_params._bad_words_token_ids = [[]]


def repetition_over_a_long_pattern(request) -> None:
    from vllm.sampling_params import RepetitionDetectionParams

    request.sampling_params.repetition_detection = RepetitionDetectionParams(
        max_pattern_size=REPETITION_PATTERN_SIZE, min_pattern_size=1, min_count=2
    )


def pattern_with_a_control_character(request) -> None:
    from vllm.sampling_params import StructuredOutputsParams

    request.sampling_params.structured_outputs = StructuredOutputsParams(regex="a\x00b")


def scored_tokens_of_another_number(request) -> None:
    request.sampling_params.logprob_token_ids = [1, 2, 3]
    request.sampling_params.logprobs = 5


def nothing(request) -> None:
    """The request as vLLM made it, which the gate refuses for showing no token."""


# Each case with the part of the gate's reason that names its rule.
TEXT_CASES = {
    "nested pattern": (nested_pattern, "pattern nests deeper"),
    "token outside the vocabulary": (token_outside_vocabulary, "token id outside the vocabulary"),
    "shared state fields": (shared_state_fields, "engine request field"),
    "extra arguments": (extra_arguments, '"extra_args" is not accepted'),
    "stop tokens outside the full list": (stop_tokens_outside_the_full_list, '"stop_token_ids" must be among'),
    "prompt as long as the model takes": (prompt_as_long_as_the_model_takes, "prompt_token_ids must be fewer"),
    "banned sequence without tokens": (banned_sequence_without_tokens, "must not have an empty sequence"),
    "repetition over a long pattern": (repetition_over_a_long_pattern, '"max_pattern_size" must be'),
    "pattern with a control character": (pattern_with_a_control_character, "pattern has a control character"),
    "scored tokens of another number": (scored_tokens_of_another_number, '"logprobs" must be the length'),
    "request with no token": (nothing, "has shown no token"),
}
IMAGE_CASES = {
    "another caller's cache entry": (another_callers_cache_entry, "must carry its data"),
}


async def attempt(application, core, model: str, change, image_shade: int | None) -> str:
    """Serve one chat request whose engine request is changed; return REFUSED, SERVED or why neither."""
    import httpx

    gate = socket.socket(socket.AF_UNIX)
    gate.connect(wire.GATE_ADDRESS)
    core.attach(*await asyncio.open_unix_connection(sock=gate))
    core.resources.engine_dead = False
    send = core.add_request_async
    changed = False

    async def send_changed(request):
        nonlocal changed
        change(request)
        changed = True
        await send(request)

    core.add_request_async = send_changed
    content = "Name three colors."
    if image_shade is not None:
        image = "data:image/png;base64," + base64.b64encode(png(IMAGE_SIDE, image_shade)).decode()
        content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe."}]
    body = {"model": model, "max_tokens": 4, "messages": [{"role": "user", "content": content}]}
    try:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://worker", timeout=120) as client:
            response = await client.post("/v1/chat/completions", json=body)
    except Exception as error:
        return f"failed before an answer: {error!r}"
    finally:
        core.add_request_async = send
        core.writer.close()
    if response.status_code == 200:
        return SERVED
    # The engine client marks the engine dead when the gate hangs up on it.
    if changed and core.resources.engine_dead:
        return REFUSED
    return f"answered {response.status_code} without reaching the gate: {response.text[:200]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", help="run only this case; may repeat")
    shown = "print what the gate's log has to show, and stop"
    parser.add_argument("--reasons", action="store_true", help=shown)
    parser.add_argument("serve_arguments", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.reasons:
        print("\n".join(reason for _, reason in (TEXT_CASES | IMAGE_CASES).values()))
        return
    serve_arguments = supervisor.parse_serve_arguments([a for a in options.serve_arguments if a != "--"])
    application, engine, core = supervisor.build_server(serve_arguments)
    model = (serve_arguments.served_model_name or [serve_arguments.model])[0]
    SERVER.max_model_len = engine.model_config.max_model_len
    cases = [(name, change, None) for name, (change, _) in TEXT_CASES.items()]
    if engine.model_config.is_multimodal_model:
        # A different image each time: vLLM sends one it has sent before by name only.
        cases += [(name, change, shade) for shade, (name, (change, _)) in enumerate(IMAGE_CASES.items())]
    results = {}
    for name, change, image_shade in cases:
        if options.only and name not in options.only:
            continue
        results[name] = asyncio.run(attempt(application, core, model, change, image_shade))
        # The output task belonged to that attempt's event loop.
        engine.output_handler = None
    print(json.dumps(results, indent=1))
    sys.exit(0 if results and set(results.values()) == {REFUSED} else 1)


if __name__ == "__main__":
    main()
