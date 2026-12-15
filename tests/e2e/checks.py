"""End-to-end checks against a running model server container.

    checks.py <base URL> <engine URL> <model> ready      wait until the server is healthy
    checks.py <base URL> <engine URL> <model> served     ordinary requests, strict request policy
    checks.py <base URL> <engine URL> <model> speech     recordings to transcribe, strict request policy
    checks.py <base URL> <engine URL> <model> audio      recordings in chat requests, strict request policy
    checks.py <base URL> <engine URL> <model> salted     one picture under two cache salts
    checks.py <base URL> <engine URL> <model> arguments  one picture processed in two ways
    checks.py <base URL> <engine URL> <model> processor  pictures with a listed processor argument, many at once
    checks.py <base URL> <engine URL> <model> survives   a request that takes its worker down

The engine URL is the model server's own API, or "-" when stand_in_engine.py is in the engine's place.
"""

import base64
import concurrent.futures
import io
import json
import math
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
import wave
import zlib

HEALTH_DEADLINE_SECONDS = 900
REQUEST_TIMEOUT_SECONDS = 300
CONCURRENT_REQUESTS = 16
# How often a request is timed, and how much longer one with a listed processor argument may take.
TIMED_REQUESTS = 5
ARGUMENT_SECONDS = 0.5
NESTED_GROUPS = 300000
# What the sidecar answers when a worker went away, and when the gate refused what a worker handed over.
WORKER_LOST = 502
HANDOFF_REFUSED = 500
USAGE_REQUEST_HEADER = "X-Tinfoil-Request-Usage-Metrics"
USAGE_RESPONSE_HEADER = "X-Tinfoil-Usage-Metrics"
LIMIT_HEADERS = {"X-Tinfoil-Completion-Count": "1", "X-Tinfoil-Max-Output-Tokens": "3", "X-Tinfoil-Priority": "3"}
NO_ENGINE = "-"
# What stand_in_engine.py answers.
STAND_IN_ANSWER = "The colors are red, green and blue."
# The part of that answer every tokenizer gives back as it was.
STAND_IN_WORDS = "red, green and blue"
SPEECH_RATE = 16000
SPEECH_LANGUAGE = "en"
TONE_AMPLITUDE = 8000
TONE_PERIOD = 20
STEREO = 2
# A recording vLLM's server keeps in memory, and one too long for that and for a model to hear in one piece.
SHORT_SPEECH_SECONDS = 5
LONG_SPEECH_SECONDS = 95
UPLOAD_KEPT_IN_MEMORY_BYTES = 1 << 20
FORM_BOUNDARY = "recording"
SCHEMA = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(
        b"\x00" + bytes((x * 3 + y * 5 + channel * 40) % 256 for x in range(width) for channel in range(3))
        for y in range(height)
    )
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def recording(seconds: int, channels: int = 1) -> bytes:
    """A WAV file of a steady tone, and of a lower one in each further channel."""
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(SPEECH_RATE)
        samples = (
            int(TONE_AMPLITUDE * math.sin(index / (TONE_PERIOD * (channel + 1))))
            for index in range(SPEECH_RATE * seconds)
            for channel in range(channels)
        )
        file.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
    return encoded.getvalue()


class Server:
    def __init__(self, base: str, model: str, reference: "Server | None" = None) -> None:
        self.base, self.model, self.reference = base, model, reference

    def transcribe(self, sound: bytes):
        """Upload a recording; return (status, body)."""
        # With the language given, the model is asked only for the text.
        part = f"--{FORM_BOUNDARY}\r\nContent-Disposition: form-data; "
        parts = [
            f'{part}name="model"\r\n\r\n{self.model}\r\n'.encode(),
            f'{part}name="language"\r\n\r\n{SPEECH_LANGUAGE}\r\n'.encode(),
            f'{part}name="file"; filename="recording.wav"\r\n'.encode(),
            b"Content-Type: audio/wav\r\n\r\n",
            sound,
            f"\r\n--{FORM_BOUNDARY}--\r\n".encode(),
        ]
        headers = {"Content-Type": f"multipart/form-data; boundary={FORM_BOUNDARY}"}
        request = urllib.request.Request(self.base + "/v1/audio/transcriptions", b"".join(parts), headers)
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def send(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        """Return (status, headers, body); status 0 means the connection failed."""
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.base + path, data=data, method=method, headers={"Content-Type": "application/json", **(headers or {})}
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()
        except OSError as error:
            return 0, {}, repr(error).encode()

    def chat(self, content, **extra):
        body = {"model": self.model, "max_tokens": 24, "temperature": 0, **extra}
        body["messages"] = [{"role": "user", "content": content}]
        return self.send("POST", "/v1/chat/completions", body, {USAGE_REQUEST_HEADER: "true"})

    def same_as_reference(self, content, **extra) -> dict:
        """Send a chat request both ways and return the answer they agree on."""
        status, _, raw = self.chat(content, **extra)
        assert status == 200, (status, raw[:300])
        if self.reference is None:
            answer = message(raw)
            said = (answer["content"] or "").strip()
            # The whole sentence, or its start when the request allowed fewer tokens.
            assert said and STAND_IN_ANSWER.startswith(said), raw[:400]
            return answer
        expected_status, _, expected = self.reference.chat(content, **extra)
        assert expected_status == 200, (expected_status, expected[:300])
        answer, reference = json.loads(raw), json.loads(expected)
        assert answer["choices"][0]["message"] == reference["choices"][0]["message"], (raw[:400], expected[:400])
        assert answer["usage"] == reference["usage"], (answer["usage"], reference["usage"])
        return answer["choices"][0]["message"]

    def wait_until_healthy(self) -> None:
        deadline = time.monotonic() + HEALTH_DEADLINE_SECONDS
        while self.send("GET", "/health")[0] != 200:
            if time.monotonic() > deadline:
                raise SystemExit("the server did not become healthy")
            time.sleep(2)


def message(raw: bytes) -> dict:
    return json.loads(raw)["choices"][0]["message"]


def check_text(server: Server) -> None:
    assert server.same_as_reference("Name three colors.")["content"].strip()
    if server.reference is not None:
        assert server.same_as_reference("Count to five.", logprobs=True, top_logprobs=3, max_tokens=8)
    assert server.same_as_reference("Count to five.", max_tokens=3)
    assert server.same_as_reference("Count from one to ten.", stop=["five", "5"], max_tokens=48)
    assert server.same_as_reference("Name three colors.", priority=3, cache_salt="a-salt-for-this-caller")
    status, headers, raw = server.chat("Name three colors.")
    assert status == 200, (status, raw[:300])
    usage = json.loads(raw)["usage"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0, usage
    metered = {name.lower(): value for name, value in headers.items()}[USAGE_RESPONSE_HEADER.lower()]
    assert f"prompt={usage['prompt_tokens']}," in metered, metered


def check_limits_from_headers(server: Server) -> None:
    body = {"model": server.model, "n": 2, "max_tokens": 24, "temperature": 0}
    body["messages"] = [{"role": "user", "content": "Name three colors."}]
    status, _, raw = server.send("POST", "/v1/chat/completions", body, LIMIT_HEADERS)
    assert status == 200, (status, raw[:300])
    limited = json.loads(raw)
    assert len(limited["choices"]) == 1 and limited["usage"]["completion_tokens"] <= 3, raw[:300]
    status, _, raw = server.send("POST", "/v1/chat/completions", body, {"X-Tinfoil-Completion-Count": "none"})
    assert status == 400, (status, raw[:300])


def check_stream(server: Server) -> None:
    status, _, raw = server.chat("Name three colors.", stream=True)
    assert status == 200, (status, raw[:300])
    events = [line[len("data: ") :] for line in raw.decode().splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]", events[-1]
    text = "".join((json.loads(event)["choices"][0]["delta"].get("content") or "") for event in events[:-1])
    assert text.strip(), raw[:300]


def check_schema(server: Server) -> None:
    constraint = {"type": "json_schema", "json_schema": {"name": "color", "schema": SCHEMA}}
    answer = server.same_as_reference("Give a color as JSON.", response_format=constraint, max_tokens=48)
    if server.reference is not None:
        assert "color" in json.loads(answer["content"]), answer


def check_image(server: Server) -> None:
    image = "data:image/png;base64," + base64.b64encode(png(320, 240)).decode()
    content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe the image."}]
    assert server.same_as_reference(content)["content"].strip()
    # The same image twice in one request, and again in the next one.
    server.same_as_reference([content[0], content[0], content[1]])
    server.same_as_reference(content)


def check_picture_under_two_salts(server: Server) -> None:
    """One picture twice under one cache salt and once under another; run.sh reads what the engine took."""
    image = "data:image/png;base64," + base64.b64encode(png(96, 64)).decode()
    content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe the image."}]
    for salt in ("one-salt", "one-salt", "another-salt"):
        server.same_as_reference(content, cache_salt=salt)


def check_picture_processed_two_ways(server: Server) -> None:
    """One picture with a processor argument set to one number, then twice to another, for run.sh to read."""
    image = "data:image/png;base64," + base64.b64encode(png(96, 64)).decode()
    content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe the image."}]
    for resample in (0, 2, 2):
        server.same_as_reference(content, mm_processor_kwargs={"resample": resample})


def check_listed_processor_argument(server: Server) -> None:
    image = "data:image/png;base64," + base64.b64encode(png(96, 64)).decode()
    content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe the image."}]
    listed = {"mm_processor_kwargs": {"max_soft_tokens": 560}}
    assert server.same_as_reference(content, **listed)["content"].strip()

    # An argument the config does not list is left out, and the image group's form is served as the listed one.
    answer = message(server.chat(content, **listed)[2])
    for arguments in ({"max_soft_tokens": 560, "do_resize": False}, {"images_kwargs": {"max_soft_tokens": 560}}):
        status, _, raw = server.chat(content, mm_processor_kwargs=arguments)
        assert status == 200 and message(raw) == answer, (arguments, status, raw[:300])

    # Served in about the time of a request without the argument.
    def seconds(**extra) -> float:
        times = []
        for _ in range(TIMED_REQUESTS):
            began = time.monotonic()
            assert server.chat(content, max_tokens=1, **extra)[0] == 200
            times.append(time.monotonic() - began)
        return statistics.median(times)

    plain, argued = seconds(), seconds(**listed)
    assert argued < plain + ARGUMENT_SECONDS, (plain, argued)


def check_many_at_once_with_a_listed_argument(server: Server) -> None:
    """Many requests with a listed argument at once take about as long as without it."""
    image = "data:image/png;base64," + base64.b64encode(png(96, 64)).decode()
    content = [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": "Describe the image."}]

    def seconds(**extra) -> float:
        def status(_) -> int:
            return server.chat(content, max_tokens=1, **extra)[0]

        began = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(CONCURRENT_REQUESTS) as pool:
            statuses = list(pool.map(status, range(CONCURRENT_REQUESTS)))
        assert statuses == [200] * CONCURRENT_REQUESTS, statuses
        return time.monotonic() - began

    plain, argued = seconds(), seconds(mm_processor_kwargs={"max_soft_tokens": 1120})
    assert argued < plain + CONCURRENT_REQUESTS * ARGUMENT_SECONDS, (plain, argued)


def check_tool_call(server: Server) -> None:
    # The check is that a worker parses the output into the same message as the server would.
    question = "What is the weather in Paris?"
    choices = ["auto", "required", {"type": "function", "function": {"name": "get_weather"}}]
    # A forced call is parsed as one, which a fixed sentence is not.
    for choice in choices if server.reference is not None else choices[:1]:
        server.same_as_reference(question, tools=[WEATHER_TOOL], tool_choice=choice, max_tokens=96)


def check_tokenize(server: Server) -> None:
    body = {"model": server.model, "messages": [{"role": "user", "content": "Name three colors."}]}
    status, _, raw = server.send("POST", "/tokenize", body)
    assert status == 200 and json.loads(raw)["count"] > 0, (status, raw[:300])


def check_responses(server: Server) -> None:
    def answer(target: Server) -> list:
        body = {"model": target.model, "input": "Name three colors.", "max_output_tokens": 24, "temperature": 0}
        status, _, raw = target.send("POST", "/v1/responses", body)
        assert status == 200, (status, raw[:300])
        document = json.loads(raw)
        texts = [part.get("text") for item in document["output"] for part in item.get("content") or []]
        return [texts, document["usage"]]

    assert answer(server)[0], "no output text"
    if server.reference is not None:
        assert answer(server) == answer(server.reference)


def check_policy_still_refuses(server: Server) -> None:
    # A number the container's config does not list for a processor argument.
    status, _, raw = server.chat("Hi", mm_processor_kwargs={"max_soft_tokens": 300})
    assert status == 400 and b"request_policy" in raw, (status, raw[:300])
    assert server.send("POST", "/v1/completions", {"model": server.model, "prompt": "Hi"})[0] == 404


def check_trusted_routes(server: Server) -> None:
    status, _, raw = server.send("GET", "/v1/models")
    assert status == 200 and json.loads(raw)["data"][0]["id"] == server.model, (status, raw[:300])
    assert server.send("GET", "/health")[0] == 200
    if server.reference is not None:
        status, _, raw = server.send("GET", "/metrics")
        assert status == 200 and b"vllm:request_success_total" in raw, status


def check_concurrent(server: Server) -> None:
    def status(_) -> int:
        return server.chat("Name three colors.", max_tokens=8)[0]

    with concurrent.futures.ThreadPoolExecutor(CONCURRENT_REQUESTS) as pool:
        statuses = list(pool.map(status, range(CONCURRENT_REQUESTS)))
    assert statuses == [200] * CONCURRENT_REQUESTS, statuses


def check_worker_loss_is_contained(server: Server) -> None:
    """A request that ends the process handling it costs one worker."""
    pattern = "(" * NESTED_GROUPS + "a" + ")" * NESTED_GROUPS
    constraint = {"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "string", "pattern": pattern}}}
    status, _, raw = server.chat("Hi", response_format=constraint)
    # The pattern ends the worker or is refused at the gate; a request vLLM refused would be a 400.
    assert status in (WORKER_LOST, HANDOFF_REFUSED), (status, raw[:300])
    assert server.send("GET", "/health")[0] == 200
    status, _, raw = server.chat("Name three colors.")
    assert status == 200 and message(raw)["content"].strip(), (status, raw[:300])


def check_transcription(server: Server) -> None:
    for seconds in (SHORT_SPEECH_SECONDS, LONG_SPEECH_SECONDS):
        sound = recording(seconds)
        assert (len(sound) > UPLOAD_KEPT_IN_MEMORY_BYTES) == (seconds == LONG_SPEECH_SECONDS), len(sound)
        status, raw = server.transcribe(sound)
        assert status == 200, (seconds, status, raw[:300])
        text = json.loads(raw)["text"]
        if server.reference is None:
            assert STAND_IN_WORDS in text, (seconds, text[:300])
        else:
            expected = json.loads(server.reference.transcribe(sound)[1])["text"]
            assert text == expected, (seconds, text[:300])


def check_audio_in_chat(server: Server) -> None:
    """A recording in two channels takes as many prompt tokens as one in one channel, in either kind of audio part."""
    prompt_tokens = set()
    for channels in (1, STEREO):
        data = base64.b64encode(recording(SHORT_SPEECH_SECONDS, channels)).decode()
        parts = (
            {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + data}},
        )
        for part in parts:
            content = [part, {"type": "text", "text": "What do you hear?"}]
            assert server.same_as_reference(content)["content"].strip()
            status, _, raw = server.chat(content)
            assert status == 200, (channels, part["type"], status, raw[:300])
            prompt_tokens.add(json.loads(raw)["usage"]["prompt_tokens"])
    assert len(prompt_tokens) == 1, prompt_tokens


SERVED = (
    check_text,
    check_limits_from_headers,
    check_stream,
    check_schema,
    check_tokenize,
    check_responses,
    check_tool_call,
    check_image,
    check_listed_processor_argument,
    check_policy_still_refuses,
    check_trusted_routes,
    check_concurrent,
)
SPEECH = (check_transcription,)
AUDIO = (check_audio_in_chat,)
SALTED = (check_picture_under_two_salts,)
ARGUMENTS = (check_picture_processed_two_ways,)
PROCESSOR = (check_listed_processor_argument, check_many_at_once_with_a_listed_argument)
SURVIVES = (check_text, check_worker_loss_is_contained)
MODES = {
    "ready": (),
    "served": SERVED,
    "speech": SPEECH,
    "audio": AUDIO,
    "salted": SALTED,
    "arguments": ARGUMENTS,
    "processor": PROCESSOR,
    "survives": SURVIVES,
}


def main() -> None:
    base, engine, model, mode = sys.argv[1:5]
    server = Server(base, model, None if engine == NO_ENGINE else Server(engine, model))
    server.wait_until_healthy()
    failed = False
    for check in MODES[mode]:
        try:
            check(server)
            print(f"ok    {check.__name__}")
        except Exception as error:  # report every check, then fail
            failed = True
            print(f"FAIL  {check.__name__}: {error!r}"[:600])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
