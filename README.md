# inference

Container images and enclave configs for the models Tinfoil serves.

| Path | Contents |
| --- | --- |
| `vllm/` | The vLLM image all models share: a pinned upstream base, a patch queue, per-model files, request workers. |
| `audio/omni/` | The text-to-speech image: vllm-omni on top of the vLLM image. |
| `audio/diarize/` | The speaker diarization image: a server for Nemotron 3 Diarization on top of the vLLM image. |
| `sidecar/` | The HTTP front end that runs in front of every model server. |
| `model-configs/` | One enclave config per model. |
| `tests/` | Config checks, image tests and end-to-end tests. |

## How a request is served

The image's entrypoint is the sidecar. It starts vLLM with its API on loopback and puts three things in front of it:

- **Request policy** (`sidecar/policy.go`). With `SIDECAR_REQUEST_POLICY=strict` a model accepts only the request fields a public API needs. A request is refused or forwarded; the policy does not rewrite a body, except to set the cache salt and what the headers below fix.
- **Single-use workers** (`vllm/single_use/`). Each request is parsed by a confined process, forked ahead of time, that serves one connection and exits.
- **Hand-off gate** (`sidecar/handoff.go`). A worker reaches the engine only through the gate, which decodes every engine request, refuses fields it does not know and writes the request again itself.

The gateway or router in front of the enclave sets a request's priority and limits in headers, and removes a caller's own `X-Tinfoil-Priority`:

| Header | Effect |
| --- | --- |
| `X-Tinfoil-Priority` | Queue priority, lower first. A `priority` in the body is dropped. |
| `X-Tinfoil-Completion-Count` | Replaces `n` of a chat completion. |
| `X-Tinfoil-Max-Output-Tokens` | Replaces the output token limit of a chat completion or response. |
| `X-Tinfoil-Model` | Picks the model server where an enclave has several. Without it the host name or the body's `model` does. |

A strict policy also sets the `cache_salt` of every chat, responses and decisions request, which gives each caller prompt cache partitions of its own. The salt is a hash, under a key the sidecar makes when it starts, of the caller and of one value from the body: `user_cache_secret` when the body has one, which is left out of what is forwarded, else the `cache_salt` the request came with, else nothing. The caller is the subject of an access token, else the credential; the enclave's shim verifies either before a request reaches the sidecar. A request without a credential is partitioned by that value alone, and refused when it has neither.

A gateway that cannot read the response meters a request with `X-Tinfoil-Request-Usage-Metrics: true`: the sidecar reports the request's tokens in `X-Tinfoil-Usage-Metrics`, a header of a JSON answer and a trailer of a stream. Such a gateway can also stop a chat completion whose caller has gone, where the model server is started with `--enable-force-include-usage` and so counts on every chunk of a stream. It gives a metered request an id in `X-Tinfoil-Request-Id`, 16 random bytes in lowercase hexadecimal, which goes no further than the sidecar. The stream of a metered request with an id that asks `/v1/chat/completions` for one choice is answered with `X-Tinfoil-Stoppable: true`, and every other answer to a metered request with an id with `X-Tinfoil-Stoppable: false`: the gateway is to let that request run to its end. For a stream that can be stopped, `POST /tinfoil/stop` with the id and the `Authorization` the request came with ends the engine's work and the stream, whose trailer holds the counts so far. The sidecar answers it with `204`, with `404` when no stream of that caller that can be stopped is in flight under the id, with `400` when the id has another form, and with `405` to another method. Each of its answers carries `X-Tinfoil-Stop: answered`, which an answer from anything in front of the sidecar does not. A config opens `/tinfoil/stop` beside `/v1/chat/completions` and leaves it out of the paths its shim checks a credential on: the id and the credential of the request it names are the sidecar's own check, and the shim would refuse the stop of a request whose credential has run out since the request began.

The diarization server is not vLLM and has no sidecar of its own. A routing sidecar with the `diarization` route ends each client WebSocket at `/v1/audio/diarization` and opens its own to the server: audio goes up as 16 kHz mono PCM, signed 16-bit little-endian, in binary messages of whole samples, and one event for each step comes back with the activity of up to eight speakers per 10 ms. A client sends the audio as it was recorded, without silence of its own in the gaps: after audio that is quieter than the room the model tells speakers apart worse.

`/health` reports a small request the sidecar sends along the same path every 30 seconds, and fails until the first one is answered (every 2 seconds until then), so that a replica is not routed before its engine has served a request. A server that passes its own health check for five minutes without answering one is reported by that check from then on, and the request goes back to every 30 seconds. A model server that answers none of them for five minutes and does no work in that time is ended, and the restart policy starts it again. A server with no route for such a request, or whose callers may send none (text to speech), is asked for its own health answer instead, under the same rule; its `/health` stays that answer.

## Configs

A config is kept as indented JSON. What is published, measured and launched is its canonical form (RFC 8785). `<model>.<profile>.json` is a serving profile: the same model and image with other launch arguments.

The launch rules (`sidecar/policy/`) list the flags and variables a config may pass to vLLM. `tests/configs_test.go` checks every config against them.

## Settings

| Variable | Values | Effect |
| --- | --- | --- |
| `SIDECAR_REQUEST_POLICY` | `off`, `count`, `strict` | Refuse requests outside the policy, or only count them. |
| `SIDECAR_REQUEST_ROUTES` | `chat`, `decisions`, `diarization`, `embeddings`, `realtime`, `speech`, `speech-clone`, `transcription` | Routes the container serves. |
| `SIDECAR_REQUEST_MEDIA` | `none`, `image`, `audio` | Media a chat request may carry. |
| `SIDECAR_REGEX_CONSTRAINTS` | `refuse` | Refuse regular expressions as output constraints. |
| `SIDECAR_PROCESSOR_ARGUMENTS` | `name=1,2,3` | Processor arguments a request may set, and to what. Its other processor arguments are left out. |
| `SIDECAR_REQUEST_WORKERS` | `shared` | Let vLLM's own server parse requests. Each use is listed with its reason in `tests/configs_test.go`. |
| `SIDECAR_IDLE_WORKERS` | 16 | Workers waiting for a request. |
| `SIDECAR_FORKERS` | 4 | Processes that fork workers. |
| `SIDECAR_MAX_WORKERS` | 4 × `--max-num-seqs`, 64 to 1024 | Workers alive at once. |
| `SIDECAR_WORKERS_MEMORY_MB` | half of the free memory | Memory all workers may hold together. |
| `SIDECAR_WORKERS_HUGE_PAGES`, `SINGLE_USE_HUGE_PAGES` | `0` | Turn off huge pages for workers. |
| `SINGLE_USE_SECCOMP_REFUSE_UNLISTED` | `1` | Refuse workers every system call that no rule of their filter decides and its candidate list does not name. With it set, request workers start only on the vLLM release and Python whose workers were traced against that list. |
| `SIDECAR_WORKER_IDS` | `unique` | Run every request worker under a user id of its own, so that the kernel keeps a worker from signaling, reading or slowing another worker and the processes that fork them. It needs single-use request workers and a home directory that belongs to a user and group other than root. The container then starts as root (no `user`, or `0:0`) with `cap_add` of `SETUID`, `SETGID` and `KILL` and no other; the engine and the sidecar run as the owner of the home directory. |
| `SIDECAR_LIVENESS_EXIT` | `0` | Do not end a model server that stopped answering. |
| `SIDECAR_START_LIMIT_MINUTES` | minutes | End a model server that has not answered its own health check after that long, so that the container starts again. Unset: no limit. With `SIDECAR_LIVENESS_EXIT=0` it is only logged. |
| `SIDECAR_END_PAUSE_SECONDS` | seconds | After a model server ended on its own, wait for its processes to be gone (one minute at most) and then that long, 600 at most, before the container ends, so that the next model server does not start while the GPUs are still being released. Unset: no pause. |
| `SIDECAR_BACKENDS`, `SIDECAR_ROUTED_PATHS`, `SIDECAR_BACKEND_ROUTES`, `SIDECAR_ROUTE_BY` | | Route between several model servers in one enclave: by the `X-Tinfoil-Model` header, else by `model` field or `subdomain`. |
| `SIDECAR_REALTIME_SESSION_KEY` | key file | Attested key for realtime sessions inside a Noise channel. |
| `SIDECAR_QUIRKS` | rule names | Rewrites for known client incompatibilities (`sidecar/quirks.go`). |
| `SIDECAR_LISTEN`, `SIDECAR_UPSTREAM_PORT` | 8000, 18001 | Ports of the sidecar and of the model server. |
| `SIDECAR_LOG_STAGE_TIMES` | `1` | Log where each request's time goes. |

## Development

```sh
(cd sidecar && go vet ./... && go test -race ./...)
(cd tests && go test -count=1 ./...)
docker buildx bake vllm-test vllm omni diarize
docker buildx bake e2e --load && tests/e2e/run.sh /path/for/test/models
```

## Releasing images

Push a `vMAJOR.MINOR.PATCH` tag on `main`. The Containers workflow runs the vLLM image's tests, publishes the images under the tag and attests them. Then pin the configs to them, which also writes each container's `provenance` from the image's attestation, and open a pull request:

```sh
.github/scripts/pin-images.sh <tag>
```

A `base/<base>` branch releases under `<version>-<base>`, such as `v0.1.0-v0.34.1rc0`.

A manual run of the workflow with `push` set publishes images tagged `sha-<commit>` for tests. They are not attested.

## License

AGPL-3.0 (`LICENSE`), except `vllm/patches/` and `audio/omni/patches/`, which are Apache-2.0 like the projects they change.
