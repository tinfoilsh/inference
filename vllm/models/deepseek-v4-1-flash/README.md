# deepseek-v4-1-flash

`deepseek-v4-1-flash-1214` is a symlink to this directory, so a config serving the 1214 weights under that name gets
the same files.

`vllm-cache/` holds the kernel choices FlashInfer measured for the configs of this model, per GPU architecture:
`103a` on four B300, `100a` on four B200.
`vllm/launch.py` copies it into vLLM's cache directory when the container starts and, unless the config sets the
variable, sets `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1`: a start that finds no usable file for its GPU
architecture and configuration hash fails instead of measuring.

The model path, and so the weights pack the config mounts, is part of the configuration hash: each pack has
files of its own.

| Config | Weights | Configuration hash | Measured on |
| --- | --- | --- | --- |
| `model-configs/deepseek-v4-1-flash.json` | DeepSeek-V4.1-Flash-1017 | `87f1cb9699b6ab24c4a84f5b21d4584b6a0f0c65bea40c7efa70814f203a54a3` | B200 and B300 |
| `model-configs/deepseek-v4-1-flash.throughput.json` | DeepSeek-V4.1-Flash-1017 | `5679eca07283e02e1febb6aff7d48d2d9b2a51170255ede5790f3e1f1e9aa3d3` | B300 |
| `model-configs/deepseek-v4-1-flash-1214.json` | DeepSeek-V4.1-Flash-1214 | `aa5a98812e0250aa04fca1ab1459eed564013e15ef5bd92ed576d642b45c60e1` | B200 and B300 |
| `model-configs/deepseek-v4-1-flash-1214.throughput.json` | DeepSeek-V4.1-Flash-1214 | `84f8e671563b710273b3e3a5e607e60e2035114163e6138f81e204023b394eb3` | B300 |

The files were measured with FlashInfer 0.7.6.post1 on vLLM v0.35.0.

`hardware.json` holds what `model-configs/deepseek-v4-1-flash.json` leaves to the GPU: its `--compilation-config`
(CUDA graphs for decode batches everywhere, and on B200 and B300 also for batches that carry a prefill, at 512 to
8192 tokens) and, on B200 and B300, a step limit of 8192 tokens so that every step fits a graph. These settings are
part of the configuration hash. A config that sets `--compilation-config` itself gets nothing added and has a
configuration hash, and kernel choices, of its own.

On four B300 the prefill graphs and the step limit about doubled the output rate under load and halved the time
to the first token (one lab guest, 2026-12-05, vLLM v0.34.0; requests of about 1,040 prompt tokens and 400 output
tokens, 60 s per level, mean of two passes):

| Callers | Output tok/s, decode-only | Output tok/s, with prefill graphs | First token, decode-only | First token, with prefill graphs |
| --- | --- | --- | --- | --- |
| 1 | 200 | 245 | 420 ms | 187 ms |
| 8 | 763 | 1,331 | 593 ms | 266 ms |
| 32 | 1,583 | 3,105 | 704 ms | 310 ms |
| 64 | 2,357 | 4,660 | 764 ms | 352 ms |

The value for B200 and B300 also sets `cudagraph_decode_attn_metadata` (patch `0022`): at graph capture the engine records the
attention-metadata build of every decode step shape its decode graphs serve, and a step on a decode graph replays
the recording of its shape instead of launching the build's kernels from the host one by one. Every other step
builds on the host as before: a step that is not on a decode graph, one with a request that is still prefilling or
with query lengths that are not uniform, one whose shape or attention groups were not recorded. The setting is left
out of the configuration hash. It was measured on B200.

On B300 the table also sets `--prefill-schedule-interval 4`: while requests are decoding, new prompts enter a step
only every fourth step, so three steps in four are pure decode steps. The setting is not part of the configuration
hash. On four B300 with the settings above and the FlashInfer all-reduce (one lab guest, 2026-12-05, vLLM v0.34.0,
same load as above; interval 1 is the engine's default):

| Callers | Output tok/s, interval 1 | interval 4 | interval 8 | First token, interval 1 | interval 4 | interval 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 306 | 308 | 307 | 178 ms | 180 ms | 177 ms |
| 8 | 1,469 | 1,476 | 1,475 | 217 ms | 218 ms | 243 ms |
| 32 | 3,335 | 3,497 | 3,732 | 260 ms | 262 ms | 333 ms |
| 64 | 5,106 | 5,657 | 6,042 | 298 ms | 310 ms | 412 ms |

A new prompt of 59,000 tokens sent while 32 callers run got its first token after 1.2 to 1.3 s with interval 1,
1.3 s with 4, and 1.2 to 1.8 s with 8. Interval 4 is the largest measured value that leaves the first token where
it was. It was not measured on B200, which keeps the engine's default.

`model-configs/deepseek-v4-1-flash.json` is meant for four B300 or four B200: it asks for the machine the B200
hosts give (32 CPUs, 512 GiB, a 448g container). That machine has been booted and put under load on both. On
four B300 a first comparison with the larger machine the config asked for before (56 CPUs, 768 GiB) showed no
difference beyond the scatter between runs; the comparison is being repeated. The choices are kept per GPU
architecture. The throughput config is for B300 and keeps the larger machine.

To regenerate a file, start its config once with `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=0` in the container's
environment and copy what the server writes under
`~/.cache/vllm/flashinfer_autotune_cache/` to the same path under `vllm-cache/`
(`flashinfer_autotune_cache/<FlashInfer version>/<GPU architecture>/<configuration hash>/`), as one file named
`..._rank{rank}.json` if the ranks wrote the same.
