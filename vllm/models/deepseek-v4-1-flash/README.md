# deepseek-v4-1-flash

`vllm-cache/` holds the kernel choices FlashInfer measured for the configs of this model, per GPU architecture:
`103a` on four B300, `100a` on four B200.
`vllm/launch.py` copies it into vLLM's cache directory when the container starts and, unless the config sets the
variable, sets `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1`: a start that finds no usable file for its GPU
architecture and configuration hash fails instead of measuring.

| Config | Configuration hash | Measured on |
| --- | --- | --- |
| `model-configs/deepseek-v4-1-flash.json` | `fa25a32cef66af28da973e1c710ae7d9bf75279ab03f4f79f33097e557bc0ee5` | B300, and B200 with the B300 graph settings |
| `model-configs/deepseek-v4-1-flash.json` | `b2887ab0fd7c5b8943086fab3d01ac010dad021b154bbc02134fed0586454c01` | B200 |
| `model-configs/deepseek-v4-1-flash.throughput.json` | `752c2f06e204de4a9ed39865d896b5a489010f8c81439452bafd11b6ed1ea216` | B300 |

`hardware.json` holds what `model-configs/deepseek-v4-1-flash.json` leaves to the GPU: its `--compilation-config`
(CUDA graphs for decode batches everywhere, and on B200 also for batches that carry a prefill, at 512 to 8192
tokens) and, on B200, a step limit of 8192 tokens so that every step fits a graph. These settings are part of the
configuration hash, so B200 has its own.

The B200 and B300 values also set `cudagraph_decode_attn_metadata` (patch `0022`): at graph capture the engine records the
attention-metadata build of every decode step shape its decode graphs serve, and a step on a decode graph replays
the recording of its shape instead of launching the build's kernels from the host one by one. Every other step
builds on the host as before: a step that is not on a decode graph, one with a request that is still prefilling or
with query lengths that are not uniform, one whose shape or attention groups were not recorded. The setting is left
out of the configuration hash, so the graph settings of both GPUs keep their files. It was measured on B200.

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
