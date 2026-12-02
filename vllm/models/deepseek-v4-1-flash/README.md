# deepseek-v4-1-flash

`vllm-cache/` holds the kernel choices FlashInfer measured on four B300 for the two configs of this model.
`vllm/launch.py` copies it into vLLM's cache directory when the container starts and, unless the config sets the
variable, sets `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1`: a start that finds no usable file for its GPU
architecture and configuration hash fails instead of measuring.

| Config | Configuration hash |
| --- | --- |
| `model-configs/deepseek-v4-1-flash.json` | `fa25a32cef66af28da973e1c710ae7d9bf75279ab03f4f79f33097e557bc0ee5` |
| `model-configs/deepseek-v4-1-flash.throughput.json` | `752c2f06e204de4a9ed39865d896b5a489010f8c81439452bafd11b6ed1ea216` |

`model-configs/deepseek-v4-1-flash.json` is meant for four B300 or four B200: it asks for the machine the B200
hosts give (32 CPUs, 512 GiB, a 448g container). That machine has been booted and put under load on both. On
four B300 a first comparison with the larger machine the config asked for before (56 CPUs, 768 GiB) showed no
difference beyond the scatter between runs; the comparison is being repeated. The choices are kept per GPU
architecture, and there is no file for B200 here yet: on B200 the server does not start until one is added.
The throughput config is for B300 and keeps the larger machine.

To regenerate a file, start its config once with `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=0` in the container's
environment and copy what the server writes under
`~/.cache/vllm/flashinfer_autotune_cache/` to the same path under `vllm-cache/`
(`flashinfer_autotune_cache/<FlashInfer version>/<GPU architecture>/<configuration hash>/`), as one file named
`..._rank{rank}.json` if the ranks wrote the same.
