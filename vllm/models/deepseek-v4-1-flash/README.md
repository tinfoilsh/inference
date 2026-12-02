# deepseek-v4-1-flash

`vllm-cache/` holds the kernel choices FlashInfer measured for the configs of this model, per GPU architecture:
`103a` on four B300, `100a` on four B200.
`vllm/launch.py` copies it into vLLM's cache directory when the container starts and, unless the config sets the
variable, sets `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1`: a start that finds no usable file for its GPU
architecture and configuration hash fails instead of measuring.

| Config | Configuration hash | Measured on |
| --- | --- | --- |
| `model-configs/deepseek-v4-1-flash.json` | `fa25a32cef66af28da973e1c710ae7d9bf75279ab03f4f79f33097e557bc0ee5` | B300, B200 |
| the same with the B200 graph settings of `hardware.json` | `b822ebcd65fdfeb34e402afa01a939c9e4bde4297334354756f9e730f198f33f` | B200 |
| `model-configs/deepseek-v4-1-flash.throughput.json` | `752c2f06e204de4a9ed39865d896b5a489010f8c81439452bafd11b6ed1ea216` | B300 |

`hardware.json` holds a `--compilation-config` per GPU for a config that sets none: CUDA graphs for decode
batches, and on B200 also for batches that carry a prefill, at 512 to 8192 tokens. The graph settings are part of
the configuration hash, so those of B200 have a file of their own. `model-configs/deepseek-v4-1-flash.json` still
sets `--compilation-config` itself, so the table is not used yet and B200 runs with the decode-only settings and
the `fa25…` file until the config drops the flag.

`model-configs/deepseek-v4-1-flash.json` is meant for four B300 or four B200: it asks for the machine the B200
hosts give (32 CPUs, 512 GiB, a 448g container). That machine has been booted and put under load on both. On
four B300 a first comparison with the larger machine the config asked for before (56 CPUs, 768 GiB) showed no
difference beyond the scatter between runs; the comparison is being repeated. The configuration hash is the
same on both; the choices are kept per GPU architecture. The throughput config is for B300 and keeps the larger
machine.

To regenerate a file, start its config once with `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=0` in the container's
environment and copy what the server writes under
`~/.cache/vllm/flashinfer_autotune_cache/` to the same path under `vllm-cache/`
(`flashinfer_autotune_cache/<FlashInfer version>/<GPU architecture>/<configuration hash>/`), as one file named
`..._rank{rank}.json` if the ranks wrote the same.
