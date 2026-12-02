# deepseek-v4-1-flash

`vllm-cache/` holds the kernel choices FlashInfer measured on four B300 for the two B300 configs of this
model. `vllm/launch.py` copies it into vLLM's cache directory when the container starts and, unless the config
sets the variable, sets `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1`: a start that finds no usable file for its GPU
architecture and configuration hash fails instead of measuring.

| Config | Configuration hash |
| --- | --- |
| `model-configs/deepseek-v4-1-flash.json` | `fa25a32cef66af28da973e1c710ae7d9bf75279ab03f4f79f33097e557bc0ee5` |
| `model-configs/deepseek-v4-1-flash.throughput.json` | `752c2f06e204de4a9ed39865d896b5a489010f8c81439452bafd11b6ed1ea216` |

`model-configs/deepseek-v4-1-flash.b200.json` serves the model on four B200 and has no file here yet: its server
does not start until one is added.

To regenerate a file, start its config once with `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=0` in the container's
environment and copy what the server writes under
`~/.cache/vllm/flashinfer_autotune_cache/` to the same path under `vllm-cache/`
(`flashinfer_autotune_cache/<FlashInfer version>/<GPU architecture>/<configuration hash>/`), as one file named
`..._rank{rank}.json` if the ranks wrote the same.
