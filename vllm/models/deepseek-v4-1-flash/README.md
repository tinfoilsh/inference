# deepseek-v4-1-flash

`vllm-cache/` holds the kernel choices FlashInfer measured on four B300 for the two configs of this model.
`vllm/launch.py` copies it into vLLM's cache directory when the container starts.

| Config | Configuration hash |
| --- | --- |
| `model-configs/deepseek-v4-1-flash.json` | `fa25a32cef66af28da973e1c710ae7d9bf75279ab03f4f79f33097e557bc0ee5` |
| `model-configs/deepseek-v4-1-flash.throughput.json` | `752c2f06e204de4a9ed39865d896b5a489010f8c81439452bafd11b6ed1ea216` |

`model-configs/deepseek-v4-1-flash.json` serves the model on four B300 or four B200: the machine it asks for is
the one both kinds of host can give. The choices are kept per GPU architecture, and there is no file for B200
here yet: on B200 the server measures them each time it starts. The throughput config is for B300.

To regenerate a file, start its config once without it and copy what the server writes under
`~/.cache/vllm/flashinfer_autotune_cache/` to the same path under `vllm-cache/`
(`flashinfer_autotune_cache/<FlashInfer version>/<GPU architecture>/<configuration hash>/`), as one file named
`..._rank{rank}.json` if the ranks wrote the same.
