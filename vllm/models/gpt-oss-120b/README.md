# gpt-oss-120b

`vllm-cache/flashinfer_autotune_v2/` is for the kernel choices FlashInfer measures for this model's one tuned
operation (the fused MoE), in the store FlashInfer manages itself: one directory per environment
(`v2/<hash of manifest.json>/`: FlashInfer, CUDA, cuBLAS, cuDNN and CuTe-DSL versions and the GPU name), one file
per operation shape. `vllm/launch.py` copies it into vLLM's cache directory when the container starts and points
`VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` at the copy, unless the config sets the variable.

One environment ships: `v2/39417ccf9ebd49d0/`, measured on one B300 with the libraries of the vLLM v0.35.0 image
(FlashInfer 0.7.6.post1, CUDA 13.0), 22 files: one per token bucket from 1 to 16384.

Without the store the engine measures at every start: 108 s of a 174 s engine init on B300 (lab guest, 2026-12-09,
vLLM v0.35.0). A start on a GPU or with libraries the store has no directory for measures as
before and writes its choices beside the copy; nothing fails. The launcher does not set
`VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE` for this store: with it the engine refuses a start that reads a managed
store (patch `0021`). `tests/vllm/test_shipped_kernel_choices.py` fails the image build when a shipped directory is
no longer the one FlashInfer reads with the image's libraries.

To regenerate, start the config once on the GPU, copy `~/.cache/flashinfer/autotune/v2/` (or, with the store
shipped, `~/.cache/vllm/flashinfer_autotune_v2/v2/`) from the engine container to
`vllm-cache/flashinfer_autotune_v2/v2/`, and delete the directories of environments no image has any more.
