# gpt-oss-safeguard-120b

`vllm-cache` is a link to `../gpt-oss-120b/vllm-cache`. The model has the architecture of gpt-oss-120b and asks
FlashInfer for the same kernel choices, under the same keys and in the same environment directory (seen on one
B300). Without the store its engine measures them at every start: 104 s of a 169 s engine init (lab guest,
2026-12-05, vLLM v0.34.0).
