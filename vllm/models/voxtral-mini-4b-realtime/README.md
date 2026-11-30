# voxtral-mini-4b-realtime

`hardware.json` selects FlashAttention on Blackwell GPUs (compute capability 10.x). vLLM prefers FlashInfer
there, which this model's audio encoder does not support.
