# RX 6950 XT llama.cpp run

This is not the A100 result. It is not a vLLM 0.33.0 result. The tables in `results/a100/` stay the published Qwen3-8B runs. Nothing here should be read as one of those numbers.

This PC has no NVIDIA GPU, so that stack cannot be executed here. The run that did finish is llama.cpp `llama-server` 1.1.0-dev (build 12966, commit `8c5da94e7`) on the discrete GPU llama.cpp calls `ROCm1`.

`llama-server --list-devices` printed:

```
ROCm0: AMD Radeon(TM) Graphics
ROCm1: AMD Radeon RX 6950 XT
```

The server was started with `--device ROCm1` and `--spec-draft-device ROCm1`. The log says layer 0 is assigned to `ROCm1`. Flash Attention over K/V rows stayed on the CPU; the backend reported that it is not supported. The integrated Radeon (`ROCm0`, 1 compute unit) was not selected.

| | |
|---|---|
| Target | `bartowski/SmolLM2-360M-Instruct-GGUF`, `SmolLM2-360M-Instruct-Q4_K_M.gguf` (270,590,880 bytes) |
| Draft | `bartowski/SmolLM2-135M-Instruct-GGUF`, `SmolLM2-135M-Instruct-Q4_K_M.gguf` (105,454,432 bytes) |
| Speculative type | `draft-simple` |
| Draft length | 4 (`--spec-draft-n-max 4`) |
| Decode | temperature 0, `ignore_eos`, 64 output tokens on each of 4 prompts |

`ignore_eos` is there because a raw prompt otherwise stopped on the first step with an empty completion and `0` tokens/s. The timed loop is the 64-token generation.

llama.cpp reported `256` output tokens in `884.876` ms of decode time, which is `289.30607226323235` output tokens/s (`sum(predicted_n) / sum(predicted_ms)`). Per prompt, the server's `predicted_per_second` was `224.85143744311793`, `344.35073488819535`, `275.9829153433359`, and `325.6436631293839`. Draft acceptance on those four calls was `37/104`, `46/65`, `43/79`, and `44/70`.

The full timing record is `measurement.json`. Generated text is not stored.
