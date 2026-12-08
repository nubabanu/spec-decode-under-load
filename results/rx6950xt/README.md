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

`ignore_eos` is there because a raw prompt otherwise stopped on the first step with an empty completion and `0` tokens/s. The timed loop forces `64` generated output tokens per prompt (`256` generated tokens across the `4` prompts).

In llama.cpp's `timings` object, `predicted_n` counts all generated output tokens (`64` per prompt), while `predicted_ms` and `predicted_per_second` time only the `predicted_n - 1` post-first-token decode steps (`63` per prompt, `252` total) because the first generated token is timed with prompt evaluation. Across the four prompts, llama.cpp reported `252` timed decode tokens (`256` generated tokens) in `884.876` ms of decode time, which is `284.79` timed decode tokens/s (`284.78566488411934`, computed as `sum(predicted_n - 1) / (sum(predicted_ms) / 1000)` on the same token population as each per-prompt rate). Per prompt, the server's `predicted_per_second` was `224.85143744311793`, `344.35073488819535`, `275.9829153433359`, and `325.6436631293839`. Draft acceptance on those four calls was `37/104`, `46/65`, `43/79`, and `44/70`.

## Replaying this server setup

The original four prompt strings from the recorded run were not saved with the timings, and generated text is not stored. Each request sent this JSON body to `POST /completion`:

```json
{
  "prompt": "<prompt text>",
  "n_predict": 64,
  "temperature": 0,
  "ignore_eos": true
}
```

Use [`replay.py`](replay.py) to run the same `/completion` request parameters against a local `llama-server` using either your own prompt file (`.json` list of strings or one prompt per line) or the script's labeled example prompts:

```bash
python results/rx6950xt/replay.py --url http://127.0.0.1:8080 --prompts-file prompts.json --out replay.json
python results/rx6950xt/replay.py --url http://127.0.0.1:8080 --out replay.json
```

The full timing record is [`measurement.json`](measurement.json).

## Vulkan build b13072, Qwen3

A second measurement on this card used llama.cpp `llama-cli` 1.1.1-dev (build 13072, commit `ad10e73c0`), the Windows Vulkan binary. `llama-cli --list-devices` printed `Vulkan0` as the AMD Radeon RX 6950 XT and `Vulkan1` as the integrated AMD Radeon Graphics. Both the target and the draft were started with `--device Vulkan0` and `--spec-draft-device Vulkan0`.

At verbosity 5 the loader reported `using device Vulkan0 (AMD Radeon RX 6950 XT)`, `offloaded 37/37 layers to GPU` for Qwen3-8B Q4_K_M, and `offloaded 29/29 layers to GPU` for Qwen3-0.6B Q4_K_M. `token_embd.weight` stayed in a CPU-mapped buffer. The timed runs below used the same device flags at verbosity 3.

Prompt: `The capital of France is`. Temperature 0 (the sampler chain ends in greedy), `--ignore-eos`, 128 new tokens, context 2048. The draft run is `--spec-type draft-simple --spec-draft-n-max 3`.

| Run | Generation tokens/s |
|---|---|
| Qwen3-8B Q4_K_M alone | 97.72 |
| Qwen3-8B with Qwen3-0.6B draft, length 3 | 101.41 |

Those are the `eval time` tokens/s figures llama-cli printed (`(n_gen - 1) / t_gen`). Draft acceptance on that call was `75/155` (mean length `2.44`). The record is [`qwen3-vulkan-b13072.json`](qwen3-vulkan-b13072.json). Generated text is not stored. This is not the A100 vLLM 0.33.0 result.

## Qwen3-8B on the same ROCm build

[`qwen3-rocm.md`](qwen3-rocm.md) records Qwen3-8B on the same ROCm build (`ROCm1`, AMD Radeon RX 6950 XT), not the A100 vLLM result. Qwen3-8B Q4_K_M alone printed `94.88` tokens/s. With Qwen3-0.6B Q4_K_M as the draft (`--spec-draft-n-max 3`) it printed `143.34` tokens/s. The record is [`qwen3-rocm.json`](qwen3-rocm.json).
