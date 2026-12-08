# Qwen3 on llama.cpp ROCm, RX 6950 XT

This is a llama.cpp HIP/ROCm measurement on an AMD Radeon RX 6950 XT. It is not the published A100 vLLM 0.33.0 result in `results/a100/`.

`llama-server --list-devices` on build 12966 (`1.1.0-dev`, commit `8c5da94e7`) printed `ROCm0: AMD Radeon(TM) Graphics` and `ROCm1: AMD Radeon RX 6950 XT`. Both the target and the draft were started with `--device ROCm1` and `--spec-draft-device ROCm1`. The loader logged `using device ROCm1 (AMD Radeon RX 6950 XT)`, `offloaded 37/37 layers to GPU` for Qwen3-8B Q4_K_M, and `offloaded 29/29 layers to GPU` for Qwen3-0.6B Q4_K_M. `token_embd.weight` stayed in a CPU-mapped buffer. Flash Attention over K/V rows stayed on the CPU.

Each call was `POST /completion` with prompt `The capital of France is`, `n_predict` 128, temperature 0, and `ignore_eos`. The tokens/s figure is `timings.predicted_per_second`, which llama.cpp also prints on the `eval time` line: `(predicted_n - 1) / (predicted_ms / 1000)`.

| Run | Tokens/s |
|---|---|
| Qwen3-8B Q4_K_M alone | 94.88 |
| Qwen3-8B with Qwen3-0.6B draft, length 3 | 143.34 |

The API values are `94.88211830679498` and `143.33940174422605`. Draft acceptance on the second call was `89/111` (mean length `3.41`). Commands and log lines are in `qwen3-rocm.json`. Generated text is not stored. The GGUF files are not in this repository.
