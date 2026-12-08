# Qwen3 on llama.cpp Vulkan, RX 6950 XT

This is a llama.cpp Vulkan measurement on an AMD Radeon RX 6950 XT. It is not the published A100 vLLM 0.33.0 result in `results/a100/`.

`llama-cli --list-devices` on build b13072 (`1.1.1-dev`, commit `ad10e73c0`) printed `Vulkan0: AMD Radeon RX 6950 XT` and `Vulkan1: AMD Radeon(TM) Graphics`. Both the target and the draft were started with `--device Vulkan0` and `--spec-draft-device Vulkan0`. A verbosity-5 load logged `using device Vulkan0 (AMD Radeon RX 6950 XT)`, `offloaded 37/37 layers to GPU` for Qwen3-8B Q4_K_M, and `offloaded 29/29 layers to GPU` for Qwen3-0.6B Q4_K_M. The token embedding tensor stayed in a CPU-mapped buffer (`333.84 MiB` on the target, `121.71 MiB` on the draft). The repeating layers, KV cache, and compute buffer were on Vulkan0.

The timed pair used the same flags at verbosity 3, greedy sampling (`--temp 0`), context 2048, and 128 new tokens on the prompt `The capital of France is`. The figure is the `eval time` tokens/s printed by the server slot: `(n_gen - 1) / t_gen_seconds`.

| Run | Command addition | Tokens/s |
|---|---|---|
| Qwen3-8B Q4_K_M alone | none | 97.72 |
| Qwen3-8B with Qwen3-0.6B draft, length 3 | `--spec-type draft-simple --spec-draft-n-max 3` | 101.41 |

Draft acceptance on the second run was `75 / 155` (`0.48387`), mean length `2.44`. The exact commands and log lines are in `qwen3-vulkan-b13072.json`. Generated text is not stored. The GGUF files are not in this repository.
