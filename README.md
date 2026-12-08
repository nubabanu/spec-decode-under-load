# When does speculative decoding stop paying?

[![tests](https://github.com/zuhalsicim/spec-decode-under-load/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/spec-decode-under-load/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Space](https://img.shields.io/badge/Hugging%20Face-GPU%20Inference%20Lab-yellow)](https://huggingface.co/spaces/ZuhalSicim/gpu-inference-lab)
[![HF Dataset](https://img.shields.io/badge/Dataset-82%20Runs%20Parquet-orange)](https://huggingface.co/datasets/ZuhalSicim/spec-decode-under-load)

**Interactive Lab (zero cold start):** [GPU Inference Lab](https://huggingface.co/spaces/ZuhalSicim/gpu-inference-lab) · **Technical Write-up:** [Hugging Face Blog](https://huggingface.co/blog/ZuhalSicim/speculative-decoding-under-load-a100) · **Parquet Dataset:** [ZuhalSicim/spec-decode-under-load](https://huggingface.co/datasets/ZuhalSicim/spec-decode-under-load) · **Project page & proof:** [zuhalsicimkaradavut.com/projects/spec-decode-under-load](https://zuhalsicimkaradavut.com/projects/spec-decode-under-load/) · **Author:** [Zuhal Karadavut (@zuhalsicim)](https://zuhalsicimkaradavut.com)

**Which draft to run on this A100** (Qwen3-8B, vLLM 0.33.0, MT-Bench figures from the 82 runs below):

| Requests in flight | Setting that paid | Do not use |
|---|---|---|
| 1 | FP8 + EAGLE-3, `k = 3`, on MT-Bench (221 tok/s, 2.91x the BF16 baseline) | standalone Qwen3-0.6B, `k = 3` |
| up to about 50 | FP8 + EAGLE-3, `k = 3`, on MT-Bench | the same 0.6B drafter, at every load |
| up to about 112 | BF16 + EAGLE-3, `k = 3`, on MT-Bench (2.03x at one request) | n-gram `k = 3` past about 18 |
| 128 | BF16 + EAGLE-3, `k = 1`, on MT-Bench (5,011 vs 4,722 tok/s) | EAGLE-3 `k = 5` (0.75x on MT-Bench) |

The 0.6B drafter accepted the most tokens (3.22 per step on Spider) yet was slower than its same-precision baseline in every run (0.39x to 0.94x).

**Key results** (82 closed-loop `vLLM 0.33.0` runs on NVIDIA A100-SXM4-40GB, `Qwen3-8B` BF16 & FP8, loads 1 to 128, 0 failed requests):
- **Highest acceptance length still trailed baseline at every load:** standalone `Qwen3-0.6B` (`k = 3`) averaged `3.22` tokens/step on Spider and `2.70` on MT-Bench yet was slower than its same-precision baseline in every run (`0.39x` to `0.94x`, median TTFT `30 ms` to `130 ms`).
- **One-layer EAGLE-3 (`k = 3`)** hits **`2.03x`** at load 1 (`154` tok/s) and stays faster up to **`~112` requests in flight** on BF16 MT-Bench (`~127` on Spider); dropping to **`k = 1`** still beats baseline at `c128` (`5,011` vs `4,722` tok/s, `$0.045/M` output tokens).
- **FP8 + EAGLE-3 (`k = 3`)** reaches **`221` tok/s (`4 ms` median TPOT, `2.91x` over BF16 baseline)** at `c1`, shifting crossover down to `~50` in flight on MT-Bench (`~28` on Spider).
- **`VLLM_BATCH_INVARIANT=1`** eliminates 100% of speculative token splits: **`1,034 / 1,034`** token-for-token Spider SQL parity at `c8` (`1.56x` throughput) and `c128` (`1.03x` throughput; paired per-request latency at `c128` is `0.96x`, 95% CI `0.95` to `0.98`).

```python
from datasets import load_dataset

runs = load_dataset("ZuhalSicim/spec-decode-under-load", "runs", split="train")
splits = load_dataset("ZuhalSicim/spec-decode-under-load", "logprob_splits", split="train")
```

Speculative decoding makes one request faster. A small drafter guesses a few tokens, and the big model checks all of them in one pass. When one request runs alone, the GPU waits on memory most of the time, so the extra checking is almost free.

Under load that changes. Many requests share the GPU, the GPU has real work to do, and every rejected guess costs compute that another request could have used. I wanted to know at what load the gain is gone, for which kind of drafter, and for which kind of text.

This repository measures it with vLLM 0.33.0 on one NVIDIA A100-SXM4-40GB (`results/a100/`).

## Results

Measured on 2 December 2026 on one NVIDIA A100-SXM4-40GB (40,960 MiB HBM2e, 400 W, driver 580.82.07, `vllm 0.33.0`, `torch 2.14.0+cu132`, `flashinfer-python 0.7.2.post1`; full machine record in [`results/a100/env.json`](results/a100/env.json)). All 64 core runs and 18 extra runs (82 runs in total, 194 minutes from first to last step) finished with 0 failed requests. Every table and chart in [`results/a100/report/`](results/a100/report/tables.md) is written directly from the committed run files by:

```
python -m sdload.analyze results/a100 --price-per-hour 0.816 --currency USD --out results/a100/report
```

![Speedup in output tokens per second](results/a100/report/speedup.svg)

### 1. Throughput, latency and crossover load (`k = 3` core matrix)

| Setup | Workload | Output tokens/s (`c1` / `c8` / `c32` / `c128`) | Speedup vs same-precision baseline (`c1` / `c8` / `c32` / `c128`) | Median TPOT at `c1` / `c128` | Stops paying at |
|---|---|---|---|---|---|
| `bf16-none` | MT-Bench | 76 / 554 / 1,891 / 4,722 | 1.00 / 1.00 / 1.00 / 1.00 | 13 ms / 22 ms | baseline |
| `bf16-ngram-k3` | MT-Bench | 91 / 602 / 1,782 / 2,593 | 1.19 / 1.09 / 0.94 / 0.55 | 11 ms / 45 ms | about 18 in flight |
| `bf16-draft_model-k3` | MT-Bench | 47 / 325 / 1,174 / 3,245 | 0.62 / 0.59 / 0.62 / 0.69 | 20 ms / 28 ms | does not pay (`<= 1`) |
| `bf16-eagle3-k3` | MT-Bench | 154 / 1,027 / 3,007 / 4,424 | 2.03 / 1.86 / 1.59 / 0.94 | 6 ms / 25 ms | about 112 in flight |
| `fp8-none` | MT-Bench | 118 / 821 / 2,607 / 4,599 | 1.00 / 1.00 / 1.00 / 1.00 | 8 ms / 24 ms | baseline |
| `fp8-ngram-k3` | MT-Bench | 139 / 882 / 1,708 / 2,095 | 1.18 / 1.07 / 0.65 / 0.46 | 7 ms / 58 ms | about 10 in flight |
| `fp8-draft_model-k3` | MT-Bench | 46 / 321 / 1,169 / 2,927 | 0.39 / 0.39 / 0.45 / 0.64 | 21 ms / 32 ms | does not pay (`<= 1`) |
| `fp8-eagle3-k3` | MT-Bench | 221 / 1,414 / 2,862 / 3,626 | 1.88 / 1.72 / 1.10 / 0.79 | 4 ms / 31 ms | about 50 in flight |
| `bf16-none` | Spider | 70 / 406 / 772 / 911 | 1.00 / 1.00 / 1.00 / 1.00 | 13 ms / 113 ms | baseline |
| `bf16-ngram-k3` | Spider | 76 / 408 / 705 / 790 | 1.09 / 1.01 / 0.91 / 0.87 | 12 ms / 135 ms | about 9 in flight |
| `bf16-draft_model-k3` | Spider | 46 / 282 / 698 / 852 | 0.66 / 0.69 / 0.90 / 0.93 | 18 ms / 92 ms | does not pay (`<= 1`) |
| `bf16-eagle3-k3` | Spider | 115 / 532 / 811 / 911 | 1.65 / 1.31 / 1.05 / 1.00 | 7 ms / 109 ms | about 127 in flight |
| `fp8-none` | Spider | 100 / 424 / 630 / 686 | 1.00 / 1.00 / 1.00 / 1.00 | 8 ms / 149 ms | baseline |
| `fp8-ngram-k3` | Spider | 108 / 418 / 549 / 584 | 1.08 / 0.98 / 0.87 / 0.85 | 8 ms / 182 ms | about 6 in flight |
| `fp8-draft_model-k3` | Spider | 46 / 269 / 567 / 643 | 0.45 / 0.63 / 0.90 / 0.94 | 18 ms / 122 ms | does not pay (`<= 1`) |
| `fp8-eagle3-k3` | Spider | 148 / 487 / 620 / 667 | 1.48 / 1.15 / 0.98 / 0.97 | 5 ms / 148 ms | about 28 in flight |

![Output tokens per second](results/a100/report/throughput.svg)

### 2. Acceptance length alone does not predict speedup

![Mean acceptance length at 1 request in flight](results/a100/report/acceptance.svg)

- **Standalone draft model (`Qwen3-0.6B`, `k = 3`) has the highest acceptance length yet slows every run down:** It reaches a mean acceptance length of `3.21` to `3.22` tokens/step on Spider (acceptance rate `0.735` to `0.741`) and `2.68` to `2.70` on MT-Bench (`0.559` to `0.567`), higher than EAGLE-3 (`2.19` on Spider, `2.30` to `2.31` on MT-Bench). Yet running three 28-layer draft passes per step in vLLM 0.33.0 raises median TTFT at `c1` from `30 ms` to `130 ms` on MT-Bench (`42 ms` to `129 ms` on Spider) and leaves throughput at `0.39x` to `0.94x` of baseline across every load.
- **EAGLE-3 (`k = 3`) pays up to high concurrency, and shorter drafts (`k = 1`) win on throughput at saturation:** On BF16 MT-Bench, `k = 3` leads at `c1` (`154` tokens/s, `2.03x`) ahead of `k = 5` (`151` tokens/s, `1.99x`, two-endpoint log interpolation between `c1` and `c128` gives about `48` in flight, since `c8` and `c32` were not measured for this extra sweep) and `k = 1` (`123` tokens/s, `1.62x`). At `c128`, `k = 5` drops to `0.75x` (`3,529` tokens/s) and `k = 3` drops to `0.94x` (`4,424` tokens/s), while **`bf16-eagle3-k1` (`1.67` tokens/step) still beats `bf16-none` in output-token throughput at `5,011` vs `4,722` tokens/s (`1.06x` on MT-Bench, `1.02x` on Spider)** and stays above `1.0x` throughput across its measured loads. On Spider at `c128`, however, paired per-request latency is already below `1.0` for `bf16-eagle3-k1` (`0.9959`, 95% CI `0.9915` to `0.9997`) as well as for `bf16-eagle3-k3-batchinv` (`0.96`, 95% CI `0.95` to `0.98`, despite `1.03x` throughput).
- **n-gram lookup (`k = 3`) is a small low-load win that hurts badly at high load:** Its mean acceptance length across all steps is `1.16` on MT-Bench and `1.08` on Spider (matching the client-side streamed-piece count at `c1`), giving `1.18x` to `1.19x` on MT-Bench and `1.08x` to `1.09x` on Spider at `c1`, crossing `1.0x` between `6` and `18` requests in flight, and falling to `0.46x` to `0.55x` on MT-Bench at `c128`.

### 3. FP8 weights (`Qwen3-8B-FP8` on Ampere `sm_80`) + speculation

On A100 (`sm_80`), vLLM runs `Qwen3-8B-FP8` through weight-only W8A16 Marlin kernels (unpacking 8-bit weights to BF16 Tensor Cores). Halving weight traffic expands the KV cache from `133,760` to `179,696` tokens and speeds up `fp8-none` over `bf16-none` in the memory-bound regime (`1.55x` at `c1` and `1.48x` at `c8` on MT-Bench; `1.43x` at `c1` on Spider), while converging at compute-bound `c128` on MT-Bench (`4,599` vs `4,722` tokens/s) and trailing on prompt-heavy Spider at `c32`/`c128` (`686` vs `911` tokens/s at `c128`) where W8A16 prefill overhead outweighs weight bandwidth savings.

Stacking `fp8-eagle3-k3` reaches the fastest single-stream speed in the matrix: **`221` output tokens/s (`4 ms` median TPOT, `1.44 s` median latency) at `c1` on MT-Bench — `1.88x` over `fp8-none` and `2.91x` over `bf16-none`** (`1,414` tokens/s at `c8`, `2.55x` over `bf16-none`). Because FP8 reaches the compute ceiling sooner, EAGLE-3's crossover shifts earlier under FP8 (`50` vs `112` in flight on MT-Bench; `28` vs `127` on Spider), while acceptance rates stay unchanged (`0.435` vs `0.434` on MT-Bench, `0.397` vs `0.395` on Spider).

### 4. Token-level losslessness, `VLLM_BATCH_INVARIANT=1`, and Spider SQL accuracy

- **Batch invariance eliminates 100% of speculative splits:** Under default kernels, `bf16-eagle3-k3` matches `bf16-none` token-for-token on `1,012 / 1,034` Spider prompts at `c1` and `996` to `1,000 / 1,034` at `c8` to `c128`, matching the drift seen in `bf16-none` against itself across batch sizes (`998` to `1,002 / 1,034`) or across two identical `c128` runs (`1,028 / 1,034`). With `VLLM_BATCH_INVARIANT=1`, **`bf16-eagle3-k3-batchinv` matches `bf16-none-batchinv` on `1,034 / 1,034` prompts at `c8` and `1,034 / 1,034` prompts at `c128` (zero token divergences)** while still delivering `1.56x` throughput at `c8` (`326` vs `208` tokens/s) and `1.03x` throughput at `c128` (`755` vs `735` tokens/s; paired per-request latency at `c128` is `0.96`, 95% CI `0.95` to `0.98`).
- **Logprob margins at divergence points:** Re-querying all `1,192` observed splits (`591` BF16, `601` FP8) found both competing tokens in the top 20 on `1,192 / 1,192` splits, with `499` splits (`41.9%`) having a logprob gap below `0.01`, `1,187` (`99.6%`) below `1.0`, and a median gap of `0.1250`.
- **Spider execution accuracy:** Across all `45` scored Spider runs, execution accuracy stays between `67.8%` (`701/1034`) and `68.9%` (`712/1034`), with every paired sign test against the same-load baseline giving `p >= 0.180`.

### 5. Cost per million output tokens (at `0.816 USD` per A100 GPU hour)

At Colab Pro+'s A100 rate (`8.16` compute units/hr = `0.816 USD/hr`), `fp8-eagle3-k3` cuts single-stream (`c1`) MT-Bench serving cost from `2.988 USD` (`bf16-none`) to `1.026 USD` per million output tokens (`1.529 USD` vs `3.244 USD` on Spider). At `c32` on MT-Bench, `bf16-eagle3-k3` (`0.075 USD`) and `fp8-eagle3-k3` (`0.079 USD`) beat `bf16-none` (`0.120 USD`) and `fp8-none` (`0.087 USD`). At `c128`, `bf16-eagle3-k1` reaches the lowest cost in the study at **`0.045 USD` per million output tokens** (`5,011` tokens/s, vs `0.048 USD` for `bf16-none`). Full per-run metrics, confidence intervals, and server memory peaks (`36,918` to `37,564 MiB`) are in [`results/a100/report/tables.md`](results/a100/report/tables.md).

## What I measure

The target model is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) in BF16, and the FP8 copy that the Qwen team publishes ([Qwen3-8B-FP8](https://huggingface.co/Qwen/Qwen3-8B-FP8)). Thinking is switched off in the chat template.

Three ways to draft, each with 3 draft tokens per step in the main matrix:

| Method | Drafter | What it costs per step |
|---|---|---|
| n-gram | Looks up the last tokens in the prompt and in the text so far, and proposes what followed them there. | Almost nothing. It only proposes when it finds a match. |
| Draft model | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). Same tokenizer as the target. | Three small forward passes. |
| EAGLE-3 | [RedHatAI/Qwen3-8B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), a one-layer head that reads hidden states of the target. Trained for 3 draft tokens. | Three passes of one layer. |

Two workloads:

| Workload | Prompts | Answer limit | Why |
|---|---|---|---|
| Spider | All 1034 questions of the dev set, as text-to-SQL with the database schema in the prompt. Same prompt and scoring as in [sql-under-compression](https://github.com/zuhalsicim/sql-under-compression). | 256 tokens | Short answers that copy names from the prompt. Good for n-gram. Correctness can be checked by running the SQL. |
| MT-Bench | The first turn of all 80 questions, 10 in each of 8 categories. | 512 tokens | Longer free text. The chat set of the LK losses paper and of the EAGLE papers. |

Four loads: 1, 8, 32 and 128 requests in flight. When one request ends, the next starts, so the load stays constant (a closed loop). At a high load a run needs enough requests to stay at that load, so a workload with fewer than three prompts per slot is sent again (MT-Bench at 32 and 128). The copies give a free check: the same prompt in the same run should give the same output.

Every request is decoded greedily: temperature 0, the most likely token every time. The seed is fixed.

## How

`sdload/runner.py` starts `vllm serve` for one configuration, sends a few short warm-up requests, and then runs each workload at each load with its own client (`sdload/client.py`, standard library only). The client streams every answer and records when the first token came, when every later piece came, the token ids (`return_token_ids`), and the length. Before and after each run it reads vLLM's counters at `/metrics`, so the acceptance numbers belong to that run alone.

From that:

- Output tokens per second is all generated tokens of a run divided by its wall time.
- The speedup is that number divided by the same number without speculation, same precision, same workload, same load.
- The paired latency speedup compares the same request with and without speculation, and gives a bootstrap interval for its median.
- Acceptance rate is accepted draft tokens divided by drafted tokens. Mean acceptance length is 1 plus accepted tokens per draft. The 1 is the token the target adds itself after checking. This is the same quantity as the τ of the LK losses paper.
- At load 1 the client also counts tokens per streamed piece. There every piece is one engine step, so this is a second, independent measure of how many tokens one step gives.

The lossless check compares every output with the output without speculation, token id by token id, at the same load. The same comparison runs between loads without speculation (1 against 8, 32 and 128) and between two identical runs, which shows how much the outputs move without any speculation at all. Every Spider answer is also scored by running its SQL. Where two outputs split, the repeat run asks the model for the logprobs of both tokens at that position. A gap close to zero means the two tokens were nearly tied, and a tiny difference in arithmetic could flip them.

Prefix caching is off, so no run is faster because an earlier one left its prompts in the cache.

If time is left, the run also does these extras:

- The BF16 and the FP8 baseline again, to see how much each repeats itself, plus the logprob check above.
- vLLM's batch-invariant mode (`VLLM_BATCH_INVARIANT=1`), with and without EAGLE-3. If outputs differ only because batches differ, this mode should make them equal.
- 1 and 5 draft tokens for EAGLE-3 and the draft model.
- Optional, with a Hugging Face token for Llama 3.1: two public EAGLE-3 heads for Llama-3.1-8B-Instruct at 7 draft tokens, one trained with LK losses ([nebius/EAGLE3-Llama-3.1-8B-Instruct](https://huggingface.co/nebius/EAGLE3-Llama-3.1-8B-Instruct)) and one from the EAGLE authors ([yuhuili/EAGLE3-LLaMA3.1-Instruct-8B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B)). The question is whether a higher acceptance length at one request still shows at 32 and 128.

## Why these choices

The [LK losses paper](https://arxiv.org/abs/2602.23881) (Samarin et al., ICML 2026) trains drafters to raise the acceptance rate directly, instead of the KL divergence. It reports acceptance length for EAGLE-3, MEDUSA, MLP speculators and MTP heads, and its speed numbers are for one request at a time. A serving system never runs one request at a time. So I wanted the next number: how much of a given acceptance length is left as throughput when the GPU is shared.

Qwen3-8B fits one 40 GB or 80 GB datacenter GPU with room for a large KV cache (`70,176` to `183,584` tokens across all setups on an A100-SXM4-40GB), has a draft model with the same tokenizer, and has a public EAGLE-3 head that is not gated. Its FP8 copy comes from the same team. Llama 3.1 would allow the LK head, but it needs a licence click, so it is optional.

## Limits

- One GPU (`NVIDIA A100-SXM4-40GB`, `sm_80`), one model family (`Qwen3-8B`), one vLLM version (`0.33.0`). On Hopper (`H100`, `sm_90`) or Ada/Blackwell GPUs with native FP8 Tensor Cores, FP8 prefill and high-concurrency throughput will scale further than A100's W8A16 Marlin path. Another scheduler or kernel can move each cell's crossover on its own.
- Measured loads in the core matrix are 1, 8, 32, and 128 requests in flight, and extra sweeps ran subsets of those loads (for example, `bf16-eagle3-k5` on MT-Bench was measured only at `1` and `128`, with no interior `8` or `32`, so its `about 48 in flight` figure is a two-endpoint log interpolation). "About 112" is not a measured load and not a crossover for the study. It is the log-interpolated point where output-token speedup falls through 1.0 for one cell only: Qwen3-8B BF16, EAGLE-3, 3 draft tokens, MT-Bench (about 127 on Spider for that same drafter). Crossover labels track output-token throughput speedup, not paired per-request latency: on Spider at load 128, `bf16-eagle3-k1` (`1.02x` throughput) and `bf16-eagle3-k3-batchinv` (`1.03x` throughput) already have paired per-request latency below `1.0` (`0.9959`, 95% CI `0.9915` to `0.9997`, and `0.96`, 95% CI `0.95` to `0.98`). FP8 EAGLE-3 with 3 draft tokens crosses earlier (about 50 on MT-Bench, about 28 on Spider). A standalone Qwen3-0.6B draft is slower than the same-precision baseline at every measured load.
- Temperature 0 only. Greedy decoding accepts a draft only if it is exactly the target's top token. The LK paper's main setting is temperature 1, where acceptance works differently.
- 3 draft tokens in the main matrix. The best draft length depends on the cell, as shown by the `k = 1` and `k = 5` EAGLE-3 sweeps (`k = 1` is still ahead in output-token throughput at 128, whereas `k = 3` and `k = 5` cross below `1.0x` on the default-kernel cells; `bf16-eagle3-k3-batchinv` on Spider stays at `1.03x` throughput at 128 while paired per-request latency is `0.96`).
- MT-Bench first turns only. The second turn would need the model's own first answer in the prompt.
- Client-side streamed pieces are only a step-yield check at load 1, because at loads above 1 the server may merge streamed chunks. (On vLLM `0.33.0`, `/metrics` and client-side tokens per piece agreed at load 1 for n-gram as well: `1.16` on MT-Bench and `1.08` on Spider.)
- Spider is from 2018 and very probably in the training data of the model. Accuracy here is for comparing runs, not a measure of SQL skill.
- The cost per million tokens assumes the GPU serves at the measured rate for the whole hour.

## How to run it

Without a GPU, the whole pipeline runs against a mock engine. It speaks the same API as vLLM and imitates speculation with a toy cost model. Its numbers mean nothing; it exists so that every script from the client to the charts is tested before GPU time costs money.

```
pip install -r requirements-dev.txt
pytest
bash run/dry_run.sh
```

GitHub Actions runs the tests, a shell check and the dry run on every push. A second workflow, started by hand, runs the pinned vLLM on a CPU with Qwen3-0.6B to check the flags, the streamed token ids, the counters and the logprob answer against the real server.

On the GPU machine (Ubuntu 24.04 with NVIDIA driver 580 or newer, one H100), from a PC with Git Bash:

```
bash run/push.sh <user> <ip>      # copies the code, then runs setup.sh and run_all.sh in tmux
bash run/watch.sh <user> <ip>     # follows the log
bash run/collect.sh <user> <ip>   # copies the results home
```

`run/setup.sh` checks the GPU and the driver, installs vLLM 0.33.0, downloads every model at a fixed revision, checks Spider and MT-Bench against their SHA-256, records the machine in `env.json`, and checks every vLLM flag the run uses against `vllm serve --help`.

`run/run_all.sh` prints the plan with an estimated time for every step, runs the matrix, logs GPU memory every 2 seconds, scores Spider and writes the report. Before every step it checks whether the step can end before the deadline; if not, it skips it. The estimates are corrected by the steps that already ran. The deadline counts from when the VM booted. At the deadline the VM stops itself through the Nebius API if a service account is attached to it. A `shutdown` inside the VM does not stop the billing on Nebius, so the API stop matters.

## Files

| File | What it does |
|---|---|
| `sdload/settings.py` | Every fixed choice: vLLM version, models and revisions, data and checksums, loads, draft lengths. |
| `sdload/matrix.py` | Which server configurations run, in which order, with which workloads and loads, and the time estimates. |
| `sdload/runner.py` | Starts and stops the servers, runs the matrix, keeps the budget, and runs the logprob check. |
| `sdload/client.py` | The load generator and streaming client. |
| `sdload/metrics.py` | Reads vLLM's speculative-decoding counters and server log. |
| `sdload/compare.py` | Compares two runs token by token. |
| `sdload/workloads.py` | Builds the Spider and MT-Bench prompts. |
| `sdload/sql.py`, `sdload/score.py` | Execution accuracy, with the code of sql-under-compression. |
| `sdload/stats.py`, `sdload/cost.py` | Percentiles, bootstrap, sign test, crossover point; cost per million tokens. |
| `sdload/schema.py` | The format of a result file, checked when it is written and when it is read. |
| `sdload/analyze.py`, `sdload/svgplot.py` | Tables, charts and `summary.json` from the result files. |
| `sdload/budget.py` | Will the next step end before the deadline? |
| `sdload/mock_server.py`, `sdload/fixtures.py`, `sdload/toytokenizer.py` | The dry run without a GPU. |
| `sdload/envinfo.py`, `sdload/fetch.py`, `sdload/smoke.py` | Machine record and flag check, downloads, the CPU smoke test. |
| `run/` | The scripts for the GPU machine and for the PC. |
| `tests/` | Unit tests and the end-to-end test against the mock engine. |

## A different machine, not the A100 result

[`results/rx6950xt/`](results/rx6950xt/README.md) holds separate llama.cpp measurements on an AMD Radeon RX 6950 XT. One is a ROCm SmolLM2 run (360M target, 135M draft, draft length 4): `284.79` timed decode tokens/s across `4` forced `64`-token completions (`252` timed decode tokens in `884.876` ms under llama.cpp's `predicted_n - 1` decode timing convention; [`results/rx6950xt/replay.py`](results/rx6950xt/replay.py) replays the same `/completion` request parameters). [`results/rx6950xt/qwen3-vulkan-b13072.json`](results/rx6950xt/qwen3-vulkan-b13072.json) is llama.cpp Vulkan build b13072 on `Vulkan0` (the RX 6950 XT): Qwen3-8B Q4_K_M alone at 97.72 tokens/s, and the same target with Qwen3-0.6B Q4_K_M as a draft of length 3 at 101.41 tokens/s. [`results/rx6950xt/qwen3-rocm.json`](results/rx6950xt/qwen3-rocm.json) is llama.cpp ROCm build 12966 on `ROCm1` (the RX 6950 XT): Qwen3-8B Q4_K_M alone at 94.88 tokens/s, and the same target with Qwen3-0.6B Q4_K_M as a draft of length 3 at 143.34 tokens/s. None of these is a vLLM 0.33.0 run, and none is the A100 result in `results/a100/`.

## Sources and licences

- Code in this repository: MIT, see `LICENSE`.
- Qwen3-8B, Qwen3-8B-FP8 and Qwen3-0.6B by the Qwen team, Apache-2.0, not gated.
- RedHatAI/Qwen3-8B-speculator.eagle3 by Red Hat, Apache-2.0, not gated.
- Spider by Yu et al., 2018 (<https://arxiv.org/abs/1809.08887>), CC BY-SA 4.0. Downloaded from [`xlangai/spider`](https://huggingface.co/datasets/xlangai/spider), revision `6232cc3f`, file `data/spider.zip`.
- MT-Bench questions by Zheng et al., 2023 (<https://arxiv.org/abs/2306.05685>), from [lm-sys/FastChat](https://github.com/lm-sys/FastChat), commit `587d5cfa`, Apache-2.0.
- Optional: Llama-3.1-8B-Instruct by Meta, Llama 3.1 Community License, gated. nebius/EAGLE3-Llama-3.1-8B-Instruct, CC BY 4.0 and the Llama 3.1 licence. yuhuili/EAGLE3-LLaMA3.1-Instruct-8B, Apache-2.0.
- vLLM, Apache-2.0.

This repository contains no data and no model files. Result files hold the answers of the model, not the questions.
