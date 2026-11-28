# When does speculative decoding stop paying?

Speculative decoding makes one request faster. A small drafter guesses a few tokens, and the big model checks all of them in one pass. When one request runs alone, the GPU waits on memory most of the time, so the extra checking is almost free.

Under load that changes. Many requests share the GPU, the GPU has real work to do, and every rejected guess costs compute that another request could have used. I wanted to know at what load the gain is gone, for which kind of drafter, and for which kind of text.

This repository measures it with vLLM on one NVIDIA H100.

## Results

Not measured yet. The GPU run is planned, and this section will be filled from its result files only.
`python -m sdload.analyze results/h100 --price-per-hour <price> --out report` writes every table and chart from them.

What the section will hold:

1. Output tokens per second, time to first token and latency (median and 95th percentile) at 1, 8, 32 and 128 requests in flight, with and without speculation.
2. The load at which each method stops paying, per workload.
3. Acceptance rate and mean acceptance length per method and workload, from vLLM's own counters.
4. Whether every output is the same token for token as without speculation, and execution accuracy on Spider for every run.
5. The same with FP8 weights: does the gain add up with quantization, and does acceptance change?
6. What one million output tokens cost for each setup, at the price I paid per GPU hour.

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

Qwen3-8B fits one H100 with room for a large KV cache, has a draft model with the same tokenizer, and has a public EAGLE-3 head that is not gated. Its FP8 copy comes from the same team. Llama 3.1 would allow the LK head, but it needs a licence click, so it is optional.

## Limits I know before the run

- One GPU, one model family, one vLLM version (0.33.0). Other kernels or another scheduler can move every number.
- Temperature 0 only. Greedy decoding accepts a draft only if it is exactly the target's top token. The LK paper's main setting is temperature 1, where acceptance works differently.
- 3 draft tokens in the main matrix. The best number of draft tokens depends on the load, so the extras try 1 and 5.
- MT-Bench first turns only. The second turn would need the model's own first answer in the prompt.
- For n-gram, vLLM counts only the steps where it found something to propose. Its mean acceptance length is therefore higher than its real yield per step. The tokens per streamed piece at load 1 show the real yield.
- At loads above 1, the server may merge streamed pieces, so tokens per piece is only used at load 1.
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

## Sources and licences

- Code in this repository: MIT, see `LICENSE`.
- Qwen3-8B, Qwen3-8B-FP8 and Qwen3-0.6B by the Qwen team, Apache-2.0, not gated.
- RedHatAI/Qwen3-8B-speculator.eagle3 by Red Hat, Apache-2.0, not gated.
- Spider by Yu et al., 2018 (<https://arxiv.org/abs/1809.08887>), CC BY-SA 4.0. Downloaded from [`xlangai/spider`](https://huggingface.co/datasets/xlangai/spider), revision `6232cc3f`, file `data/spider.zip`.
- MT-Bench questions by Zheng et al., 2023 (<https://arxiv.org/abs/2306.05685>), from [lm-sys/FastChat](https://github.com/lm-sys/FastChat), commit `587d5cfa`, Apache-2.0.
- Optional: Llama-3.1-8B-Instruct by Meta, Llama 3.1 Community License, gated. nebius/EAGLE3-Llama-3.1-8B-Instruct, CC BY 4.0 and the Llama 3.1 licence. yuhuili/EAGLE3-LLaMA3.1-Instruct-8B, Apache-2.0.
- vLLM, Apache-2.0.

This repository contains no data and no model files. Result files hold the answers of the model, not the questions.
