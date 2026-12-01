# Decisions

Each entry records what was chosen, why, and what was rejected.

## Closed-loop concurrency and disabled prefix caching

`sdload/client.py` keeps `concurrency` requests in flight (`1`, `8`, `32`, `128`): as soon as one streaming completion finishes, the worker sends the next prompt. Every `vllm serve` configuration disables prefix caching (`--disable-prefix-caching`) and sets an explicit `--max-num-batched-tokens 8192` so shared Spider database schemas do not warm the KV cache across runs and vLLM does not silently shrink the step token budget when speculation is enabled. Rejected: open-loop Poisson arrivals (which mix queueing blow-up above saturation with steady-state GPU throughput) and leaving prefix caching at vLLM's default.

## Independent client-side and Prometheus acceptance accounting

Mean acceptance length is measured from vLLM's `/metrics` Prometheus counter deltas before and after each run (`1 + accepted_tokens / drafts`), and cross-checked at concurrency `1` against streamed chunk token counts on the client (`decode_tokens_per_step`). Because vLLM's n-gram proposer increments `num_drafts` only on steps where a prompt suffix matched, the `/metrics` counter overstates effective tokens per engine step whenever n-gram misses; the client-side streamed-chunk counter exposes the true step yield at concurrency `1`. Rejected: trusting `/metrics` alone for n-gram speculation.

## Token-level losslessness vs floating-point tie breaks

Greedy speculative decoding (`temperature = 0`) is mathematically lossless in exact arithmetic, yet batch-size changes shift FP16/BF16/FP8 GEMM reduction orders. `sdload/compare.py` compares output `token_ids` against the non-speculative baseline at the same load, between loads (`c1` vs `c8`/`c32`/`c128`), and across repeat runs; `sdload/runner.py:diagnose` then queries top-20 logprobs on the shared prefix of every divergence to verify whether splits occur only at near-tied logits (`margin < 0.01`) and tests `VLLM_BATCH_INVARIANT=1` as a control. Rejected: text-only string comparison, which hides retokenization splits and gives no root cause when two runs diverge.

## Boot-anchored cloud billing guard on rented H100 instances

Cloud GPU billing starts at VM boot and continues across guest `shutdown -h` on Nebius (which treats guest halts as crashes and restarts or keeps billing). `run/guard.sh` anchors the wall-clock deadline to `uptime -s`, reserves the final window for archiving results, adaptive-scales step time estimates by the median `actual / estimated` ratio in `sdload/budget.py`, and triggers `nebius compute instance stop` via `systemd-run` before falling back to guest halt. Rejected: `shutdown -h` alone or uncalibrated static time estimates.

## Tooling and module boundaries

`ruff`, `mypy --strict` (`sdload/py.typed`), `vulture`, `import-linter` (five-layer architecture from `smoke` and CLI runners down to zero-import leaf modules), `shellcheck`, `pytest`, and a full mock-engine dry run (`run/dry_run.sh`) run in CI on every push and pull request. Rejected: leaving the benchmark harness untyped until paying for H100 hours.
