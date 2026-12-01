"""A smoke test against the real vLLM of the pinned version, on a CPU, with a tiny model.

    python -m sdload.smoke --out results/cpu-smoke

It runs the same code as the GPU run (command builder, client, counters,
comparison, logprob query) against `vllm serve` with Qwen3-0.6B, once without
speculation, once with n-gram and once with Qwen3-0.6B drafting for itself.
A model that drafts for itself should have almost every draft accepted.
It checks the plumbing, not speed: the numbers mean nothing for an H100.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from sdload import client, fixtures, matrix, settings
from sdload.compare import compare_runs
from sdload.metrics import acceptance
from sdload.runner import Server, measure, write_json
from sdload.workloads import build_workload, load_mtbench, load_spider

# bfloat16, a small KV cache and no compilation, so that two copies of the model fit in the
# 7 GB of a GitHub machine (with torch.compile the machine ran out of memory and was stopped).
CPU_ARGS = ["--dtype", "bfloat16", "--max-model-len", "2048", "--enforce-eager"]


def tiny_configs() -> list[matrix.ServerConfig]:
    runs = [("spider", 1), ("spider", 2)]
    return [
        matrix.ServerConfig(
            name="cpu-none", precision="bf16", method="none", k=0, target=settings.DRAFT, runs=runs, tier="smoke"
        ),
        matrix.ServerConfig(
            name="cpu-self-draft-k3",
            precision="bf16",
            method="draft_model",
            k=3,
            target=settings.DRAFT,
            draft=settings.DRAFT,
            runs=runs,
            tier="smoke",
        ),
        matrix.ServerConfig(
            name="cpu-ngram-k3", precision="bf16", method="ngram", k=3, target=settings.DRAFT, runs=runs, tier="smoke"
        ),
    ]


async def logprob_probe(port: int, prompt_ids: list[int]) -> dict[str, Any]:
    payload = {
        "model": settings.SERVED_MODEL_NAME,
        "prompt": prompt_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 5,
        "return_tokens_as_token_ids": True,
        "return_token_ids": True,
    }
    status, body = await client.fetch("127.0.0.1", port, "/v1/completions", payload, timeout=300)
    answer: dict[str, Any] = (
        dict(json.loads(body)) if status == 200 else {"status": status, "body": body[:500].decode("utf-8", "replace")}
    )
    return answer


async def run_one(
    config: matrix.ServerConfig, workload: dict[str, Any], out: Path, port: int, report: dict[str, Any]
) -> None:
    server = Server(config, "vllm", out, port, 1.0)
    server.command = server.command + CPU_ARGS
    entry: dict[str, Any] = {"command": server.command}
    report[config.name] = entry
    server.start()
    try:
        entry["ready_after_s"] = await client.wait_healthy("127.0.0.1", port, 1200, server.alive)
        for _, concurrency in config.runs:
            small = dict(workload, max_tokens=24)
            document = await measure(server, small, concurrency, {}, 1800, 1.0, 1.0)
            write_json(out / "runs" / f"{document['run_id']}.json", document)
            records = document["requests"]
            entry[f"c{concurrency}"] = {
                "requests": len(records),
                "errors": [r["error"] for r in records if r["error"]][:3],
                "token_ids_present": all(r["token_ids"] is not None for r in records if not r["error"]),
                "token_ids_match_usage": all(
                    len(r["token_ids"] or []) == r["completion_tokens"] for r in records if not r["error"]
                ),
                "spec_counters": document["spec_counters"],
                "acceptance": acceptance(document["spec_counters"]),
                "sample_text": records[0]["text"][:120],
            }
        if config.method == "none":
            entry["logprob_probe"] = await logprob_probe(port, workload["items"][0]["prompt_token_ids"])
    except Exception as error:
        entry["error"] = f"{type(error).__name__}: {error}"
    finally:
        server.stop()
        entry["log_tail"] = server.log_text()[-3000:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results/cpu-smoke"))
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args(argv)

    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    snapshot_download(settings.DRAFT["id"], revision=settings.DRAFT["revision"])
    tokenizer = AutoTokenizer.from_pretrained(settings.DRAFT["id"], revision=settings.DRAFT["revision"])

    data = args.out / "data"
    fixtures.make(data)
    items = load_spider(data / "spider")[:4] + load_mtbench(data / "mtbench" / "question.jsonl")[:1]
    workload = build_workload("spider", items, 24, "fixtures", tokenizer)

    report: dict[str, Any] = {"vllm_flags": matrix.VLLM_FLAGS}
    for config in tiny_configs():
        asyncio.run(run_one(config, workload, args.out, args.port, report))
        write_json(args.out / "smoke_report.json", report)  # kept even if a later server takes the machine down
        summary = {k: v for k, v in report[config.name].items() if k not in ("log_tail", "command")}
        print(config.name, json.dumps(summary, default=str)[:4000], flush=True)

    # Same tokens with and without speculation?
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (args.out / "runs").glob("*.json")}
    report["comparisons"] = []
    for name in ("cpu-ngram-k3", "cpu-self-draft-k3"):
        for load in (1, 2):
            a, b = runs.get(f"cpu-none__spider__c{load}"), runs.get(f"{name}__spider__c{load}")
            if a and b:
                result = compare_runs(a, b)
                result.pop("divergences")
                report["comparisons"].append(result)
    write_json(args.out / "smoke_report.json", report)

    problems = []
    for name in ("cpu-none", "cpu-ngram-k3", "cpu-self-draft-k3"):
        entry = report.get(name, {})
        if "error" in entry:
            problems.append(f"{name}: {entry['error']}")
            continue
        for load_key in ("c1", "c2"):
            result = entry.get(load_key, {})
            if result.get("errors"):
                problems.append(f"{name} {load_key}: request errors {result['errors']}")
            if not result.get("token_ids_present"):
                problems.append(f"{name} {load_key}: no token ids in the stream")
            if name != "cpu-none" and not result.get("spec_counters"):
                problems.append(f"{name} {load_key}: no speculative-decoding counters at /metrics")
    print(json.dumps({k: v for k, v in report.items() if k != "vllm_flags"}, indent=1, default=str)[:20000])
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
