# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Run the matrix: start each server, send each workload at each load, save one result file per run.

    python -m sdload.runner --engine vllm --results results/h100 --data data --deadline-epoch 1764000000
    python -m sdload.runner --engine mock --results results/dry --data tests/fixtures/data --budget-minutes 30
    python -m sdload.runner --list

The runner can be stopped and started again: a run whose result file exists
and passes the schema check is not repeated.
"""

import argparse
import asyncio
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from sdload import client, matrix, metrics, settings
from sdload.budget import Budget
from sdload.compare import compare_runs, match_key
from sdload.schema import SCHEMA_VERSION, SchemaError, validate_run
from sdload.workloads import build_workload, load_mtbench, load_spider, load_workload, requests_for, save_workload

HOST = "127.0.0.1"


def now_text() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def say(message: str) -> None:
    print(f"[{dt.datetime.now(dt.UTC).strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def log_event(results: Path, **event: Any) -> None:
    with open(results / "timeline.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now_text(), **event}) + "\n")


def tokenizer_for(engine: str, family: str) -> Any:
    if engine == "mock":
        from sdload.toytokenizer import ToyTokenizer  # noqa: PLC0415

        return ToyTokenizer()
    from transformers import AutoTokenizer  # noqa: PLC0415

    model = settings.TARGET if family == "qwen3" else settings.LLAMA_TARGET
    return AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])


def prepare_workloads(
    results: Path, data: Path, engine: str, families: set[str], limit: int | None
) -> dict[str, dict[str, Any]]:
    """Build the workload files once, then always read them back from disk."""
    workloads: dict[str, dict[str, Any]] = {}
    for family in sorted(families):
        names = matrix.QWEN_WORKLOADS if family == "qwen3" else ["mtbench"]
        tokenizer = None
        for name in names:
            file_name = matrix.workload_file_name(name, family)
            path = results / "workloads" / f"{file_name}.json"
            if not path.exists():
                tokenizer = tokenizer or tokenizer_for(engine, family)
                if name == "spider":
                    items = load_spider(data / "spider")
                    workload = build_workload(
                        file_name,
                        items,
                        settings.SPIDER_MAX_TOKENS,
                        "Spider dev set (xlangai/spider, data/spider.zip)",
                        tokenizer,
                        limit,
                    )
                else:
                    items = load_mtbench(data / "mtbench" / "question.jsonl")
                    workload = build_workload(
                        file_name,
                        items,
                        settings.CHAT_MAX_TOKENS,
                        "MT-Bench first turns (lm-sys/FastChat)",
                        tokenizer,
                        limit,
                    )
                save_workload(workload, path)
                say(f"built workload {file_name}: {len(workload['items'])} prompts")
            workloads[file_name] = load_workload(path)
    return workloads


class Server:
    def __init__(self, config: matrix.ServerConfig, engine: str, results: Path, port: int, time_scale: float) -> None:
        self.config = config
        self.engine = engine
        self.port = port
        self.log_path = results / "servers" / f"{config.name}.log"
        if engine == "vllm":
            self.command = matrix.vllm_command(config, port)
        else:
            self.command = matrix.mock_command(config, port, sys.executable, time_scale)
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update(self.config.env)
        if self.engine == "vllm":
            env.setdefault("HF_HUB_OFFLINE", "1")  # everything was downloaded in setup
        with open(self.log_path, "a", encoding="utf-8") as header:
            header.write(f"\n=== {now_text()} {' '.join(self.command)}\n")
        log = open(self.log_path, "ab")  # noqa: SIM115
        kwargs: dict[str, Any] = (
            {"start_new_session": True}
            if os.name == "posix"
            else {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        )
        self.process = subprocess.Popen(
            self.command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=Path(__file__).resolve().parent.parent,
            **kwargs,
        )
        log.close()

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self) -> int | None:
        if self.process is None:
            return None
        if self.alive():
            killpg = getattr(os, "killpg", None)
            sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
            if os.name == "posix" and killpg is not None:
                killpg(self.process.pid, signal.SIGTERM)
            else:
                self.process.terminate()
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                if os.name == "posix" and killpg is not None:
                    killpg(self.process.pid, sigkill)
                else:
                    self.process.kill()
                self.process.wait(timeout=30)
        if self.engine == "vllm":
            wait_for_gpu_memory_release()
        return self.process.returncode

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""


def wait_for_gpu_memory_release(limit_mib: int = 1500, timeout: float = 120) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout
            if out.strip() and max(int(v) for v in out.split()) < limit_mib:
                return
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return
        time.sleep(3)
    say(f"warning: GPU memory still above {limit_mib} MiB after {timeout:.0f} s")


async def scrape_spec_counters(port: int) -> dict[str, Any] | None:
    try:
        status, body = await client.fetch(HOST, port, "/metrics", timeout=30)
    except (OSError, TimeoutError, client.HttpError):
        return None
    if status != 200:
        return None
    return metrics.spec_counters(body.decode("utf-8", errors="replace"))


def run_path(results: Path, run_id: str) -> Path:
    return results / "runs" / f"{run_id}.json"


def run_is_done(results: Path, run_id: str) -> bool:
    path = run_path(results, run_id)
    if not path.exists():
        return False
    try:
        validate_run(json.loads(path.read_text(encoding="utf-8")))
        return True
    except (SchemaError, json.JSONDecodeError, KeyError):
        return False


async def measure(
    server: Server,
    workload: dict[str, Any],
    concurrency: int,
    versions: dict[str, Any],
    timeout: float,
    estimate: float,
    correction: float,
) -> dict[str, Any]:
    config = server.config
    requests = requests_for(workload, concurrency)
    before = await scrape_spec_counters(server.port)
    started = now_text()
    last_report = [time.time()]

    def progress(done: int, total: int) -> None:
        if time.time() - last_report[0] > 30 or done == total:
            last_report[0] = time.time()
            say(f"    {done}/{total} requests")

    records, wall = await asyncio.wait_for(
        client.run_load(
            HOST,
            server.port,
            requests,
            concurrency,
            settings.SERVED_MODEL_NAME,
            config.stop_token_ids(),
            settings.SEED,
            settings.TEMPERATURE,
            progress=progress,
        ),
        timeout,
    )
    after = await scrape_spec_counters(server.port)
    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": matrix.run_id(config, workload_base(workload["name"]), concurrency),
        "engine": server.engine,
        "server": config.describe() | {"command": server.command},
        "workload": {
            "name": workload["name"],
            "max_tokens": workload["max_tokens"],
            "prompts": len(workload["items"]),
            "requests": len(requests),
            "source": workload["source"],
        },
        "concurrency": concurrency,
        "started_at": started,
        "finished_at": now_text(),
        "wall_seconds": wall,
        "requests": records,
        "spec_counters": metrics.counter_delta(before, after) if config.method != "none" else None,
        "versions": versions,
        "estimate_minutes": estimate,
        "budget_correction": correction,
    }
    return validate_run(document)


def workload_base(name: str) -> str:
    return name.split("-", maxsplit=1)[0]


def collect_divergences(results: Path, precision: str, family: str, limit: int = 2000) -> list[dict[str, Any]]:
    """Every place where a run of this precision left the baseline, with the shared prefix."""
    runs: dict[str, dict[str, Any]] = {}
    for path in sorted((results / "runs").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        server = document["server"]
        if server["precision"] != precision or server.get("family", "qwen3") != family:
            continue
        if server["env"]:
            continue
        runs[document["run_id"]] = document
    baseline_name = f"{precision}-none" if family == "qwen3" else "llama-none"
    pairs = []
    for run_id, document in runs.items():
        name, workload, load = run_id.split("__")
        if name == baseline_name:
            # The baseline against itself at load 1: does the load alone change the output?
            single = runs.get(f"{baseline_name}__{workload}__c1")
            if single is not None and load != "c1":
                pairs.append((single, document))
            continue
        base = runs.get(f"{baseline_name}__{workload}__{load}")
        if base is not None:
            pairs.append((base, document))
    found: list[dict[str, Any]] = []
    seen: set[tuple[Any, tuple[Any, ...]]] = set()
    for base, document in pairs:
        run_id = document["run_id"]
        workload = run_id.split("__")[1]
        comparison = compare_runs(base, document)
        if comparison["unit"] != "tokens":
            continue
        base_by_id = {match_key(r): r for r in base["requests"]}
        for divergence in comparison["divergences"]:
            record = base_by_id[divergence["id"]]
            position = divergence["position"]
            key = (record["item_id"], tuple(record["token_ids"][:position]))
            if key in seen or divergence["token_a"] is None or divergence["token_b"] is None:
                continue
            seen.add(key)
            found.append(
                {
                    "run_a": base["run_id"],
                    "run_b": run_id,
                    "id": divergence["id"],
                    "item_id": record["item_id"],
                    "workload": workload,
                    "position": position,
                    "prefix": record["token_ids"][:position],
                    "token_a": divergence["token_a"],
                    "token_b": divergence["token_b"],
                }
            )
            if len(found) >= limit:
                return found
    return found


async def diagnose(server: Server, workloads: dict[str, dict[str, Any]], results: Path) -> None:
    """Ask the baseline how close its top two tokens were where the outputs split."""
    config = server.config
    divergences = collect_divergences(results, config.precision, config.family)
    say(f"  diagnosing {len(divergences)} divergences")
    items = {}
    for workload in workloads.values():
        for item in workload["items"]:
            items[item["id"]] = item
    answers = []
    for divergence in divergences:
        item = items[divergence["item_id"]]
        if item["prompt_token_ids"] is None:
            continue
        payload = {
            "model": settings.SERVED_MODEL_NAME,
            "prompt": item["prompt_token_ids"] + divergence["prefix"],
            "max_tokens": 1,
            "temperature": 0.0,
            "seed": settings.SEED,
            "logprobs": 20,
            "return_tokens_as_token_ids": True,
            "return_token_ids": True,
        }
        try:
            status, body = await client.fetch(HOST, server.port, "/v1/completions", payload, timeout=120)
            answer = json.loads(body) if status == 200 else {"error": f"HTTP {status}"}
        except (OSError, TimeoutError, client.HttpError, json.JSONDecodeError) as error:
            answer = {"error": str(error)}
        answers.append(divergence_summary(divergence, answer))
    write_json(results / "diagnose" / f"{config.name}.json", {"server": config.name, "items": answers})


def divergence_summary(divergence: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    """The logprobs of both tokens at the split, if the answer has them."""
    out: dict[str, Any] = {
        key: divergence[key] for key in ("run_a", "run_b", "id", "workload", "position", "token_a", "token_b")
    }
    out["error"] = answer.get("error")
    try:
        top = answer["choices"][0]["logprobs"]["top_logprobs"][0]
    except (KeyError, IndexError, TypeError):
        out["error"] = out["error"] or "no logprobs in the answer"
        return out
    by_id = {}
    for token, value in top.items():
        if token.startswith("token_id:"):
            by_id[int(token.split(":", 1)[1])] = value
    out["logprob_a"] = by_id.get(divergence["token_a"])
    out["logprob_b"] = by_id.get(divergence["token_b"])
    ordered = sorted(top.values(), reverse=True)
    out["top_gap"] = ordered[0] - ordered[1] if len(ordered) > 1 else None
    out["now_chosen"] = answer["choices"][0].get("token_ids", [None])[0]
    if out["logprob_a"] is not None and out["logprob_b"] is not None:
        out["margin"] = abs(out["logprob_a"] - out["logprob_b"])
    return out


def server_plan(
    config: matrix.ServerConfig, results: Path, workloads: dict[str, dict[str, Any]]
) -> list[tuple[str, str, int, float, bool]]:
    plan = []
    for workload_name, concurrency in config.runs:
        key = matrix.workload_file_name(workload_name, config.family)
        if key not in workloads:
            continue
        run_id = matrix.run_id(config, workload_name, concurrency)
        prompts = len(workloads[key]["items"])
        estimate = matrix.estimate_run_minutes(config, workload_name, prompts, concurrency)
        plan.append((run_id, key, concurrency, estimate, run_is_done(results, run_id)))
    return plan


async def run_config(
    config: matrix.ServerConfig,
    engine: str,
    results: Path,
    workloads: dict[str, dict[str, Any]],
    budget: Budget,
    versions: dict[str, Any],
    port: int,
    time_scale: float,
    first: bool,
) -> bool:
    plan = server_plan(config, results, workloads)
    todo = [step for step in plan if not step[4]]
    if not todo and not config.diagnose:
        say(f"{config.name}: all runs done already")
        return first
    start_estimate = matrix.estimate_start_minutes(config, first)
    total = start_estimate + sum(step[3] for step in todo)
    say(
        f"NEXT {config.name} ({config.tier}): about {budget.corrected(total):.0f} min for {len(todo)} runs, "
        f"{budget.minutes_left():.0f} min left before the reserve"
    )
    if not budget.can_start(start_estimate + (todo[0][3] if todo else 1.0)):
        say(f"  skipped: not enough time left for {config.name}")
        log_event(results, step=config.name, status="skipped", reason="budget")
        return first
    server = Server(config, engine, results, port, time_scale)
    status: dict[str, Any] = {"config": config.describe(), "command": server.command, "started_at": now_text()}
    began = time.time()
    server.start()
    try:
        health_timeout = 1500 if engine == "vllm" else 60
        status["healthy_after_s"] = await client.wait_healthy(HOST, port, health_timeout, server.alive)
        budget.record(start_estimate, status["healthy_after_s"] / 60)
        say(f"  server ready after {status['healthy_after_s']:.0f} s")
        await warm_up(server, workloads[todo[0][1]] if todo else next(iter(workloads.values())))
        for run_id, key, concurrency, estimate, _ in todo:
            if not budget.can_start(estimate):
                say(
                    f"  skip {run_id}: about {budget.corrected(estimate):.1f} min, {budget.minutes_left():.0f} min left"
                )
                log_event(results, step=run_id, status="skipped", reason="budget")
                continue
            say(f"  RUN {run_id}: about {budget.corrected(estimate):.1f} min")
            run_began = time.time()
            try:
                document = await measure(
                    server,
                    workloads[key],
                    concurrency,
                    versions,
                    budget.timeout_seconds(estimate),
                    estimate,
                    budget.correction(),
                )
            except (TimeoutError, SchemaError, RuntimeError) as error:
                say(f"  FAILED {run_id}: {type(error).__name__}: {error}")
                log_event(results, step=run_id, status="failed", error=str(error))
                if not server.alive():
                    raise RuntimeError("server died") from error
                continue
            minutes = (time.time() - run_began) / 60
            budget.record(estimate, minutes)
            write_json(run_path(results, run_id), document)
            errors = sum(1 for r in document["requests"] if r["error"])
            tokens = sum(r["completion_tokens"] or 0 for r in document["requests"])
            say(
                f"  done {run_id} in {minutes:.1f} min: {tokens / document['wall_seconds']:.0f} output tokens/s, "
                f"{errors} failed requests"
            )
            log_event(results, step=run_id, status="done", minutes=minutes, estimate=estimate)
        if config.diagnose:
            await diagnose(server, workloads, results)
        status["status"] = "ok"
    except Exception as error:  # noqa: BLE001  one broken configuration must not end the whole matrix
        status["status"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        say(f"  {config.name} FAILED: {status['error']} (see {server.log_path})")
    finally:
        status["exit_code"] = server.stop()
        status["stopped_at"] = now_text()
        status["minutes"] = (time.time() - began) / 60
        status.update(metrics.server_log_facts(server.log_text()))
        write_json(results / "servers" / f"{config.name}.json", status)
        log_event(results, step=config.name, status=status["status"], minutes=status["minutes"])
    return False


async def warm_up(server: Server, workload: dict[str, Any]) -> None:
    """A few short requests so that lazy start-up work does not land in the first measurement."""
    requests = [dict(r, max_tokens=16) for r in requests_for(workload, 1)[:8]]
    await client.run_load(
        HOST,
        server.port,
        requests,
        8,
        settings.SERVED_MODEL_NAME,
        server.config.stop_token_ids(),
        settings.SEED,
        settings.TEMPERATURE,
        request_timeout=300,
    )


def print_plan(configs: list[matrix.ServerConfig], prompts: dict[str, int]) -> float:
    total = 0.0
    first = True
    for config in configs:
        start = matrix.estimate_start_minutes(config, first)
        first = False
        runs = [(w, c, matrix.estimate_run_minutes(config, w, prompts.get(w, 80), c)) for w, c in config.runs]
        minutes = start + sum(r[2] for r in runs)
        total += minutes
        print(
            f"{config.name:28s} {config.tier:6s} {minutes:6.1f} min  (start {start:.0f}, "
            + ", ".join(f"{w} c{c} {m:.1f}" for w, c, m in runs)
            + ")"
        )
    print(f"{'total':28s} {'':6s} {total:6.1f} min = {total / 60:.2f} h")
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=["vllm", "mock"], default="vllm")
    parser.add_argument("--results", type=Path, default=Path("results/h100"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--deadline-epoch", type=float, help="stop starting new work at this time (seconds since 1970)")
    parser.add_argument("--budget-minutes", type=float, help="instead of a deadline: minutes from now")
    parser.add_argument("--reserve-minutes", type=float, default=15.0)
    parser.add_argument("--tiers", default="core,extra", help="core, extra, gated, comma-separated")
    parser.add_argument("--only", default="", help="comma-separated server configuration names")
    parser.add_argument("--limit", type=int, help="prompts per workload (dry run only)")
    parser.add_argument("--port", type=int, default=settings.PORT)
    parser.add_argument("--mock-time-scale", type=float, default=0.2)
    parser.add_argument("--list", action="store_true", help="print the plan with estimates and exit")
    parser.add_argument("--prepare-only", action="store_true", help="build the workload files and exit")
    args = parser.parse_args(argv)

    configs = matrix.full_matrix(args.tiers.split(","))
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in configs if c.name in wanted]
    if args.list:
        print_plan(configs, {"spider": 1034, "mtbench": 80})
        return
    if args.engine == "vllm" and args.limit:
        parser.error("--limit is for the dry run only")
    if args.prepare_only:
        args.results.mkdir(parents=True, exist_ok=True)
        prepare_workloads(args.results, args.data, args.engine, {c.family for c in configs}, args.limit)
        return
    if args.deadline_epoch is None and args.budget_minutes is None:
        parser.error("give --deadline-epoch or --budget-minutes")
    deadline = args.deadline_epoch if args.deadline_epoch else time.time() + args.budget_minutes * 60
    budget = Budget(deadline=deadline, reserve_minutes=args.reserve_minutes)

    results = args.results
    results.mkdir(parents=True, exist_ok=True)
    env_path = results / "env.json"
    versions = json.loads(env_path.read_text(encoding="utf-8")).get("versions", {}) if env_path.exists() else {}
    families = {c.family for c in configs}
    workloads = prepare_workloads(results, args.data, args.engine, families, args.limit)
    say(
        f"deadline {dt.datetime.fromtimestamp(deadline, tz=dt.UTC).strftime('%H:%M')} UTC, "
        f"{budget.minutes_left():.0f} min of work before the reserve of {args.reserve_minutes:.0f} min"
    )
    log_event(results, step="runner", status="start", deadline=deadline)

    first = True
    for config in configs:
        first = asyncio.run(
            run_config(
                config, args.engine, results, workloads, budget, versions, args.port, args.mock_time_scale, first
            )
        )
    log_event(results, step="runner", status="end")
    say("matrix finished")


if __name__ == "__main__":
    main()
