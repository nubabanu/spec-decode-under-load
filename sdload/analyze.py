# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Turn the result files into tables, plots and one summary file.

    python -m sdload.analyze results/h100 --price-per-hour 5.355 --currency USD --out report

Writes report/tables.md, report/summary.json, report/runs.csv and SVG charts.
Every number in the README comes from these files.
"""

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sdload import cost, settings, svgplot
from sdload.compare import compare_runs, match_key, repeats_agree
from sdload.metrics import acceptance
from sdload.schema import validate_run
from sdload.stats import (
    bootstrap_interval,
    crossover,
    mean_in_flight,
    median,
    percentile,
    sign_test,
    wilson_interval,
)

METHOD_NAMES = {"none": "no speculation", "ngram": "n-gram", "draft_model": "Qwen3-0.6B draft", "eagle3": "EAGLE-3"}
FAMILY_MODELS = {"qwen3": "Qwen3-8B", "llama": "Llama-3.1-8B"}
WORKLOAD_NAMES = {"mtbench": "MT-Bench", "spider": "Spider"}
HEAD_NAMES = {"lk": "LK head", "orig": "original head"}


def load_runs(results: Path) -> dict[str, dict[str, Any]]:
    runs = {}
    for path in sorted((results / "runs").glob("*.json")):
        document = validate_run(json.loads(path.read_text(encoding="utf-8")))
        runs[document["run_id"]] = document
    return runs


def load_scores(results: Path) -> dict[str, dict[str, bool]]:
    scores = {}
    for path in sorted((results / "scores").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        scores[document["run_id"]] = document["correct"]
    return scores


def decode_tokens_per_step(requests: list[dict[str, Any]]) -> float | None:
    """Tokens per streamed piece after the first one, over all requests.

    At low load every piece is one engine step, so with speculation this is
    the number of tokens one step gives. At high load the server may merge
    pieces, so the number is only read at load 1.
    """
    tokens = pieces = 0
    for record in requests:
        if record["error"] or len(record["chunk_times"]) < 2 or not record["completion_tokens"]:
            continue
        counts = record.get("chunk_tokens") or []
        first = counts[0] if counts and counts[0] is not None else 1
        tokens += record["completion_tokens"] - first
        pieces += len(record["chunk_times"]) - 1
    return tokens / pieces if pieces else None


def summarize_run(run: dict[str, Any], scores: dict[str, dict[str, bool]]) -> dict[str, Any]:
    good = [r for r in run["requests"] if not r["error"]]
    output_tokens = sum(r["completion_tokens"] or 0 for r in good)
    ttft = [r["ttft"] for r in good if r["ttft"] is not None]
    latency = [r["latency"] for r in good]
    tpot = [
        (r["latency"] - r["ttft"]) / (r["completion_tokens"] - 1)
        for r in good
        if r["ttft"] is not None and (r["completion_tokens"] or 0) > 1
    ]
    server = run["server"]
    row: dict[str, Any] = {
        "run_id": run["run_id"],
        "config": server["name"],
        "precision": server["precision"],
        "method": server["method"],
        "k": server["num_speculative_tokens"],
        "family": server.get("family", "qwen3"),
        "batch_invariant": server.get("env", {}).get("VLLM_BATCH_INVARIANT") == "1",
        "workload": run["run_id"].split("__")[1],
        "concurrency": run["concurrency"],
        "requests": len(run["requests"]),
        "failed": len(run["requests"]) - len(good),
        "output_tokens": output_tokens,
        "wall_seconds": run["wall_seconds"],
        "tokens_per_second": output_tokens / run["wall_seconds"] if run["wall_seconds"] > 0 else None,
        "requests_per_second": len(good) / run["wall_seconds"] if run["wall_seconds"] > 0 else None,
        "mean_in_flight": mean_in_flight([(r["t_start"], r["t_end"]) for r in run["requests"]]),
        "ttft_p50": percentile(ttft, 50) if ttft else None,
        "ttft_p95": percentile(ttft, 95) if ttft else None,
        "latency_p50": percentile(latency, 50) if latency else None,
        "latency_p95": percentile(latency, 95) if latency else None,
        "tpot_p50": percentile(tpot, 50) if tpot else None,
        "tpot_p95": percentile(tpot, 95) if tpot else None,
        "decode_tokens_per_step": decode_tokens_per_step(good),
        "length_stops": sum(1 for r in good if r["finish_reason"] == "length"),
    }
    spec = acceptance(run["spec_counters"])
    row["acceptance_rate"] = spec["acceptance_rate"] if spec else None
    row["mean_acceptance_length"] = spec["mean_acceptance_length"] if spec else None
    row["per_position_rate"] = spec["per_position_rate"] if spec else None
    if run["run_id"] in scores:
        correct = scores[run["run_id"]]
        row["exec_correct"] = sum(correct.values())
        row["exec_total"] = len(correct)
    return row


def baseline_name(row: dict[str, Any]) -> str:
    if row["family"] == "llama":
        return "llama-none"
    if row["batch_invariant"]:
        return f"{row['precision']}-none-batchinv"
    return f"{row['precision']}-none"


def paired_speedup(base: dict[str, Any], run: dict[str, Any]) -> dict[str, Any] | None:
    """Per request: baseline latency / this latency. Median and a bootstrap interval."""
    base_by = {match_key(r): r for r in base["requests"] if not r["error"]}
    ratios = [
        base_by[match_key(r)]["latency"] / r["latency"]
        for r in run["requests"]
        if not r["error"] and match_key(r) in base_by and r["latency"] > 0
    ]
    if len(ratios) < 5:
        return None
    low, high = bootstrap_interval(ratios, median, rounds=1000, seed=0)
    return {"median": median(ratios), "low": low, "high": high, "pairs": len(ratios)}


def cell_name(row: dict[str, Any]) -> str:
    """One matrix cell: model, precision, drafter, draft length, and workload."""
    model = FAMILY_MODELS.get(row["family"], str(row["family"]))
    precision = str(row["precision"]).upper()
    method = METHOD_NAMES.get(row["method"], str(row["method"]))
    head = next((HEAD_NAMES[token] for token in str(row.get("config", "")).split("-") if token in HEAD_NAMES), None)
    if head is not None:
        method = f"{method} ({head})"
    drafts = "1 draft token" if row["k"] == 1 else f"{row['k']} draft tokens"
    workload = WORKLOAD_NAMES.get(row["workload"], str(row["workload"]))
    parts = [f"{model} {precision}", method, drafts]
    if row.get("batch_invariant"):
        parts.append("batch-invariant")
    parts.append(workload)
    return ", ".join(parts)


def _is_two_endpoint_crossover(loads: Sequence[int], point: float | None) -> bool:
    return point is not None and len(loads) == 2 and loads[0] < point < loads[-1]


def crossover_label(cell: str, loads: Sequence[int], speedups: Sequence[float], point: float | None) -> str:
    """Name the cell in the same phrase as its crossover, so 112 cannot be read as global."""
    if speedups and all(speed <= 1 for speed in speedups):
        outcome = "never ahead"
    elif point is None:
        outcome = f"still ahead at {loads[-1]}"
    elif _is_two_endpoint_crossover(loads, point):
        outcome = f"about {point:.0f} in flight (two-endpoint log interpolation between {loads[0]} and {loads[-1]})"
    else:
        outcome = f"about {point:.0f} in flight"
    return f"{cell}: {outcome}"


def attach_speedup(rows: dict[str, dict[str, Any]]) -> None:
    """Speedup against the baseline of the same precision, workload and load."""
    for row in rows.values():
        base_id = f"{baseline_name(row)}__{row['workload']}__c{row['concurrency']}"
        base = rows.get(base_id)
        row["baseline_run"] = base_id if base else None
        row["speedup"] = (
            row["tokens_per_second"] / base["tokens_per_second"]
            if base and base["tokens_per_second"] and row["tokens_per_second"]
            else None
        )


def build_crossovers(rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One crossover per cell. There is no single load for the whole matrix."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows.values():
        if row["method"] != "none" and row["speedup"] is not None:
            groups.setdefault((row["config"], row["workload"]), []).append(row)
    crossovers = []
    for (config, workload), members in sorted(groups.items()):
        members.sort(key=lambda item: item["concurrency"])
        loads = [item["concurrency"] for item in members]
        speedups = [item["speedup"] for item in members]
        point = crossover(loads, speedups) if len(members) >= 2 else None
        cell = cell_name(members[0])
        crossovers.append(
            {
                "config": config,
                "workload": workload,
                "cell": cell,
                "loads": loads,
                "speedups": speedups,
                "stops_paying_at": point,
                "two_endpoint_interpolation": _is_two_endpoint_crossover(loads, point),
                "label": crossover_label(cell, loads, speedups, point),
                "verdict": (
                    "pays at every measured load"
                    if point is None
                    else "does not pay even at the lowest measured load"
                    if point == loads[0] and speedups[0] <= 1
                    else "stops paying"
                ),
            }
        )
    return crossovers


def crossover_report(results: Path) -> list[dict[str, Any]]:
    """Crossovers computed from committed run files, labeled per cell."""
    runs = load_runs(results)
    rows = {run_id: summarize_run(run, {}) for run_id, run in runs.items()}
    attach_speedup(rows)
    return build_crossovers(rows)


def exec_comparison(base_scores: dict[str, bool], run_scores: dict[str, bool]) -> dict[str, Any]:
    common = [key for key in run_scores if key in base_scores]
    lost = sum(1 for key in common if base_scores[key] and not run_scores[key])
    gained = sum(1 for key in common if run_scores[key] and not base_scores[key])
    return {"lost": lost, "gained": gained, "p": sign_test(lost, gained), "questions": len(common)}


def analyse(results: Path, price_per_hour: float | None, currency: str) -> dict[str, Any]:
    runs = load_runs(results)
    scores = load_scores(results)
    rows = {run_id: summarize_run(run, scores) for run_id, run in runs.items()}

    attach_speedup(rows)
    for run_id, row in rows.items():
        base_id = row["baseline_run"]
        row["paired_latency_speedup"] = (
            paired_speedup(runs[base_id], runs[run_id]) if base_id is not None and base_id != run_id else None
        )
        bf16 = rows.get(f"bf16-none__{row['workload']}__c{row['concurrency']}")
        row["speedup_vs_bf16_baseline"] = (
            row["tokens_per_second"] / bf16["tokens_per_second"]
            if bf16 and row["family"] == "qwen3" and bf16["tokens_per_second"]
            else None
        )
        if price_per_hour is not None and row["tokens_per_second"]:
            row["cost_per_million_tokens"] = cost.cost_per_million_tokens(price_per_hour, row["tokens_per_second"])

    crossovers = build_crossovers(rows)

    # Is it lossless? Every run against its baseline, plus the noise floor of the baseline itself.
    comparisons = []

    def add_comparison(a_id: str, b_id: str, kind: str) -> None:
        if a_id not in runs or b_id not in runs:
            return
        result = compare_runs(runs[a_id], runs[b_id])
        result["kind"] = kind
        if a_id in scores and b_id in scores:
            result["exec"] = exec_comparison(scores[a_id], scores[b_id])
        result["first_positions"] = sorted(d["position"] for d in result["divergences"])
        result["divergences"] = result["divergences"][:50]
        comparisons.append(result)

    for run_id, row in rows.items():
        if row["baseline_run"] and row["baseline_run"] != run_id:
            kind = "speculation vs baseline" if row["method"] != "none" else "baseline repeated"
            add_comparison(row["baseline_run"], run_id, kind)
        if row["method"] == "none" and row["concurrency"] != 1 and not row["config"].endswith("repeat"):
            add_comparison(f"{row['config']}__{row['workload']}__c1", run_id, "baseline at load 1 vs higher load")
        if row["config"] == "fp8-none":
            add_comparison(f"bf16-none__{row['workload']}__c{row['concurrency']}", run_id, "FP8 vs BF16 baseline")
    within = {run_id: repeats_agree(run) for run_id, run in runs.items()}

    diagnosis = summarize_diagnosis(results)
    servers = load_servers(results)
    gpu = gpu_memory(results, servers)
    session = session_time(results, price_per_hour)
    return {
        "rows": rows,
        "crossovers": crossovers,
        "comparisons": comparisons,
        "within_run_repeats": within,
        "diagnosis": diagnosis,
        "servers": servers,
        "gpu_memory": gpu,
        "session": session,
        "price_per_hour": price_per_hour,
        "currency": currency,
        "engine": sorted({run["engine"] for run in runs.values()}),
    }


def summarize_diagnosis(results: Path) -> dict[str, Any] | None:
    items = []
    for path in sorted((results / "diagnose").glob("*.json")):
        items += json.loads(path.read_text(encoding="utf-8"))["items"]
    if not items:
        return None
    margins = [i["margin"] for i in items if i.get("margin") is not None]
    gaps = [i["top_gap"] for i in items if i.get("top_gap") is not None]
    return {
        "divergences": len(items),
        "with_both_logprobs": len(margins),
        "margin_below_0.01": sum(1 for m in margins if m < 0.01),
        "margin_below_0.1": sum(1 for m in margins if m < 0.1),
        "margin_below_1": sum(1 for m in margins if m < 1),
        "margin_median": median(margins) if margins else None,
        "top_gap_median": median(gaps) if gaps else None,
        "errors": sum(1 for i in items if i.get("error")),
    }


def load_servers(results: Path) -> dict[str, dict[str, Any]]:
    servers = {}
    for path in sorted((results / "servers").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        servers[document["config"]["name"]] = {
            key: document.get(key)
            for key in (
                "status",
                "error",
                "healthy_after_s",
                "minutes",
                "kv_cache_tokens",
                "max_concurrency",
                "started_at",
                "stopped_at",
                "exit_code",
            )
        }
    return servers


def gpu_memory(results: Path, servers: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Peak GPU memory while each server ran, from the nvidia-smi log."""
    path = results / "gpu_log.csv"
    if not path.exists():
        return {}
    samples = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            stamp = dt.datetime.strptime(parts[0].split(".")[0], "%Y/%m/%d %H:%M:%S").replace(tzinfo=dt.UTC)
            samples.append((stamp.timestamp(), float(parts[1].split()[0]), float(parts[2].split()[0])))
        except (ValueError, IndexError):
            continue
    peaks = {}
    for name, server in servers.items():
        if not server.get("started_at") or not server.get("stopped_at"):
            continue
        begin = dt.datetime.strptime(server["started_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()
        end = dt.datetime.strptime(server["stopped_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()
        inside = [s for s in samples if begin <= s[0] <= end]
        if inside:
            peaks[name] = {"peak_used_mib": max(s[1] for s in inside), "total_mib": inside[0][2]}
    return peaks


def session_time(results: Path, price_per_hour: float | None) -> dict[str, float] | None:
    """How long the benchmark kept the GPU, from the first to the last timeline entry."""
    path = results / "timeline.jsonl"
    if not path.exists():
        return None
    stamps = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            stamps.append(
                dt.datetime.strptime(json.loads(line)["time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()
            )
    if not stamps:
        return None
    seconds = max(stamps) - min(stamps)
    out = {"benchmark_minutes": seconds / 60}
    if price_per_hour is not None:
        out["benchmark_cost"] = cost.run_cost(price_per_hour, seconds)
    return out


def fmt(value: float | int | None, digits: int = 0, unit: str = "") -> str:
    if value is None:
        return "–"
    if isinstance(value, float) and math.isnan(value):
        return "–"
    return f"{value:,.{digits}f}{unit}"


def ms(value: float | None) -> str:
    return fmt(value * 1000 if value is not None else None, 0, " ms")


def format_paired_speedup(paired: dict[str, Any] | None) -> str:
    """Format median and 95% CI, adding decimals if 2-decimal rounding hits 1.00 on one side of 1."""
    if not paired:
        return "–"
    med = float(paired["median"])
    low = float(paired["low"])
    high = float(paired["high"])
    digits = 2
    if high < 1.0:
        while digits < 15 and float(f"{high:.{digits}f}") >= 1.0:
            digits += 1
    elif low > 1.0:
        while digits < 15 and float(f"{low:.{digits}f}") <= 1.0:
            digits += 1
    return f"{med:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


def _format_loads(loads: Sequence[int], *, all_cells_same: bool = True) -> str:
    if len(loads) == 1:
        return f"Measured load is {loads[0]}."
    head = ", ".join(str(load) for load in loads[:-1])
    if all_cells_same:
        return f"Measured loads are {head} and {loads[-1]}."
    return (
        f"Measured loads across the matrix are {head} and {loads[-1]}, "
        "though not every cell was measured at all of them (each row lists the loads measured for that cell)."
    )


def _throughput_ahead_latency_behind(summary: dict[str, Any]) -> list[tuple[str, str, int, str]]:
    """Cells still ahead in output-token throughput at their highest load while paired latency CI is below 1.0."""
    by_key = {(r["config"], r["workload"], r["concurrency"]): r for r in summary["rows"].values()}
    divergent: list[tuple[str, str, int, str]] = []
    for c in summary["crossovers"]:
        speedups = c.get("speedups") or []
        if c.get("stops_paying_at") is not None or not c["loads"] or not speedups or float(speedups[-1]) <= 1.0:
            continue
        top_load = c["loads"][-1]
        row = by_key.get((c["config"], c["workload"], top_load))
        paired = row.get("paired_latency_speedup") if row else None
        if paired and float(paired["high"]) < 1.0:
            divergent.append((c["config"], c["workload"], top_load, format_paired_speedup(paired)))
    return divergent


def write_tables(summary: dict[str, Any], out: Path) -> None:
    rows = list(summary["rows"].values())
    currency = summary["currency"]
    lines = []
    if "mock" in summary["engine"]:
        lines += ["**MOCK ENGINE. These numbers come from the dry run and mean nothing.**", ""]
    order = {"none": 0, "ngram": 1, "draft_model": 2, "eagle3": 3}
    rows.sort(
        key=lambda r: (
            r["family"],
            r["workload"],
            r["precision"],
            r["batch_invariant"],
            order[r["method"]],
            r["k"],
            r["config"],
            r["concurrency"],
        )
    )

    lines += [
        "## Speed by load",
        "",
        "| Setup | Workload | In flight | Mean in flight | Output tokens/s | Speedup "
        "| Paired latency speedup (95 % CI) | TTFT p50 | TTFT p95 | Latency p50 | Latency p95 "
        "| Time per output token p50 | Failed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        paired_text = format_paired_speedup(r.get("paired_latency_speedup"))
        lines.append(
            f"| {r['config']} | {r['workload']} | {r['concurrency']} | {fmt(r['mean_in_flight'], 1)} "
            f"| {fmt(r['tokens_per_second'])} | {fmt(r['speedup'], 2)} | {paired_text} | {ms(r['ttft_p50'])} "
            f"| {ms(r['ttft_p95'])} | {fmt(r['latency_p50'], 2, ' s')} | {fmt(r['latency_p95'], 2, ' s')} "
            f"| {ms(r['tpot_p50'])} | {r['failed']} |"
        )

    crossover_loads = sorted({load for c in summary["crossovers"] for load in c["loads"]})
    if not crossover_loads:
        crossover_loads = sorted({r["concurrency"] for r in rows})
    cell_load_sets = {tuple(c["loads"]) for c in summary["crossovers"]}
    loads_sentence = (
        f"{_format_loads(crossover_loads, all_cells_same=len(cell_load_sets) <= 1)} " if crossover_loads else ""
    )
    divergent = _throughput_ahead_latency_behind(summary)
    divergent_note = ""
    if divergent:
        items = "; ".join(f"{cfg} on {wl} at load {ld}: {ci}" for cfg, wl, ld, ci in divergent)
        divergent_note = (
            " At the highest measured load, paired per-request latency is already below 1.0 "
            f"(95 % CI entirely below 1.0) while output-token throughput stays above 1.0 for: {items}."
        )
    lines += [
        "",
        "## Where speculation stops paying",
        "",
        "Each row is one cell (model, precision, drafter, draft length, workload), "
        "based on output-token throughput speedup (not paired per-request latency). "
        f"{loads_sentence}"
        "A crossover between a cell's measured loads is interpolated on a log scale for that cell only; "
        "cells with only two measured loads and no interior points are marked as two-endpoint log interpolations. "
        "The table does not report one crossover for the whole matrix."
        f"{divergent_note}",
        "",
        "| Setup | Workload | Speedup at each load | Crossover for this cell |",
        "|---|---|---|---|",
    ]
    for c in summary["crossovers"]:
        speeds = ", ".join(f"{load}: {s:.2f}" for load, s in zip(c["loads"], c["speedups"], strict=True))
        lines.append(f"| {c['config']} | {c['workload']} | {speeds} | {c['label']} |")

    lines += [
        "",
        "## Acceptance",
        "",
        "From vLLM's counters over each run. Acceptance length counts the token the target adds itself. "
        "Tokens per step is measured by the client from streamed pieces and is only shown at load 1.",
        "",
        "| Setup | Workload | In flight | Acceptance rate | Mean acceptance length | Per position "
        "| Tokens per step (client) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["method"] == "none":
            continue
        positions = ", ".join(f"{p:.2f}" for p in r["per_position_rate"]) if r["per_position_rate"] else "–"
        per_step = fmt(r["decode_tokens_per_step"], 2) if r["concurrency"] == 1 else ""
        lines.append(
            f"| {r['config']} | {r['workload']} | {r['concurrency']} | {fmt(r['acceptance_rate'], 3)} "
            f"| {fmt(r['mean_acceptance_length'], 2)} | {positions} | {per_step} |"
        )

    lines += [
        "",
        "## Same output?",
        "",
        "Token ids compared request by request. A split is the first token where two outputs differ.",
        "",
        "| Kind | Run A | Run B | Compared | Identical | First split at token (median) | Execution: lost, gained, p |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in summary["comparisons"]:
        positions = c["first_positions"]
        execution = c.get("exec")
        exec_text = f"{execution['lost']}, {execution['gained']}, {execution['p']:.3f}" if execution else "–"
        lines.append(
            f"| {c['kind']} | {c['a']} | {c['b']} | {c['compared']} | {c['identical']} "
            f"| {fmt(median(positions), 0) if positions else '–'} | {exec_text} |"
        )

    lines += [
        "",
        "## Execution accuracy on Spider",
        "",
        "| Setup | In flight | Correct | Share (95 % Wilson interval) |",
        "|---|---|---|---|",
    ]
    for r in rows:
        if "exec_correct" in r:
            low, high = wilson_interval(r["exec_correct"], r["exec_total"])
            lines.append(
                f"| {r['config']} | {r['concurrency']} | {r['exec_correct']}/{r['exec_total']} "
                f"| {100 * r['exec_correct'] / r['exec_total']:.1f} % ({100 * low:.1f} to {100 * high:.1f}) |"
            )

    if summary["diagnosis"]:
        d = summary["diagnosis"]
        lines += [
            "",
            "## Where outputs split, how close was the baseline's choice?",
            "",
            f"{d['divergences']} splits asked again; {d['with_both_logprobs']} with both tokens in the top 20. "
            f"Logprob gap below 0.01: {d['margin_below_0.01']}, below 0.1: {d['margin_below_0.1']}, "
            f"below 1: {d['margin_below_1']}. Median gap: {fmt(d['margin_median'], 4)}.",
        ]

    if summary["price_per_hour"] is not None:
        lines += [
            "",
            f"## Cost per million output tokens at {summary['price_per_hour']:.3f} {currency} per GPU hour",
            "",
            "Assumes the GPU serves at the measured rate for the whole hour.",
            "",
            "| Setup | Workload | In flight | Cost |",
            "|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['config']} | {r['workload']} | {r['concurrency']} "
                f"| {fmt(r.get('cost_per_million_tokens'), 3)} {currency} |"
            )

    if summary["gpu_memory"] or summary["servers"]:
        lines += [
            "",
            "## Servers",
            "",
            "| Setup | Status | Ready after | KV cache tokens | Peak GPU memory |",
            "|---|---|---|---|---|",
        ]
        for name, server in summary["servers"].items():
            peak = summary["gpu_memory"].get(name, {})
            lines.append(
                f"| {name} | {server['status']} | {fmt(server['healthy_after_s'], 0, ' s')} "
                f"| {fmt(server['kv_cache_tokens'])} | {fmt(peak.get('peak_used_mib'), 0, ' MiB')} |"
            )
    if summary["session"]:
        s = summary["session"]
        lines += [
            "",
            f"Benchmark time from first to last step: {s['benchmark_minutes']:.0f} minutes"
            + (f", {s['benchmark_cost']:.2f} {currency} at the price above." if "benchmark_cost" in s else "."),
        ]
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_csv(summary: dict[str, Any], out: Path) -> None:
    rows = list(summary["rows"].values())
    if not rows:
        return
    keys = [k for k in rows[0] if k not in ("per_position_rate", "paired_latency_speedup")]
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_plots(summary: dict[str, Any], out: Path) -> list[str]:
    k = settings.NUM_SPECULATIVE_TOKENS
    main_configs = {f"{p}-none" for p in ("bf16", "fp8")} | {
        f"{p}-{m}-k{k}" for p in ("bf16", "fp8") for m in ("ngram", "draft_model", "eagle3")
    }
    main = [r for r in summary["rows"].values() if r["config"] in main_configs]
    loads = sorted({r["concurrency"] for r in main})
    written: list[str] = []
    if not main or not loads:
        return written
    mock = " (MOCK, meaningless)" if "mock" in summary["engine"] else ""

    def panels(value_key: str, methods: list[str]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for workload in ("spider", "mtbench"):
            for precision in ("bf16", "fp8"):
                series = []
                for method in methods:
                    points = []
                    for load in loads:
                        match = [
                            r
                            for r in main
                            if r["workload"] == workload
                            and r["precision"] == precision
                            and r["method"] == method
                            and r["concurrency"] == load
                        ]
                        points.append((load, match[0][value_key] if match else None))
                    if any(y is not None for _, y in points):
                        series.append(
                            {"name": svgplot_name(method), "colour": svgplot.SERIES[method], "points": points}
                        )
                if series:
                    result.append({"title": f"{workload}, {precision}", "series": series})
        return result

    charts = [
        (
            "speedup.svg",
            panels("speedup", ["ngram", "draft_model", "eagle3"]),
            "Speedup in output tokens per second" + mock,
            "x",
            1.0,
        ),
        (
            "throughput.svg",
            panels("tokens_per_second", ["none", "ngram", "draft_model", "eagle3"]),
            "Output tokens per second" + mock,
            "tokens/s",
            None,
        ),
        (
            "tpot.svg",
            panels("tpot_p50", ["none", "ngram", "draft_model", "eagle3"]),
            "Median time per output token, seconds" + mock,
            "s",
            None,
        ),
        (
            "ttft_p95.svg",
            panels("ttft_p95", ["none", "ngram", "draft_model", "eagle3"]),
            "Time to first token, 95th percentile, seconds" + mock,
            "s",
            None,
        ),
    ]
    for name, chart_panels, title, unit, reference in charts:
        if chart_panels:
            (out / name).write_text(svgplot.line_panels(chart_panels, title, unit, loads, reference), encoding="utf-8")
            written.append(name)

    groups = []
    for workload in ("spider", "mtbench"):
        for precision in ("bf16", "fp8"):
            bars = []
            for method in ("ngram", "draft_model", "eagle3"):
                match = [
                    r
                    for r in main
                    if r["workload"] == workload
                    and r["precision"] == precision
                    and r["method"] == method
                    and r["concurrency"] == 1
                ]
                if match and match[0]["mean_acceptance_length"] is not None:
                    bars.append(
                        {
                            "name": svgplot_name(method),
                            "colour": svgplot.SERIES[method],
                            "value": match[0]["mean_acceptance_length"],
                        }
                    )
            if bars:
                groups.append({"label": f"{workload}, {precision}", "bars": bars})
    if groups:
        (out / "acceptance.svg").write_text(
            svgplot.grouped_bars(groups, "Mean acceptance length at 1 request in flight" + mock, "tokens per step"),
            encoding="utf-8",
        )
        written.append("acceptance.svg")
    return written


def svgplot_name(method: str) -> str:
    return METHOD_NAMES[method]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("report"))
    parser.add_argument("--price-per-hour", type=float, help="what one GPU hour costs you, taxes included")
    parser.add_argument("--currency", default="USD")
    args = parser.parse_args(argv)
    summary = analyse(args.results, args.price_per_hour, args.currency)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    write_tables(summary, args.out)
    write_csv(summary, args.out)
    charts = write_plots(summary, args.out)
    print(f"{len(summary['rows'])} runs -> {args.out}/tables.md, summary.json, runs.csv, {', '.join(charts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
