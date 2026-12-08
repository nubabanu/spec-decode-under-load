# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Replay the RX 6950 XT llama-server /completion timing loop.

The original four prompt strings from results/rx6950xt/measurement.json were
not saved with the timings. This script sends the same /completion parameters
(n_predict=64, temperature=0, ignore_eos=True) against a user-supplied prompt
file or labeled example prompts and records timings using llama.cpp's
predicted_n - 1 timed decode token convention.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_N_PREDICT = 64
DEFAULT_TEMPERATURE = 0
DEFAULT_IGNORE_EOS = True

# Clearly labeled example prompts for replay only; these are not the unsaved
# prompts from the recorded 2026-12-08 measurement.json run.
EXAMPLE_REPLAY_PROMPTS: tuple[str, ...] = (
    "Explain in plain language how speculative decoding checks draft tokens.",
    "Write a short SQL query that counts rows per department in an employees table.",
    "Describe why memory bandwidth limits single-stream autoregressive decoding.",
    "Summarize the difference between latency and throughput for a serving engine.",
)


def load_prompts(prompts_file: Path | None) -> tuple[list[str], str]:
    """Load prompts from a JSON string list or line-delimited text file."""
    if prompts_file is None:
        return list(EXAMPLE_REPLAY_PROMPTS), "built_in_replay_examples"
    text = prompts_file.read_text(encoding="utf-8")
    if prompts_file.suffix.lower() == ".json":
        parsed = json.loads(text)
        if not isinstance(parsed, list) or not all(isinstance(item, str) and item.strip() for item in parsed):
            raise ValueError("JSON prompts file must contain a non-empty list of non-empty strings")
        prompts = list(parsed)
    else:
        prompts = [line.strip() for line in text.splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"no prompts found in {prompts_file}")
    return prompts, str(prompts_file)


def build_completion_payload(
    prompt: str,
    *,
    n_predict: int = DEFAULT_N_PREDICT,
    temperature: float = DEFAULT_TEMPERATURE,
    ignore_eos: bool = DEFAULT_IGNORE_EOS,
) -> dict[str, Any]:
    """Build the llama-server /completion JSON request payload."""
    if n_predict < 2:
        raise ValueError("n_predict must be at least 2 so predicted_n - 1 timed decode steps exist")
    return {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
    }


def extract_prompt_timing(index: int, response: dict[str, Any]) -> dict[str, Any]:
    """Extract per-prompt decode and draft timings from a /completion response."""
    timings = response.get("timings")
    if not isinstance(timings, dict):
        raise ValueError(f"prompt {index}: response is missing a timings object")
    predicted_n = int(timings["predicted_n"])
    predicted_ms = float(timings["predicted_ms"])
    predicted_per_second = float(timings["predicted_per_second"])
    row: dict[str, Any] = {
        "index": index,
        "predicted_n": predicted_n,
        "timed_decode_tokens": max(predicted_n - 1, 0),
        "predicted_ms": predicted_ms,
        "predicted_per_second": predicted_per_second,
    }
    if "draft_n" in timings:
        draft_n = int(timings["draft_n"])
        draft_n_accepted = int(timings.get("draft_n_accepted", 0))
        row["draft_n"] = draft_n
        row["draft_n_accepted"] = draft_n_accepted
        if draft_n > 0:
            row["server_acceptance"] = round(draft_n_accepted / draft_n, 5)
    return row


def summarize_prompt_timings(
    rows: list[dict[str, Any]],
    *,
    n_predict: int = DEFAULT_N_PREDICT,
    temperature: float = DEFAULT_TEMPERATURE,
    ignore_eos: bool = DEFAULT_IGNORE_EOS,
    prompt_source: str = "built_in_replay_examples",
) -> dict[str, Any]:
    """Aggregate per-prompt timings using llama.cpp's predicted_n - 1 convention."""
    if not rows:
        raise ValueError("at least one prompt timing row is required")
    generated_total = sum(int(row["predicted_n"]) for row in rows)
    timed_total = sum(max(int(row["predicted_n"]) - 1, 0) for row in rows)
    predicted_ms_total = sum(float(row["predicted_ms"]) for row in rows)
    if predicted_ms_total <= 0.0:
        raise ValueError("predicted_ms_total must be positive")
    timed_rate = timed_total / (predicted_ms_total / 1000.0)
    return {
        "not_the_a100_result": True,
        "not_vllm": True,
        "not_vllm_0_33": True,
        "measured_on": datetime.now(UTC).strftime("%Y-%m-%d"),
        "prompt_source": prompt_source,
        "request_parameters": {
            "endpoint": "/completion",
            "n_predict": n_predict,
            "temperature": temperature,
            "ignore_eos": ignore_eos,
        },
        "requested_output_tokens_per_prompt": n_predict,
        "generated_output_tokens_total": generated_total,
        "timed_decode_tokens_total": timed_total,
        "predicted_ms_total": predicted_ms_total,
        "timed_decode_tokens_per_second": timed_rate,
        "timed_decode_tokens_per_second_definition": (
            "sum(timings.predicted_n - 1) divided by sum(timings.predicted_ms) / 1000. "
            "Matches llama.cpp's per-prompt predicted_per_second decode token population."
        ),
        "prompts": rows,
    }


def post_completion(base_url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Send one POST /completion request to llama-server."""
    endpoint = base_url.rstrip("/") + "/completion"
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object from llama-server /completion")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay the RX 6950 XT llama-server /completion loop.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Base URL for llama-server (default: %(default)s)")
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help="Optional .json list or line-delimited text file of prompts; defaults to labeled example prompts.",
    )
    parser.add_argument("--n-predict", type=int, default=DEFAULT_N_PREDICT, help="Forced tokens per prompt")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature")
    parser.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="Disable ignore_eos (enabled by default to match measurement.json).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON output")
    args = parser.parse_args(argv)

    ignore_eos = not args.no_ignore_eos
    prompts, prompt_source = load_prompts(args.prompts_file)
    rows: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        payload = build_completion_payload(
            prompt,
            n_predict=args.n_predict,
            temperature=args.temperature,
            ignore_eos=ignore_eos,
        )
        response = post_completion(args.url, payload, timeout_s=args.timeout)
        rows.append(extract_prompt_timing(index, response))

    summary = summarize_prompt_timings(
        rows,
        n_predict=args.n_predict,
        temperature=args.temperature,
        ignore_eos=ignore_eos,
        prompt_source=prompt_source,
    )
    rendered = json.dumps(summary, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
