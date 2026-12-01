"""The run matrix: which server configurations run, with which workloads and loads, in which order.

The core matrix answers the main question. The extras run only if the time
budget allows, in the order listed. The gated part needs a Hugging Face token
with access to Llama 3.1 and is off unless asked for.
"""

import itertools
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sdload import settings

QWEN_WORKLOADS = ["spider", "mtbench"]


@dataclass
class ServerConfig:
    name: str
    precision: str  # "bf16" or "fp8"
    method: str  # "none", "ngram", "draft_model" or "eagle3"
    k: int  # draft tokens per step, 0 without speculation
    target: dict[str, str]
    draft: dict[str, str] | None = None
    family: str = "qwen3"
    env: dict[str, str] = field(default_factory=dict)
    runs: list[tuple[str, int]] = field(default_factory=list)
    tier: str = "core"
    note: str = ""
    diagnose: bool = False

    def speculative_config(self) -> dict[str, Any] | None:
        if self.method == "none":
            return None
        config: dict[str, Any] = {"method": self.method, "num_speculative_tokens": self.k}
        if self.method == "ngram":
            config["prompt_lookup_max"] = settings.NGRAM_LOOKUP_MAX
            config["prompt_lookup_min"] = settings.NGRAM_LOOKUP_MIN
        else:
            assert self.draft is not None
            config["model"] = self.draft["id"]
            config["revision"] = self.draft["revision"]
        return config

    def stop_token_ids(self) -> list[int]:
        return settings.LLAMA_STOP_TOKEN_IDS if self.family == "llama" else settings.QWEN3_STOP_TOKEN_IDS

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "precision": self.precision,
            "method": self.method,
            "num_speculative_tokens": self.k,
            "target": self.target,
            "draft": self.draft,
            "family": self.family,
            "env": self.env,
            "tier": self.tier,
            "note": self.note,
            "speculative_config": self.speculative_config(),
        }


def workload_file_name(workload: str, family: str) -> str:
    return workload if family == "qwen3" else f"{workload}-{family}"


def vllm_command(config: ServerConfig, port: int = settings.PORT) -> list[str]:
    command = [
        "vllm",
        "serve",
        config.target["id"],
        "--revision",
        config.target["revision"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        settings.SERVED_MODEL_NAME,
        "--seed",
        str(settings.SEED),
        "--max-model-len",
        str(settings.MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(settings.GPU_MEMORY_UTILIZATION),
        "--max-num-seqs",
        str(settings.MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(settings.MAX_NUM_BATCHED_TOKENS),
        # Off, so that no run is faster because an earlier run left its prompts in the cache.
        "--disable-prefix-caching",
    ]
    spec = config.speculative_config()
    if spec is not None:
        command += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
    return command


# Every vLLM flag the benchmark uses. The setup step checks each one against `vllm serve --help=all`.
VLLM_FLAGS = [
    "--revision",
    "--host",
    "--port",
    "--served-model-name",
    "--seed",
    "--max-model-len",
    "--gpu-memory-utilization",
    "--max-num-seqs",
    "--max-num-batched-tokens",
    "--disable-prefix-caching",
    "--speculative-config",
]


def mock_command(config: ServerConfig, port: int, python: str, time_scale: float) -> list[str]:
    return [
        python,
        "-m",
        "sdload.mock_server",
        "--port",
        str(port),
        "--method",
        config.method,
        "--k",
        str(config.k),
        "--precision",
        config.precision,
        "--time-scale",
        str(time_scale),
        "--max-num-seqs",
        str(settings.MAX_NUM_SEQS),
    ]


def _qwen(precision: str, method: str, k: int, **extra: Any) -> ServerConfig:
    target = settings.TARGET if precision == "bf16" else settings.TARGET_FP8
    draft = {"draft_model": settings.DRAFT, "eagle3": settings.EAGLE3}.get(method)
    suffix = "" if method == "none" else f"-k{k}"
    name = str(extra.pop("name", f"{precision}-{method}{suffix}"))
    return ServerConfig(
        name=name,
        precision=precision,
        method=method,
        k=k if method != "none" else 0,
        target=target,
        draft=draft,
        **extra,
    )


def _all_runs(workloads: Sequence[str] = QWEN_WORKLOADS) -> list[tuple[str, int]]:
    return [(w, c) for w in workloads for c in settings.CONCURRENCIES]


def core_matrix() -> list[ServerConfig]:
    k = settings.NUM_SPECULATIVE_TOKENS
    configs = []
    for precision, methods in (
        ("bf16", ["none", "ngram", "draft_model", "eagle3"]),
        ("fp8", ["none", "eagle3", "draft_model", "ngram"]),
    ):
        for method in methods:
            configs.append(_qwen(precision, method, k, runs=_all_runs()))
    return configs


def extra_matrix() -> list[ServerConfig]:
    k = settings.NUM_SPECULATIVE_TOKENS
    batch_invariant = {"VLLM_BATCH_INVARIANT": "1"}
    sweep_runs = [("spider", 1), ("spider", 32), ("spider", 128), ("mtbench", 1), ("mtbench", 128)]
    return [
        _qwen(
            "bf16",
            "none",
            0,
            name="bf16-none-repeat",
            tier="extra",
            diagnose=True,
            runs=[("spider", 1), ("spider", 128), ("mtbench", 8)],
            note="Same as bf16-none, run again: does the baseline repeat itself? Then looks at every mismatch.",
        ),
        _qwen(
            "bf16",
            "none",
            0,
            name="bf16-none-batchinv",
            tier="extra",
            env=batch_invariant,
            runs=[("spider", 8), ("spider", 128)],
            note="vLLM's batch-invariant mode: do mismatches disappear?",
        ),
        _qwen(
            "bf16",
            "eagle3",
            k,
            name=f"bf16-eagle3-k{k}-batchinv",
            tier="extra",
            env=batch_invariant,
            runs=[("spider", 8), ("spider", 128)],
            note="EAGLE-3 in batch-invariant mode.",
        ),
        _qwen(
            "fp8",
            "none",
            0,
            name="fp8-none-repeat",
            tier="extra",
            diagnose=True,
            runs=[("spider", 128)],
            note="FP8 baseline again, then the logprob check where FP8 outputs split.",
        ),
        _qwen("bf16", "eagle3", 1, tier="extra", runs=sweep_runs, note="Shorter drafts."),
        _qwen("bf16", "eagle3", 5, tier="extra", runs=sweep_runs, note="Longer drafts than the head was trained for."),
        _qwen("bf16", "draft_model", 1, tier="extra", runs=sweep_runs, note="Shorter drafts."),
        _qwen("bf16", "draft_model", 5, tier="extra", runs=sweep_runs, note="Longer drafts."),
    ]


def gated_matrix() -> list[ServerConfig]:
    runs = [("mtbench", 1), ("mtbench", 32), ("mtbench", 128)]
    return [
        ServerConfig(
            name="llama-none",
            precision="bf16",
            method="none",
            k=0,
            target=settings.LLAMA_TARGET,
            family="llama",
            tier="gated",
            runs=runs,
        ),
        ServerConfig(
            name="llama-eagle3-lk-k7",
            precision="bf16",
            method="eagle3",
            k=7,
            target=settings.LLAMA_TARGET,
            draft=settings.LLAMA_HEAD_LK,
            family="llama",
            tier="gated",
            runs=runs,
            note="EAGLE-3 head trained with LK losses.",
        ),
        ServerConfig(
            name="llama-eagle3-orig-k7",
            precision="bf16",
            method="eagle3",
            k=7,
            target=settings.LLAMA_TARGET,
            draft=settings.LLAMA_HEAD_EAGLE3,
            family="llama",
            tier="gated",
            runs=runs,
            note="EAGLE-3 head from the EAGLE authors.",
        ),
    ]


def full_matrix(tiers: list[str]) -> list[ServerConfig]:
    """The configurations of the named tiers, in the order the tiers are named."""
    builders = {"core": core_matrix, "extra": extra_matrix, "gated": gated_matrix}
    unknown = [tier for tier in tiers if tier not in builders]
    if unknown:
        raise ValueError(f"unknown tiers {unknown}")
    configs = []
    for tier in tiers:
        configs += builders[tier]()
    names = [c.name for c in configs]
    if len(names) != len(set(names)):
        raise ValueError("two server configurations with the same name")
    return configs


def run_id(config: ServerConfig, workload: str, concurrency: int) -> str:
    return f"{config.name}__{workload}__c{concurrency}"


# Assumptions for the estimates printed before each step. They are guesses for
# an 8B model on one H100 and are corrected during the run (see budget.py).
# No number in the README comes from here.
ASSUMED_BASELINE_TOKENS_PER_SECOND: dict[int, float] = {1: 130.0, 8: 850.0, 32: 2400.0, 128: 4500.0}
ASSUMED_SPEEDUP: dict[str, dict[int, float]] = {
    "none": {1: 1.0, 8: 1.0, 32: 1.0, 128: 1.0},
    "ngram": {1: 1.5, 8: 1.3, 32: 1.05, 128: 0.9},
    "draft_model": {1: 1.6, 8: 1.4, 32: 1.05, 128: 0.85},
    "eagle3": {1: 1.9, 8: 1.6, 32: 1.2, 128: 0.95},
}
ASSUMED_FP8_FACTOR: dict[int, float] = {1: 1.35, 8: 1.3, 32: 1.2, 128: 1.1}
ASSUMED_OUTPUT_TOKENS = {"spider": 60, "mtbench": 420}
SERVER_START_MINUTES = 4.0
FIRST_START_EXTRA_MINUTES = 2.0  # downloads from disk cache, first torch.compile
RUN_OVERHEAD_MINUTES = 0.2


def _by_load(table: dict[int, float], concurrency: int) -> float:
    """Value for a load, interpolated on log2 between the loads in the table."""
    loads = sorted(table)
    if concurrency <= loads[0]:
        return table[loads[0]]
    if concurrency >= loads[-1]:
        return table[loads[-1]]
    for low, high in itertools.pairwise(loads):
        if low <= concurrency <= high:
            fraction = (math.log2(concurrency) - math.log2(low)) / (math.log2(high) - math.log2(low))
            return table[low] + fraction * (table[high] - table[low])
    raise AssertionError("unreachable")


def estimate_run_minutes(config: ServerConfig, workload: str, prompts: int, concurrency: int) -> float:
    requests = prompts * max(1, math.ceil(settings.MIN_REQUESTS_PER_SLOT * concurrency / prompts))
    tokens = requests * ASSUMED_OUTPUT_TOKENS.get(workload, 200)
    speed = _by_load(ASSUMED_BASELINE_TOKENS_PER_SECOND, concurrency)
    method = config.method
    speed *= _by_load(ASSUMED_SPEEDUP[method], concurrency)
    if config.precision == "fp8":
        speed *= _by_load(ASSUMED_FP8_FACTOR, concurrency)
    if config.env.get("VLLM_BATCH_INVARIANT") == "1":
        speed *= 0.5
    return tokens / speed / 60 + RUN_OVERHEAD_MINUTES


def estimate_start_minutes(config: ServerConfig, first: bool) -> float:
    minutes = SERVER_START_MINUTES + (1.0 if config.method in ("draft_model", "eagle3") else 0.0)
    return minutes + (FIRST_START_EXTRA_MINUTES if first else 0.0)


def missing_flags(help_text: str) -> list[str]:
    """The flags of VLLM_FLAGS that `vllm serve --help=all` does not list as an option of their own."""
    return [
        flag
        for flag in VLLM_FLAGS
        if not re.search(r"(^|[\s,])" + re.escape(flag) + r"(?=[\s,=]|$)", help_text, re.MULTILINE)
    ]
