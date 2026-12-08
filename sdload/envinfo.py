# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Record the machine and the software, and check everything that would fail later on the GPU.

    python -m sdload.envinfo results/h100/env.json            # record and check (GPU machine)
    python -m sdload.envinfo results/dry/env.json --mock      # record only

Exit code 1 if a check fails: wrong vLLM version, a vLLM flag that does not
exist, no GPU. A different chat template is only a warning, because the GPU
run builds its prompts with the real template.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from sdload import matrix, settings
from sdload.workloads import qwen3_chat, spider_messages

PACKAGES = ["vllm", "torch", "transformers", "flashinfer-python", "huggingface-hub", "triton"]


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import torch  # noqa: PLC0415

        versions["torch_cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001  torch is missing on machines without the GPU stack
        versions["torch_cuda"] = None
    return versions


def run(command: list[str], timeout: float = 120) -> str:
    try:
        return subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_facts() -> list[dict[str, str]]:
    fields = "name,driver_version,memory.total,pci.bus_id,clocks.max.sm,power.limit"
    out = run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"])
    gpus = []
    for line in out.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        gpus.append(dict(zip(fields.split(","), values, strict=False)))
    return gpus


def machine_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"platform": platform.platform(), "cpus": os.cpu_count()}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal"):
                facts["ram_gib"] = round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    cuda_line = [line for line in run(["nvidia-smi"]).splitlines() if "CUDA Version" in line]
    facts["nvidia_smi_header"] = cuda_line[0].strip(" |") if cuda_line else None
    return facts


def missing_vllm_flags() -> list[str] | None:
    help_text = run(["vllm", "serve", "--help=all"], timeout=300)
    if not help_text:
        help_text = run(["vllm", "serve", "--help"], timeout=300)
    if not help_text:
        return None
    return matrix.missing_flags(help_text)


def template_check() -> dict[str, Any]:
    """Does the hand-written Qwen3 prompt match the real chat template?"""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(settings.TARGET["id"], revision=settings.TARGET["revision"])
    except Exception as error:  # noqa: BLE001  a missing or unreadable tokenizer is reported, not fatal
        return {"checked": False, "error": str(error)}
    samples = [
        spider_messages("CREATE TABLE t (a INT)", "How many rows?"),
        [{"role": "user", "content": "Write a haiku about load."}],
    ]
    results = []
    for messages in samples:
        real = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        results.append({"equal": real == qwen3_chat(messages), "real": real})
    return {"checked": True, "all_equal": all(r["equal"] for r in results), "samples": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mock", action="store_true", help="record only, no GPU checks")
    args = parser.parse_args(argv)

    document: dict[str, Any] = {
        "versions": package_versions(),
        "machine": machine_facts(),
        "gpus": gpu_facts(),
        "settings": {
            "vllm_pinned": settings.VLLM_VERSION,
            "target": settings.TARGET,
            "target_fp8": settings.TARGET_FP8,
            "draft": settings.DRAFT,
            "eagle3": settings.EAGLE3,
        },
    }
    problems = []
    if not args.mock:
        if document["versions"]["vllm"] != settings.VLLM_VERSION:
            problems.append(f"vLLM {document['versions']['vllm']} installed, {settings.VLLM_VERSION} pinned")
        if not document["gpus"]:
            problems.append("nvidia-smi shows no GPU")
        missing = missing_vllm_flags()
        document["vllm_flags_missing"] = missing
        if missing is None:
            problems.append("could not read `vllm serve --help`")
        elif missing:
            problems.append(f"vLLM does not know these flags: {', '.join(missing)}")
        document["chat_template"] = template_check()
        if not document["chat_template"].get("all_equal", False):
            print(
                "warning: the hand-written Qwen3 prompt differs from the real chat template; "
                "the run uses the real template",
                file=sys.stderr,
            )
    document["problems"] = problems
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=1), encoding="utf-8")
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    print(f"environment written to {args.output}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
