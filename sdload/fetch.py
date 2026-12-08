# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Download the data and the models, each pinned to one revision and checked.

python -m sdload.fetch data           # Spider and MT-Bench
python -m sdload.fetch models         # every model of the core and extra matrix
python -m sdload.fetch models --gated # also Llama 3.1 and its two heads (needs HF_TOKEN)
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

from sdload import settings


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_spider(target: Path) -> None:
    """Questions and SQLite files of the Spider dev set, from the same file as sql-under-compression."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if (target / "spider" / "dev.json").exists():
        print("Spider is already there")
        return
    zip_path = Path(
        hf_hub_download(
            settings.SPIDER_REPO, settings.SPIDER_FILE, repo_type="dataset", revision=settings.SPIDER_REVISION
        )
    )
    digest = sha256(zip_path)
    if digest != settings.SPIDER_SHA256:
        raise SystemExit(f"unexpected Spider file: sha256 {digest}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract("spider/dev.json", target)
        questions = json.loads((target / "spider" / "dev.json").read_text(encoding="utf-8"))
        databases = sorted({q["db_id"] for q in questions})
        for name in databases:
            archive.extract(f"spider/database/{name}/{name}.sqlite", target)
    print(f"Spider: {len(questions)} questions about {len(databases)} databases")


def fetch_mtbench(target: Path) -> None:
    path = target / "mtbench" / "question.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(settings.MTBENCH_URL, timeout=120) as response:
            path.write_bytes(response.read())
    digest = sha256(path)
    if digest != settings.MTBENCH_SHA256:
        path.unlink()
        raise SystemExit(f"unexpected MT-Bench file: sha256 {digest}")
    print(f"MT-Bench: {sum(1 for line in path.read_text(encoding='utf-8').split(chr(10)) if line.strip())} questions")


def models(gated: bool) -> list[dict[str, str]]:
    chosen = [settings.TARGET, settings.TARGET_FP8, settings.DRAFT, settings.EAGLE3]
    if gated:
        chosen += [settings.LLAMA_TARGET, settings.LLAMA_HEAD_LK, settings.LLAMA_HEAD_EAGLE3]
    return chosen


def fetch_models(gated: bool) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    for model in models(gated):
        # Only what vLLM reads: no original PyTorch checkpoints, no GGUF, no images.
        path = snapshot_download(
            model["id"],
            revision=model["revision"],
            allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt", "*.py", "*.tiktoken"],
            ignore_patterns=["original/*", "*.gguf", "*.pth"],
        )
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9
        print(f"{model['id']} @ {model['revision'][:8]}: {size:.1f} GB in {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["data", "models"])
    parser.add_argument("--target", type=Path, default=Path("data"))
    parser.add_argument("--gated", action="store_true")
    args = parser.parse_args(argv)
    if args.what == "data":
        fetch_spider(args.target)
        fetch_mtbench(args.target)
    else:
        fetch_models(args.gated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
