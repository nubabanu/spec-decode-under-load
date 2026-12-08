# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The two workloads: Spider text-to-SQL and MT-Bench chat prompts.

A workload file holds every prompt as text and, on the GPU machine, as the
token ids of the target's tokenizer. The client sends token ids when it has
them, so every method gets exactly the same prompt tokens.
"""

import json
import math
from pathlib import Path
from typing import Any

from sdload import settings
from sdload.sql import read_schema


def qwen3_chat(messages: list[dict[str, str]]) -> str:
    """The prompt text that Qwen3's chat template builds with enable_thinking=False.

    The setup step compares this with the template of the real tokenizer and
    records the result. On the GPU machine the real template is used.
    """
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def spider_messages(schema: str, question: str) -> list[dict[str, str]]:
    """The same prompt as in sql-under-compression: instruction, schema, question."""
    return [
        {"role": "system", "content": settings.SPIDER_SYSTEM},
        {"role": "user", "content": f"Database schema:\n{schema}\n\nQuestion: {question}"},
    ]


def load_spider(spider_dir: str | Path) -> list[dict[str, Any]]:
    """All questions of dev.json, in the order of the file."""
    spider_dir = Path(spider_dir)
    questions = json.loads((spider_dir / "dev.json").read_text(encoding="utf-8"))
    schemas: dict[str, str] = {}
    items: list[dict[str, Any]] = []
    for index, question in enumerate(questions):
        db_id = question["db_id"]
        if db_id not in schemas:
            schemas[db_id] = read_schema(spider_dir / "database" / db_id / f"{db_id}.sqlite")
        items.append(
            {
                "id": f"spider-{index:04d}",
                "category": db_id,
                "messages": spider_messages(schemas[db_id], question["question"]),
                "meta": {"db_id": db_id, "gold_sql": question["query"]},
            }
        )
    return items


def load_mtbench(path: str | Path) -> list[dict[str, Any]]:
    """The first turn of every MT-Bench question."""
    items: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            {
                "id": f"mtbench-{row['question_id']:03d}",
                "category": row["category"],
                "messages": [{"role": "user", "content": row["turns"][0]}],
                "meta": {},
            }
        )
    return items


def build_workload(
    name: str,
    items: list[dict[str, Any]],
    max_tokens: int,
    source: str,
    tokenizer: Any = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Turn items into a workload. With a Hugging Face tokenizer, prompts also get token ids."""
    if limit is not None:
        items = items[:limit]
    built = []
    for item in items:
        if tokenizer is None:
            text = qwen3_chat(item["messages"])
            token_ids = None
        else:
            text = tokenizer.apply_chat_template(
                item["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            # The template already holds every special token, so none is added here.
            token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        built.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": text,
                "prompt_token_ids": token_ids,
                "meta": item["meta"],
            }
        )
    return {"name": name, "source": source, "max_tokens": max_tokens, "items": built}


def requests_for(
    workload: dict[str, Any],
    concurrency: int,
    min_per_slot: int = settings.MIN_REQUESTS_PER_SLOT,
) -> list[dict[str, Any]]:
    """The requests of one run, in a fixed order.

    A run at high load needs enough requests to stay at that load. If the
    workload has fewer than `min_per_slot * concurrency` prompts, the whole
    workload is sent again; the copies get ids ending in #r1, #r2 and so on.
    """
    items = workload["items"]
    if not items:
        raise ValueError(f"workload {workload['name']} has no prompts")
    repeats = max(1, math.ceil(min_per_slot * concurrency / len(items)))
    requests = []
    for repeat in range(repeats):
        for item in items:
            request_id = item["id"] if repeats == 1 else f"{item['id']}#r{repeat}"
            requests.append(
                {
                    "id": request_id,
                    "item_id": item["id"],
                    "prompt": item["prompt_token_ids"] if item["prompt_token_ids"] is not None else item["prompt"],
                    "max_tokens": workload["max_tokens"],
                }
            )
    return requests


def save_workload(workload: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(workload), encoding="utf-8")


def load_workload(path: str | Path) -> dict[str, Any]:
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))
