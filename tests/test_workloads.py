# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from pathlib import Path

from sdload import settings
from sdload.toytokenizer import ToyTokenizer
from sdload.workloads import build_workload, load_mtbench, load_spider, qwen3_chat, requests_for


def test_qwen3_prompt_without_thinking() -> None:
    text = qwen3_chat([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert text == (
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_spider_items_keep_order_and_gold(data_dir: Path) -> None:
    items = load_spider(data_dir / "spider")
    assert [i["id"] for i in items[:2]] == ["spider-0000", "spider-0001"]
    assert items[0]["meta"] == {"db_id": "concert", "gold_sql": "SELECT count(*) FROM singer"}
    assert items[0]["messages"][0]["content"] == settings.SPIDER_SYSTEM
    user = items[0]["messages"][1]["content"]
    assert user.startswith("Database schema:\nCREATE TABLE singer")
    assert user.endswith("Question: How many singers are there?")


def test_mtbench_first_turns(data_dir: Path) -> None:
    items = load_mtbench(data_dir / "mtbench" / "question.jsonl")
    assert len(items) == 16 and items[0]["id"] == "mtbench-081"
    assert items[0]["messages"] == [{"role": "user", "content": "Made-up chat prompt number 0 about writing."}]


def test_token_ids_come_from_the_tokenizer(data_dir: Path) -> None:
    items = load_mtbench(data_dir / "mtbench" / "question.jsonl")
    workload = build_workload("mtbench", items, 512, "test", tokenizer=ToyTokenizer(), limit=3)
    assert len(workload["items"]) == 3
    item = workload["items"][0]
    assert bytes(item["prompt_token_ids"]).decode() == item["prompt"]


def test_requests_repeat_to_fill_the_load(data_dir: Path) -> None:
    items = load_mtbench(data_dir / "mtbench" / "question.jsonl")
    workload = build_workload("mtbench", items, 512, "test")
    assert [r["id"] for r in requests_for(workload, 1)][:2] == ["mtbench-081", "mtbench-082"]
    assert len(requests_for(workload, 1)) == 16
    many = requests_for(workload, 32)  # 3 * 32 = 96 requests from 16 prompts: 6 copies
    assert len(many) == 96
    assert many[0]["id"] == "mtbench-081#r0" and many[16]["id"] == "mtbench-081#r1"
    assert all(r["max_tokens"] == 512 for r in many)
    assert isinstance(many[0]["prompt"], str)  # without token ids the prompt is sent as text
