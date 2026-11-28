"""The client against the mock engine: what the GPU run relies on, checked without a GPU."""

import asyncio
import json

from sdload import client, metrics
from sdload.compare import compare_runs
from sdload.toytokenizer import ToyTokenizer
from sdload.workloads import build_workload, load_mtbench, load_spider, requests_for


def workload(data_dir, name):
    if name == "spider":
        return build_workload("spider", load_spider(data_dir / "spider"), 64, "t", ToyTokenizer())
    items = load_mtbench(data_dir / "mtbench" / "question.jsonl")
    return build_workload("mtbench", items, 64, "t", ToyTokenizer())


def run(port, requests, concurrency):
    records, wall = asyncio.run(client.run_load("127.0.0.1", port, requests, concurrency, "target",
                                                [1, 2], 0, 0.0, request_timeout=60))
    return {"run_id": f"p{port}c{concurrency}", "requests": records}, wall


def test_streaming_records_tokens_and_timing(start_mock, data_dir):
    port = start_mock("eagle3", 3)
    requests = requests_for(workload(data_dir, "mtbench"), 4)
    document, wall = run(port, requests, 4)
    assert len(document["requests"]) == len(requests)
    for record in document["requests"]:
        assert record["error"] is None
        assert record["token_ids"] and len(record["token_ids"]) == record["completion_tokens"]
        assert 0 < record["ttft"] <= record["latency"]
        assert record["chunk_times"] == sorted(record["chunk_times"])
        assert sum(record["chunk_tokens"]) == record["completion_tokens"]
    assert wall > 0


def test_speculation_gives_the_same_tokens_at_every_load(start_mock, data_dir):
    requests = requests_for(workload(data_dir, "spider"), 1)
    baseline, _ = run(start_mock("none"), requests, 1)
    for method in ("ngram", "draft_model", "eagle3"):
        port = start_mock(method, 3)
        for concurrency in (1, 8):
            other, _ = run(port, requests, concurrency)
            result = compare_runs(baseline, other)
            assert result["unit"] == "tokens"
            assert result["identical"] == result["compared"] == len(requests)


def test_counters_move_only_with_speculation(start_mock, data_dir):
    async def scrape(port):
        status, body = await client.fetch("127.0.0.1", port, "/metrics")
        return metrics.spec_counters(body.decode())

    requests = requests_for(workload(data_dir, "mtbench"), 1)[:4]
    port = start_mock("eagle3", 3)
    before = asyncio.run(scrape(port))
    run(port, requests, 2)
    after = asyncio.run(scrape(port))
    delta = metrics.counter_delta(before, after)
    assert delta["num_drafts"] > 0 and delta["num_draft_tokens"] == 3 * delta["num_drafts"]
    assert 1 < metrics.acceptance(delta)["mean_acceptance_length"] <= 4
    assert asyncio.run(scrape(start_mock("none"))) is None


def test_injected_errors_are_caught_by_the_comparison(start_mock, data_dir):
    requests = requests_for(workload(data_dir, "mtbench"), 8)
    clean, _ = run(start_mock("none"), requests, 8)
    noisy, _ = run(start_mock("none", flip_prob=0.2, flip_min_batch=4), requests, 8)
    result = compare_runs(clean, noisy)
    assert result["divergences"], "the mock flipped tokens at batch >= 4, the comparison must see them"
    assert all(d["token_b"] == d["token_a"] + 1 for d in result["divergences"])


def test_logprob_answer_for_the_diagnosis(start_mock, data_dir):
    item = workload(data_dir, "mtbench")["items"][0]
    port = start_mock("none")
    payload = {"model": "target", "prompt": item["prompt_token_ids"], "max_tokens": 1, "temperature": 0.0,
               "logprobs": 20, "return_tokens_as_token_ids": True}
    status, body = asyncio.run(client.fetch("127.0.0.1", port, "/v1/completions", payload))
    answer = json.loads(body)
    assert status == 200
    top = answer["choices"][0]["logprobs"]["top_logprobs"][0]
    assert all(key.startswith("token_id:") for key in top)


def test_a_failed_request_is_recorded_not_raised(start_mock):
    port = start_mock("none")
    record = asyncio.run(client.stream_completion("127.0.0.1", port, {"prompt": None, "stream": True}, timeout=5))
    assert record["error"] is not None
    nothing_listens = asyncio.run(client.stream_completion("127.0.0.1", 1, {"prompt": "x"}, timeout=5))
    assert nothing_listens["error"] is not None
