# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A stand-in for `vllm serve`, for the dry run on machines without a GPU.

It speaks the same small part of the OpenAI-compatible API that the benchmark
uses (/health, /v1/models, /metrics, streaming /v1/completions with
return_token_ids, and logprobs), and it imitates speculative decoding with a
toy cost model. Its numbers mean nothing. It exists so that every script from
the client to the plots runs end to end before any GPU time is paid for.

Prompts arrive as token ids from the toy tokenizer in sdload/toytokenizer.py:
ids below 256 are the bytes of the prompt text, ids from 1000 on are output words.
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
from typing import Any

WORDS = (
    "the a of to and in is it that for on with as this be are by an or from at which not can more one "
    "model token draft verify step load batch speed cost time answer query table rows data value number "
    "first then so we you if when how why what very well good also only each other many some all"
).split()
TABLE = re.compile(r"CREATE TABLE\s+[\"`]?(\w+)", re.IGNORECASE)
OUTPUT_BASE = 1000
# Chance that a drafted token is accepted, by method and by kind of prompt.
ACCEPT = {
    "ngram": {"sql": 0.8, "chat": 0.45},
    "draft_model": {"sql": 0.75, "chat": 0.6},
    "eagle3": {"sql": 0.8, "chat": 0.65},
}
# n-gram finds nothing to propose in this share of steps.
NGRAM_MISS = {"sql": 0.1, "chat": 0.4}
# Toy cost model, in milliseconds before time scaling.
WEIGHT_READ_MS = 2.0  # one forward pass at small batch: reading the weights
ROW_MS = 0.02  # extra compute per token row in the batch
DRAFT_MS = {"none": 0.0, "ngram": 0.02, "draft_model": 0.35, "eagle3": 0.15}  # per drafted token
FP8_FACTOR = 0.75


def word_id(word: str) -> int:
    return (
        OUTPUT_BASE + WORDS.index(word)
        if word in WORDS
        else OUTPUT_BASE + len(WORDS) + int(hashlib.sha256(word.encode()).hexdigest(), 16) % 5000
    )


class Vocab:
    """Output ids to text pieces, filled as words are first used."""

    def __init__(self) -> None:
        self.pieces: dict[int, str] = {}

    def encode_words(self, words: list[str]) -> list[int]:
        ids = []
        for word in words:
            token = word_id(word)
            self.pieces.setdefault(token, word)
            ids.append(token)
        return ids

    def piece(self, token: int, first: bool) -> str:
        word = self.pieces.get(token, f"w{token}")
        return word if first else " " + word


def split_prompt(prompt: str | list[int]) -> tuple[str, list[int]]:
    """The prompt text and the output ids appended after it (for logprob queries)."""
    if isinstance(prompt, str):
        return prompt, []
    text_bytes = bytes(t for t in prompt if t < 256)
    tail = [t for t in prompt if t >= OUTPUT_BASE]
    return text_bytes.decode("utf-8", errors="replace"), tail


def target_output(text: str, max_tokens: int, vocab: Vocab) -> tuple[list[int], str]:
    """The answer the toy target gives, the same for every method and every load."""
    generator = random.Random(hashlib.sha256(text.encode()).hexdigest())
    if "Database schema" in text:
        tables = TABLE.findall(text)
        words = ["SELECT", "count(*)", "FROM", (tables[0] if tables else "t") + ";"]
    else:
        words = [generator.choice(WORDS) for _ in range(generator.randint(40, 700))]
    ids = vocab.encode_words(words)
    if len(ids) > max_tokens:
        return ids[:max_tokens], "length"
    return ids, "stop"


class Request:
    def __init__(self, key: str, kind: str, tokens: list[int], finish: str) -> None:
        self.key = key
        self.kind = kind
        self.tokens = tokens
        self.finish = finish
        self.position = 0
        self.queue: asyncio.Queue[tuple[list[int], bool]] = asyncio.Queue()


class Engine:
    def __init__(
        self,
        method: str,
        k: int,
        precision: str,
        time_scale: float,
        max_num_seqs: int,
        flip_prob: float,
        flip_min_batch: int,
    ) -> None:
        self.method = method
        self.k = k if method != "none" else 0
        self.time_scale = time_scale
        self.max_num_seqs = max_num_seqs
        self.flip_prob = flip_prob
        self.flip_min_batch = flip_min_batch
        self.speed = FP8_FACTOR if precision == "fp8" else 1.0
        self.active: list[Request] = []
        self.wake = asyncio.Event()
        self.drafts = 0
        self.draft_tokens = 0
        self.accepted = 0
        self.per_pos = [0] * max(self.k, 1)

    def add(self, request: Request) -> None:
        self.active.append(request)
        self.wake.set()

    def step_ms(self, batch: int) -> float:
        rows = batch * (self.k + 1)
        compute = max(WEIGHT_READ_MS, ROW_MS * rows) * self.speed
        return (compute + DRAFT_MS[self.method] * self.k) * self.time_scale

    async def loop(self) -> None:
        while True:
            if not self.active:
                self.wake.clear()
                await self.wake.wait()
            batch = self.active[: self.max_num_seqs]
            await asyncio.sleep(self.step_ms(len(batch)) / 1000)
            for request in batch:
                self.advance(request, len(batch))
            self.active = [r for r in self.active if r.position < len(r.tokens)]

    def advance(self, request: Request, batch: int) -> None:
        generator = random.Random(f"{request.key}:{request.position}")
        emitted = 1
        if self.method != "none":
            proposes = not (self.method == "ngram" and generator.random() < NGRAM_MISS[request.kind])
            if proposes:
                accepted = 0
                while accepted < self.k and generator.random() < ACCEPT[self.method][request.kind]:
                    accepted += 1
                self.drafts += 1
                self.draft_tokens += self.k
                self.accepted += accepted
                for position in range(accepted):
                    self.per_pos[position] += 1
                emitted = accepted + 1
        start = request.position
        end = min(len(request.tokens), start + emitted)
        new = list(request.tokens[start:end])
        if (
            self.flip_prob > 0
            and batch >= self.flip_min_batch
            and new
            and random.Random(f"flip:{request.key}:{start}:{batch}").random() < self.flip_prob
        ):
            new[0] += 1  # a wrong token, as a batch-dependent rounding error might give
        request.position = end
        request.queue.put_nowait((new, end >= len(request.tokens)))

    def metrics_text(self) -> str:
        lines = [
            "# HELP vllm:num_requests_running Requests in the batch.",
            "# TYPE vllm:num_requests_running gauge",
            f'vllm:num_requests_running{{engine="0",model_name="target"}} {len(self.active)}.0',
        ]
        if self.method != "none":
            labels = 'engine="0",model_name="target"'
            lines += [
                "# TYPE vllm:spec_decode_num_drafts_total counter",
                f"vllm:spec_decode_num_drafts_total{{{labels}}} {self.drafts}.0",
                "# TYPE vllm:spec_decode_num_draft_tokens_total counter",
                f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} {self.draft_tokens}.0",
                "# TYPE vllm:spec_decode_num_accepted_tokens_total counter",
                f"vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {self.accepted}.0",
                "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter",
            ]
            for position in range(self.k):
                lines.append(
                    f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{position}"}} '
                    f"{self.per_pos[position]}.0"
                )
        return "\n".join(lines) + "\n"


async def read_request(reader: asyncio.StreamReader) -> tuple[str, str, bytes] | None:
    line = await reader.readline()
    if not line:
        return None
    method, path, _ = line.decode("latin-1").split(" ", 2)
    headers = {}
    while True:
        header = await reader.readline()
        if header in (b"\r\n", b"\n", b""):
            break
        name, _, value = header.decode("latin-1").partition(":")
        headers[name.strip().lower()] = value.strip()
    body = b""
    if "content-length" in headers:
        body = await reader.readexactly(int(headers["content-length"]))
    return method, path, body


def respond(writer: asyncio.StreamWriter, status: int, body: bytes, content_type: str = "application/json") -> None:
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "Error")
    writer.write(
        f"HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )


def chunk(writer: asyncio.StreamWriter, data: str) -> None:
    payload = data.encode()
    writer.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")


def logprobs_answer(vocab: Vocab, payload: dict[str, Any]) -> dict[str, Any]:
    """One next token with its top logprobs, for the mismatch diagnosis."""
    text, tail = split_prompt(payload["prompt"])
    tokens, _ = target_output(text, 10_000, vocab)
    position = len(tail)
    top = tokens[position] if position < len(tokens) else OUTPUT_BASE
    runner_up = top + 1
    margin = 0.001 if random.Random(f"tie:{text}:{position}").random() < 0.5 else 2.5
    top_logprobs = {f"token_id:{top}": -0.05, f"token_id:{runner_up}": -0.05 - margin}
    prompt_tokens = len(payload["prompt"])
    completion_tokens = 1
    return {
        "id": "cmpl-mock",
        "object": "text_completion",
        "model": "target",
        "choices": [
            {
                "index": 0,
                "text": vocab.piece(top, True),
                "token_ids": [top],
                "finish_reason": "length",
                "logprobs": {
                    "tokens": [f"token_id:{top}"],
                    "token_logprobs": [-0.05],
                    "top_logprobs": [top_logprobs],
                    "text_offset": [0],
                },
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def handle(engine: Engine, vocab: Vocab, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        parsed = await read_request(reader)
        if parsed is None:
            return
        method, path, body = parsed
        if path == "/health":
            respond(writer, 200, b"")
        elif path == "/v1/models":
            respond(writer, 200, json.dumps({"object": "list", "data": [{"id": "target"}]}).encode())
        elif path == "/metrics":
            respond(writer, 200, engine.metrics_text().encode(), "text/plain; version=0.0.4")
        elif path == "/v1/completions" and method == "POST":
            payload = json.loads(body)
            if payload.get("prompt") is None:
                respond(writer, 400, b'{"error": "missing prompt"}')
            elif not payload.get("stream"):
                respond(writer, 200, json.dumps(logprobs_answer(vocab, payload)).encode())
            else:
                await stream(engine, vocab, payload, writer)
        else:
            respond(writer, 404, b"{}")
        await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


async def stream(engine: Engine, vocab: Vocab, payload: dict[str, Any], writer: asyncio.StreamWriter) -> None:
    text, _ = split_prompt(payload["prompt"])
    tokens, finish = target_output(text, int(payload.get("max_tokens", 16)), vocab)
    kind = "sql" if "Database schema" in text else "chat"
    request = Request(key=hashlib.sha256(text.encode()).hexdigest(), kind=kind, tokens=tokens, finish=finish)
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )
    engine.add(request)
    sent = 0
    prompt_tokens = len(payload["prompt"]) if isinstance(payload["prompt"], list) else len(text)
    while True:
        new, finished = await request.queue.get()
        pieces = "".join(vocab.piece(t, first=(sent + i == 0)) for i, t in enumerate(new))
        sent += len(new)
        choice: dict[str, Any] = {
            "index": 0,
            "text": pieces,
            "logprobs": None,
            "finish_reason": request.finish if finished else None,
        }
        if payload.get("return_token_ids"):
            choice["token_ids"] = new
        chunk(
            writer,
            "data: "
            + json.dumps({"id": "cmpl-mock", "object": "text_completion", "model": "target", "choices": [choice]})
            + "\n\n",
        )
        await writer.drain()
        if finished:
            break
    if (payload.get("stream_options") or {}).get("include_usage"):
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": sent, "total_tokens": prompt_tokens + sent}
        chunk(writer, "data: " + json.dumps({"id": "cmpl-mock", "choices": [], "usage": usage}) + "\n\n")
    chunk(writer, "data: [DONE]\n\n")
    writer.write(b"0\r\n\r\n")


async def serve(args: argparse.Namespace) -> None:
    engine = Engine(
        args.method, args.k, args.precision, args.time_scale, args.max_num_seqs, args.flip_prob, args.flip_min_batch
    )
    vocab = Vocab()
    server = await asyncio.start_server(lambda r, w: handle(engine, vocab, r, w), args.host, args.port)
    print("MOCK ENGINE: numbers from this server mean nothing.", flush=True)
    print("GPU KV cache size: 123,456 tokens", flush=True)
    print("Maximum concurrency for 8,192 tokens per request: 15.07x", flush=True)
    print(f"mock serving method={args.method} k={args.k} on {args.host}:{args.port}", flush=True)
    loop_task = asyncio.create_task(engine.loop())
    async with server:
        await server.serve_forever()
    loop_task.cancel()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--method", default="none", choices=["none", "ngram", "draft_model", "eagle3"])
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--flip-prob", type=float, default=0.0)
    parser.add_argument("--flip-min-batch", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
