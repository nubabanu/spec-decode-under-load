# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A load generator for an OpenAI-compatible server, with nothing but the standard library.

Each request streams, so the client sees when the first token arrives and when
every later piece arrives. With speculative decoding one piece can hold several
tokens. A fixed number of workers keeps the load constant: as soon as one
request ends, the next one starts (a closed loop, like `vllm bench serve
--max-concurrency`).
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any


class HttpError(Exception):
    pass


async def _open(
    host: str, port: int, method: str, path: str, body: bytes | None, accept: str
) -> tuple[int, dict[str, str], asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_connection(host, port)
    head = f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nAccept: {accept}\r\nConnection: close\r\n"
    if body is not None:
        head += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
    writer.write(head.encode() + b"\r\n" + (body or b""))
    await writer.drain()
    status_line = await reader.readline()
    if not status_line:
        writer.close()
        raise HttpError("connection closed before a response")
    parts = status_line.decode("latin-1").split(" ", 2)
    status = int(parts[1])
    headers = {}
    while True:
        line = await reader.readline()
        if line in (b"\r\n", b"\n", b""):
            break
        name, _, value = line.decode("latin-1").partition(":")
        headers[name.strip().lower()] = value.strip()
    return status, headers, reader, writer


async def _body_pieces(headers: dict[str, str], reader: asyncio.StreamReader) -> AsyncIterator[bytes]:
    """Yield the body as it arrives, for chunked, sized or close-delimited responses."""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            size_line = await reader.readline()
            if not size_line:
                return
            size = int(size_line.split(b";")[0].strip() or b"0", 16)
            if size == 0:
                await reader.readline()
                return
            data = await reader.readexactly(size)
            await reader.readline()  # the line end after each chunk
            yield data
    elif "content-length" in headers:
        remaining = int(headers["content-length"])
        while remaining > 0:
            data = await reader.read(min(remaining, 65536))
            if not data:
                return
            remaining -= len(data)
            yield data
    else:
        while True:
            data = await reader.read(65536)
            if not data:
                return
            yield data


async def fetch(
    host: str, port: int, path: str, payload: dict[str, Any] | None = None, timeout: float = 30.0
) -> tuple[int, bytes]:
    """One plain request. GET without payload, POST with a JSON payload."""

    async def run() -> tuple[int, bytes]:
        body = None if payload is None else json.dumps(payload).encode()
        status, headers, reader, writer = await _open(host, port, "GET" if body is None else "POST", path, body, "*/*")
        try:
            data = b"".join([piece async for piece in _body_pieces(headers, reader)])
        finally:
            writer.close()
        return status, data

    return await asyncio.wait_for(run(), timeout)


def _events(buffer: bytearray) -> Iterator[str]:
    """Take complete server-sent events out of the buffer and yield their data lines."""
    while True:
        cut = buffer.find(b"\n\n")
        if cut < 0:
            return
        event = bytes(buffer[:cut])
        del buffer[: cut + 2]
        for line in event.replace(b"\r", b"").split(b"\n"):
            if line.startswith(b"data:"):
                yield line[5:].strip().decode("utf-8")


async def stream_completion(host: str, port: int, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Send one streaming completion and record what came back and when."""
    record: dict[str, Any] = {
        "ttft": None,
        "latency": None,
        "chunk_times": [],
        "chunk_tokens": [],
        "text": "",
        "token_ids": None,
        "finish_reason": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "error": None,
    }
    start = time.perf_counter()

    async def run() -> None:
        body = json.dumps(payload).encode()
        status, headers, reader, writer = await _open(host, port, "POST", "/v1/completions", body, "text/event-stream")
        try:
            if status != 200:
                data = b"".join([piece async for piece in _body_pieces(headers, reader)])
                raise HttpError(f"HTTP {status}: {data[:300].decode('utf-8', 'replace')}")
            buffer = bytearray()
            texts = []
            token_ids = []
            saw_token_ids = False
            async for piece in _body_pieces(headers, reader):
                buffer.extend(piece)
                for event_data in _events(buffer):
                    if event_data == "[DONE]":
                        continue
                    message = json.loads(event_data)
                    if message.get("usage"):
                        record["prompt_tokens"] = message["usage"].get("prompt_tokens")
                        record["completion_tokens"] = message["usage"].get("completion_tokens")
                    for choice in message.get("choices") or []:
                        text = choice.get("text") or ""
                        ids = choice.get("token_ids")
                        if ids is not None:
                            saw_token_ids = True
                            token_ids.extend(ids)
                        if text or ids:
                            now = time.perf_counter() - start
                            if record["ttft"] is None:
                                record["ttft"] = now
                            record["chunk_times"].append(round(now, 6))
                            record["chunk_tokens"].append(len(ids) if ids is not None else None)
                            texts.append(text)
                        if choice.get("finish_reason"):
                            record["finish_reason"] = choice["finish_reason"]
            record["text"] = "".join(texts)
            record["token_ids"] = token_ids if saw_token_ids else None
        finally:
            writer.close()

    try:
        await asyncio.wait_for(run(), timeout)
    except (TimeoutError, OSError, asyncio.IncompleteReadError, HttpError, json.JSONDecodeError) as error:
        # A failed request is recorded and the load continues. Anything else is a bug and propagates.
        # TimeoutError is a subclass of OSError; it is named so a timeout is part of this list on purpose.
        record["error"] = f"{type(error).__name__}: {error}"
    record["latency"] = time.perf_counter() - start
    if record["completion_tokens"] is None and record["token_ids"] is not None:
        record["completion_tokens"] = len(record["token_ids"])
    return record


def completion_payload(
    request: dict[str, Any], model: str, stop_token_ids: list[int] | None, seed: int, temperature: float
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": request["prompt"],
        "max_tokens": request["max_tokens"],
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    return payload


async def run_load(
    host: str,
    port: int,
    requests: list[dict[str, Any]],
    concurrency: int,
    model: str,
    stop_token_ids: list[int] | None,
    seed: int,
    temperature: float,
    request_timeout: float = 900.0,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Send every request with `concurrency` in flight. Returns the records in request order and the wall time."""
    queue: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue()
    for index, request in enumerate(requests):
        queue.put_nowait((index, request))
    results: list[dict[str, Any] | None] = [None] * len(requests)
    run_start = time.perf_counter()
    done = 0

    async def worker() -> None:
        nonlocal done
        while True:
            try:
                index, request = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            began = time.perf_counter() - run_start
            payload = completion_payload(request, model, stop_token_ids, seed, temperature)
            record = await stream_completion(host, port, payload, request_timeout)
            record["id"] = request["id"]
            record["item_id"] = request["item_id"]
            record["t_start"] = round(began, 6)
            record["t_end"] = round(began + record["latency"], 6)
            results[index] = record
            done += 1
            if progress is not None:
                progress(done, len(requests))

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(requests)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    wall = time.perf_counter() - run_start
    return [r for r in results if r is not None], wall


async def wait_healthy(host: str, port: int, timeout: float, is_alive: Callable[[], bool] = lambda: True) -> float:
    """Wait until GET /health answers 200. Returns the seconds waited."""
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        if not is_alive():
            raise RuntimeError("the server process ended before it was ready")
        try:
            status, _ = await fetch(host, port, "/health", timeout=5)
            if status == 200:
                return time.perf_counter() - start
        except (OSError, TimeoutError, HttpError):
            pass
        await asyncio.sleep(2)
    raise TimeoutError(f"server not healthy after {timeout:.0f} s")
