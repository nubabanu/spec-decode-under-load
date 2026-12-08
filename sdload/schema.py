# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The shape of a result file, checked before it is written and before it is read.

One result file holds one run: one server configuration, one workload, one load level.
"""

from typing import Any

SCHEMA_VERSION = 1

RUN_FIELDS = {
    "schema_version": int,
    "run_id": str,
    "engine": str,
    "server": dict,
    "workload": dict,
    "concurrency": int,
    "started_at": str,
    "wall_seconds": float,
    "requests": list,
    "spec_counters": (dict, type(None)),
    "versions": dict,
}
SERVER_FIELDS = {"name": str, "precision": str, "method": str, "num_speculative_tokens": int}
WORKLOAD_FIELDS = {"name": str, "max_tokens": int, "prompts": int}
REQUEST_FIELDS = {
    "id": str,
    "item_id": str,
    "ttft": (float, type(None)),
    "latency": float,
    "t_start": float,
    "t_end": float,
    "chunk_times": list,
    "text": str,
    "token_ids": (list, type(None)),
    "finish_reason": (str, type(None)),
    "completion_tokens": (int, type(None)),
    "error": (str, type(None)),
}
ENGINES = {"vllm", "mock"}
METHODS = {"none", "ngram", "draft_model", "eagle3"}


class SchemaError(ValueError):
    pass


def _check_fields(document: Any, fields: dict[str, Any], where: str) -> None:
    if not isinstance(document, dict):
        raise SchemaError(f"{where} must be an object")
    for name, kind in fields.items():
        if name not in document:
            raise SchemaError(f"{where} has no field '{name}'")
        value = document[name]
        # An int is fine where a float is expected, a bool is never a number here.
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            continue
        if isinstance(value, bool) and kind in (int, float):
            raise SchemaError(f"{where}.{name} must be a number, not a bool")
        if not isinstance(value, kind):
            raise SchemaError(f"{where}.{name} has type {type(value).__name__}")


def validate_run(document: dict[str, Any]) -> dict[str, Any]:
    """Raise SchemaError if the document is not a complete result file. Returns it unchanged."""
    _check_fields(document, RUN_FIELDS, "run")
    if document["schema_version"] != SCHEMA_VERSION:
        raise SchemaError(f"schema_version {document['schema_version']} is not {SCHEMA_VERSION}")
    if document["engine"] not in ENGINES:
        raise SchemaError(f"unknown engine {document['engine']}")
    _check_fields(document["server"], SERVER_FIELDS, "run.server")
    if document["server"]["method"] not in METHODS:
        raise SchemaError(f"unknown method {document['server']['method']}")
    _check_fields(document["workload"], WORKLOAD_FIELDS, "run.workload")
    if document["concurrency"] < 1:
        raise SchemaError("concurrency must be at least 1")
    if not document["requests"]:
        raise SchemaError("a run without requests")
    seen = set()
    for index, record in enumerate(document["requests"]):
        _check_fields(record, REQUEST_FIELDS, f"run.requests[{index}]")
        if record["id"] in seen:
            raise SchemaError(f"request id {record['id']} appears twice")
        seen.add(record["id"])
        if (
            record["token_ids"] is not None
            and record["completion_tokens"] is not None
            and len(record["token_ids"]) != record["completion_tokens"]
        ):
            raise SchemaError(
                f"request {record['id']}: {len(record['token_ids'])} token ids "
                f"but completion_tokens is {record['completion_tokens']}"
            )
        if record["t_end"] < record["t_start"]:
            raise SchemaError(f"request {record['id']} ends before it starts")
    counters = document["spec_counters"]
    if counters is not None:
        for key in ("num_drafts", "num_draft_tokens", "num_accepted_tokens", "accepted_per_position"):
            if key not in counters:
                raise SchemaError(f"spec_counters has no '{key}'")
        if counters["num_accepted_tokens"] > counters["num_draft_tokens"]:
            raise SchemaError("more accepted than drafted tokens")
    return document
