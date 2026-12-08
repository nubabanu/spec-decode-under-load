# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Cut the answer of the model down to one SQL statement, and run it on SQLite.

Copied from sql-under-compression (sqlbench/sqlclean.py and sqlbench/sqlexec.py,
commit 1dfa47d), so that both benchmarks score SQL the same way.
"""

import re
import sqlite3
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# The start of a ``` code block, with a language name such as "sql" or "sqlite3" if there is one.
FENCE_START = r"```(?:[a-zA-Z0-9_+-]+\n)?"
CODE_BLOCK = re.compile(FENCE_START + r"(.*?)```", re.DOTALL)
CTE_OR_SELECT = re.compile(
    r"\b(?:with\s+(?:recursive\s+)?[a-zA-Z_\"`\[][a-zA-Z0-9_\"`\]]*(?:\s*\([^)]*\))?\s+as\s*\(|select\b)",
    re.IGNORECASE,
)
ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)
MAX_ROWS = 100_000
TIMEOUT_SECONDS = 30.0


def extract_sql(answer: str) -> str:
    """Return the first SQL statement in `answer`, or "" if there is none."""
    block = CODE_BLOCK.search(answer)
    text = block.group(1) if block else re.sub(FENCE_START, "", answer)
    text = text.strip()

    # A query starts with SELECT, or with WITH [RECURSIVE] <name> AS ( if it defines a CTE first.
    start = CTE_OR_SELECT.search(text)
    if not start:
        return ""
    text = text[start.start() :]

    # Cut at the first semicolon that really ends a statement.
    for position, character in enumerate(text):
        if character == ";" and sqlite3.complete_statement(text[: position + 1]):
            return text[:position].strip()
    return text.strip()


def open_read_only(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file so that no query can change it."""
    connection = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)

    # Some Spider databases contain text that is not valid UTF-8. SQLite calls text_factory itself.
    def factory(data: bytes) -> str:
        return data.decode("utf-8", errors="replace")

    connection.text_factory = factory
    if connection.text_factory is not factory:
        raise RuntimeError("sqlite did not keep text_factory")
    return connection


def read_schema(db_path: str | Path) -> str:
    """Return the CREATE TABLE statements of a SQLite database as one text."""
    connection = open_read_only(db_path)
    try:
        rows = connection.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY rowid"
        ).fetchall()
    finally:
        connection.close()
    return "\n\n".join(row[0].strip() for row in rows)


def run_query(db_path: str | Path, sql: str) -> list[tuple[Any, ...]]:
    """Run one query and return its rows. Too slow or too many rows raises sqlite3.Error."""
    connection = open_read_only(db_path)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 100_000)
    try:
        rows: list[tuple[Any, ...]] = connection.execute(sql).fetchmany(MAX_ROWS + 1)
    finally:
        connection.close()
    if len(rows) > MAX_ROWS:
        raise sqlite3.DataError(f"more than {MAX_ROWS} rows")
    return rows


def has_order_by(sql: str) -> bool:
    return ORDER_BY.search(sql) is not None


def _round_floats(row: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(round(value, 6) if isinstance(value, float) else value for value in row)


def same_result(predicted: Sequence[tuple[Any, ...]], gold: Sequence[tuple[Any, ...]], ordered: bool) -> bool:
    """Same rows. Same row order only if `ordered`; otherwise compared as a bag."""
    pred_rounded = [_round_floats(row) for row in predicted]
    gold_rounded = [_round_floats(row) for row in gold]
    if ordered:
        return pred_rounded == gold_rounded
    return Counter(pred_rounded) == Counter(gold_rounded)


def check_answer(db_path: str | Path, predicted_sql: str, gold_sql: str) -> tuple[bool, str]:
    """Return (correct, note). The note says why an answer could not be run."""
    if not predicted_sql:
        return False, "no SQL in the answer"
    gold_rows = run_query(db_path, gold_sql)
    try:
        predicted_rows = run_query(db_path, predicted_sql)
    except sqlite3.Error as error:
        return False, f"SQLite error: {error}"
    return same_result(predicted_rows, gold_rows, ordered=has_order_by(gold_sql)), ""
