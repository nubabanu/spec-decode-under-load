"""Cut the answer of the model down to one SQL statement, and run it on SQLite.

Copied from sql-under-compression (sqlbench/sqlclean.py and sqlbench/sqlexec.py,
commit 1dfa47d), so that both benchmarks score SQL the same way.
"""

import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

# The start of a ``` code block, with a language name such as "sql" if there is one.
FENCE_START = r"```(?:[a-zA-Z]+\n)?"
CODE_BLOCK = re.compile(FENCE_START + r"(.*?)```", re.DOTALL)
SELECT_WORD = re.compile(r"\bselect\b", re.IGNORECASE)
STARTS_WITH_WITH = re.compile(r"with\b", re.IGNORECASE)
ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)
MAX_ROWS = 100_000
TIMEOUT_SECONDS = 30


def extract_sql(answer: str) -> str:
    """Return the first SQL statement in `answer`, or "" if there is none."""
    block = CODE_BLOCK.search(answer)
    if block:
        text = block.group(1)
    else:
        text = re.sub(FENCE_START, "", answer)  # a code block that was never closed
    text = text.strip()

    # A query starts with SELECT, or with WITH if it defines a helper table first.
    if not STARTS_WITH_WITH.match(text):
        select = SELECT_WORD.search(text)
        if not select:
            return ""
        text = text[select.start():]

    # Cut at the first semicolon that really ends a statement.
    for position, character in enumerate(text):
        if character == ";" and sqlite3.complete_statement(text[: position + 1]):
            return text[:position].strip()
    return text.strip()


def open_read_only(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file so that no query can change it."""
    connection = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    # Some Spider databases contain text that is not valid UTF-8.
    connection.text_factory = lambda data: data.decode("utf-8", errors="replace")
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


def run_query(db_path: str | Path, sql: str) -> list[tuple]:
    """Run one query and return its rows. Too slow or too many rows raises sqlite3.Error."""
    connection = open_read_only(db_path)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    connection.set_progress_handler(lambda: time.monotonic() > deadline, 100_000)
    try:
        rows = connection.execute(sql).fetchmany(MAX_ROWS + 1)
    finally:
        connection.close()
    if len(rows) > MAX_ROWS:
        raise sqlite3.DataError(f"more than {MAX_ROWS} rows")
    return rows


def has_order_by(sql: str) -> bool:
    return ORDER_BY.search(sql) is not None


def _round_floats(row: tuple) -> tuple:
    return tuple(round(value, 6) if isinstance(value, float) else value for value in row)


def same_result(predicted: list[tuple], gold: list[tuple], ordered: bool) -> bool:
    """Same rows. Same row order only if `ordered`; otherwise compared as a bag."""
    predicted = [_round_floats(row) for row in predicted]
    gold = [_round_floats(row) for row in gold]
    if ordered:
        return predicted == gold
    return Counter(predicted) == Counter(gold)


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
