# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import sqlite3
from pathlib import Path

import pytest

from sdload import sql
from sdload.sql import check_answer, extract_sql, has_order_by, read_schema, run_query, same_result


def test_query_in_a_code_block() -> None:
    assert extract_sql("```sql\nSELECT name\nFROM singer;\n```") == "SELECT name\nFROM singer"


def test_sqlite3_fence_and_cte_with_leading_prose() -> None:
    fenced = "```sqlite3\nWITH older AS (SELECT id FROM singer WHERE age > 35) SELECT count(*) FROM older;\n```"
    assert extract_sql(fenced) == "WITH older AS (SELECT id FROM singer WHERE age > 35) SELECT count(*) FROM older"
    prose_cte = (
        "We can compute this with a CTE:\n"
        "WITH older AS (SELECT id FROM singer WHERE age > 35) SELECT count(*) FROM older;"
    )
    assert extract_sql(prose_cte) == "WITH older AS (SELECT id FROM singer WHERE age > 35) SELECT count(*) FROM older"


def test_sentences_around_the_code_block_are_dropped() -> None:
    answer = "Here is the query:\n```sql\nSELECT count(*) FROM singer;\n```\nIt counts all singers."
    assert extract_sql(answer) == "SELECT count(*) FROM singer"


def test_semicolon_inside_quotes_does_not_end_the_query() -> None:
    assert extract_sql("SELECT * FROM t WHERE name = 'a;b';") == "SELECT * FROM t WHERE name = 'a;b'"


def test_answer_without_query() -> None:
    assert extract_sql("I cannot answer this question.") == ""


def test_run_query_cannot_change_the_database(db_path: Path) -> None:
    with pytest.raises(sqlite3.Error):
        run_query(db_path, "DELETE FROM singer")
    assert run_query(db_path, "SELECT count(*) FROM singer") == [(4,)]


def test_run_query_stops_a_query_that_runs_too_long(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sql, "TIMEOUT_SECONDS", 0.2)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    with pytest.raises(sqlite3.Error):
        run_query(db_path, endless)


def test_bag_and_order_comparison() -> None:
    assert same_result([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not same_result([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert not same_result([(1,)], [(1,), (1,)], ordered=False)
    assert same_result([(1 / 3,)], [(0.3333333333,)], ordered=True)


def test_check_answer(db_path: Path) -> None:
    assert check_answer(db_path, "SELECT count(*) FROM singer", "SELECT count(id) FROM singer") == (True, "")
    correct, note = check_answer(db_path, "SELECT nothing FROM nowhere", "SELECT 1")
    assert not correct and note.startswith("SQLite error")
    assert has_order_by("select a from t order  by a")


def test_order_is_required_only_when_the_gold_sql_has_order_by(db_path: Path) -> None:
    """The copied execution rule: row order matters only if the gold query orders."""
    plain = "SELECT name, age FROM singer"
    ordered = "SELECT name, age FROM singer ORDER BY age, name"
    reversed_rows = "SELECT name, age FROM singer ORDER BY age DESC, name DESC"
    assert run_query(db_path, plain) != run_query(db_path, reversed_rows)
    assert run_query(db_path, ordered) != run_query(db_path, reversed_rows)
    assert check_answer(db_path, reversed_rows, plain) == (True, "")
    assert check_answer(db_path, reversed_rows, ordered) == (False, "")
    assert check_answer(db_path, ordered, ordered) == (True, "")


def test_read_schema(db_path: Path) -> None:
    schema = read_schema(db_path)
    assert schema.startswith("CREATE TABLE singer") and "CREATE TABLE concert" in schema
