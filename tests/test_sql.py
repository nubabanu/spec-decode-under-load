import sqlite3

import pytest

from sdload import sql
from sdload.sql import check_answer, extract_sql, has_order_by, read_schema, run_query, same_result


def test_query_in_a_code_block():
    assert extract_sql("```sql\nSELECT name\nFROM singer;\n```") == "SELECT name\nFROM singer"


def test_sentences_around_the_code_block_are_dropped():
    answer = "Here is the query:\n```sql\nSELECT count(*) FROM singer;\n```\nIt counts all singers."
    assert extract_sql(answer) == "SELECT count(*) FROM singer"


def test_semicolon_inside_quotes_does_not_end_the_query():
    assert extract_sql("SELECT * FROM t WHERE name = 'a;b';") == "SELECT * FROM t WHERE name = 'a;b'"


def test_answer_without_query():
    assert extract_sql("I cannot answer this question.") == ""


def test_run_query_cannot_change_the_database(db_path):
    with pytest.raises(sqlite3.Error):
        run_query(db_path, "DELETE FROM singer")
    assert run_query(db_path, "SELECT count(*) FROM singer") == [(4,)]


def test_run_query_stops_a_query_that_runs_too_long(db_path, monkeypatch):
    monkeypatch.setattr(sql, "TIMEOUT_SECONDS", 0.2)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    with pytest.raises(sqlite3.Error):
        run_query(db_path, endless)


def test_bag_and_order_comparison():
    assert same_result([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not same_result([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert not same_result([(1,)], [(1,), (1,)], ordered=False)
    assert same_result([(1 / 3,)], [(0.3333333333,)], ordered=True)


def test_check_answer(db_path):
    assert check_answer(db_path, "SELECT count(*) FROM singer", "SELECT count(id) FROM singer") == (True, "")
    correct, note = check_answer(db_path, "SELECT nothing FROM nowhere", "SELECT 1")
    assert not correct and note.startswith("SQLite error")
    assert has_order_by("select a from t order  by a")


def test_read_schema(db_path):
    schema = read_schema(db_path)
    assert schema.startswith("CREATE TABLE singer") and "CREATE TABLE concert" in schema
