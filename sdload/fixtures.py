# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A tiny stand-in for Spider and MT-Bench, for the dry run and the tests.

    python -m sdload.fixtures tests_data

Writes <dir>/spider/dev.json, two SQLite databases and <dir>/mtbench/question.jsonl
in the same layout as the real data. The questions are made up.
"""

import json
import sqlite3
import sys
from pathlib import Path

DATABASES = {
    "concert": """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        CREATE TABLE concert (id INTEGER PRIMARY KEY, singer_id INTEGER REFERENCES singer(id), year INTEGER);
        INSERT INTO singer VALUES (1, 'Ada', 30), (2, 'Ben', 41), (3, 'Cem', 52);
        INSERT INTO concert VALUES (1, 1, 2014), (2, 1, 2015), (3, 2, 2015);
    """,
    "pets": """
        CREATE TABLE pet (id INTEGER PRIMARY KEY, kind TEXT, weight REAL);
        INSERT INTO pet VALUES (1, 'cat', 4.2), (2, 'dog', 12.5), (3, 'cat', 3.9), (4, 'fish', 0.1);
    """,
}
QUESTIONS = [
    ("concert", "How many singers are there?", "SELECT count(*) FROM singer"),
    ("concert", "What are the names of all singers?", "SELECT name FROM singer"),
    ("concert", "How many concerts were there in 2015?", "SELECT count(*) FROM concert WHERE year = 2015"),
    ("concert", "What is the average age of singers?", "SELECT avg(age) FROM singer"),
    ("concert", "List singer names by age.", "SELECT name FROM singer ORDER BY age"),
    ("concert", "How many concerts are there?", "SELECT count(*) FROM concert"),
    ("pets", "How many pets are there?", "SELECT count(*) FROM pet"),
    ("pets", "How many cats are there?", "SELECT count(*) FROM pet WHERE kind = 'cat'"),
    ("pets", "What is the heaviest weight?", "SELECT max(weight) FROM pet"),
    ("pets", "List all kinds.", "SELECT DISTINCT kind FROM pet"),
]
CHAT = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]


def make(target: Path) -> None:
    spider = target / "spider"
    for name, script in DATABASES.items():
        path = spider / "database" / name / f"{name}.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        connection = sqlite3.connect(path)
        connection.executescript(script)
        connection.close()
    dev = [{"db_id": db, "question": q, "query": sql} for db, q, sql in QUESTIONS]
    (spider / "dev.json").write_text(json.dumps(dev, indent=1), encoding="utf-8")
    mtbench = target / "mtbench"
    mtbench.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "question_id": 81 + i,
                "category": CHAT[i % len(CHAT)],
                "turns": [f"Made-up chat prompt number {i} about {CHAT[i % len(CHAT)]}.", "Again."],
            }
        )
        for i in range(16)
    ]
    (mtbench / "question.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make(Path(sys.argv[1]))
    print(f"fixtures written to {sys.argv[1]}")
