import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sdload import fixtures

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def db_path(tmp_path):
    """A small SQLite database with singers, two of them with the same name and age."""
    path = tmp_path / "concert.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER);
        CREATE TABLE concert (id INTEGER PRIMARY KEY, singer_id INTEGER REFERENCES singer(id));
        INSERT INTO singer (name, age) VALUES ('Ada', 30), ('Ben', 41), ('Cem', 52), ('Ada', 30);
        INSERT INTO concert VALUES (1, 1), (2, 1), (3, 2);
        """
    )
    connection.close()
    return path


@pytest.fixture
def data_dir(tmp_path):
    target = tmp_path / "data"
    fixtures.make(target)
    return target


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def start_mock():
    """Start mock servers on free ports; all are stopped after the test."""
    processes = []

    def start(method="none", k=0, flip_prob=0.0, flip_min_batch=1_000_000, time_scale=0.05):
        port = free_port()
        process = subprocess.Popen(
            [sys.executable, "-m", "sdload.mock_server", "--port", str(port), "--method", method, "--k", str(k),
             "--time-scale", str(time_scale), "--flip-prob", str(flip_prob), "--flip-min-batch", str(flip_min_batch)],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        processes.append(process)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    return port
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("mock server did not start")

    yield start
    for process in processes:
        process.terminate()
        process.wait(timeout=10)
