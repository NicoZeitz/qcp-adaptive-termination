"""Tests for the narrowly scoped TACO SQLite header repair."""

import sqlite3
from pathlib import Path

from scripts.repair_taco_databases import CORRUPT_END, SQLITE_MAGIC, repair_database


def test_repair_database_restores_corrupted_sqlite_header(tmp_path: Path):
    database_path = tmp_path / "taco.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE example (id INTEGER PRIMARY KEY, value TEXT)")
        connection.execute("INSERT INTO example (value) VALUES ('TACO')")

    with database_path.open("r+b") as database_file:
        original_header = database_file.read(100)
        tls_record = b"\x17\x03\x03\x00\x13" + bytes(range(19))
        database_file.seek(5)
        database_file.write(tls_record)

    corrupted_prefix = database_path.read_bytes()[:CORRUPT_END]
    assert not corrupted_prefix.startswith(SQLITE_MAGIC)

    assert repair_database(database_path) is True
    assert repair_database(database_path) is False
    assert database_path.read_bytes()[:CORRUPT_END] == original_header[:CORRUPT_END]
    assert database_path.with_name("taco.db.invalid-header").read_bytes() == corrupted_prefix

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT value FROM example").fetchone() == ("TACO",)
