"""Validate TACO SQLite files and repair a known upstream header corruption.

Three TACO-US database files in the official Hugging Face snapshot have bytes
5..28 of their SQLite header replaced by a 24-byte TLS application-data
record. The remaining bytes, page count, and database pages are intact. This
module reconstructs only those header bytes and rejects every other malformed
file.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

SQLITE_MAGIC = b"SQLite format 3\x00"
CORRUPT_PREFIX = b"SQLit\x17\x03\x03\x00\x13"
HEADER_SIZE = 100
CORRUPT_END = 29


def _validate_sqlite(path: Path, *, integrity_check: bool = False) -> None:
    """Open a database read-only and validate its schema, optionally its pages."""
    uri = f"file:{quote(str(path.resolve()), safe='/')}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
        if integrity_check:
            result = connection.execute("PRAGMA integrity_check(1)").fetchone()
            if result != ("ok",):
                raise sqlite3.DatabaseError(f"integrity check failed: {result}")


def _reconstructed_prefix(header: bytes, file_size: int) -> bytes:
    """Reconstruct bytes 0..28 using intact SQLite header fields."""
    if len(header) < HEADER_SIZE or not header.startswith(CORRUPT_PREFIX):
        raise ValueError("file does not have the known TACO header corruption")

    # The TLS record ends at offset 28. The lower three page-count bytes and
    # all later SQLite header fields remain intact. All affected TACO files
    # have fewer than 2^24 pages, so the missing high byte is zero.
    page_count = int.from_bytes(b"\x00" + header[29:32], byteorder="big")
    if page_count == 0 or file_size % page_count != 0:
        raise ValueError("cannot infer SQLite page size from file size and page count")

    page_size = file_size // page_count
    if page_size < 512 or page_size > 65536 or page_size & (page_size - 1):
        raise ValueError(f"invalid inferred SQLite page size: {page_size}")

    if int.from_bytes(header[44:48], byteorder="big") not in range(1, 5):
        raise ValueError("invalid intact schema-format field")
    if int.from_bytes(header[56:60], byteorder="big") not in (1, 2, 3):
        raise ValueError("invalid intact text-encoding field")

    page_size_bytes = b"\x00\x01" if page_size == 65536 else page_size.to_bytes(2, byteorder="big")
    change_counter = header[92:96]
    prefix = (
        SQLITE_MAGIC
        + page_size_bytes
        + bytes((1, 1, 0, 64, 32, 32))
        + change_counter
        + b"\x00"
    )
    if len(prefix) != CORRUPT_END:
        raise AssertionError(f"unexpected reconstructed prefix length: {len(prefix)}")
    return prefix


def repair_database(path: Path) -> bool:
    """Repair one affected file. Return true when a repair was performed."""
    backup_path = path.with_name(f"{path.name}.invalid-header")
    with backup_path.open("a+b") as backup_file:
        # Lock the sidecar rather than the database so SQLite can acquire its
        # own locks while the repaired pages are validated.
        fcntl.flock(backup_file, fcntl.LOCK_EX)
        with path.open("r+b") as database_file:
            header = database_file.read(HEADER_SIZE)
            if header.startswith(SQLITE_MAGIC):
                return False
            if not header.startswith(CORRUPT_PREFIX):
                raise ValueError(f"{path}: invalid SQLite header with an unknown corruption pattern")

            original_prefix = header[:CORRUPT_END]
            replacement = _reconstructed_prefix(header, os.fstat(database_file.fileno()).st_size)
            backup_file.seek(0, os.SEEK_END)
            if backup_file.tell() == 0:
                backup_file.write(original_prefix)
                backup_file.flush()
                os.fsync(backup_file.fileno())
            else:
                backup_file.seek(0)
                if backup_file.read() != original_prefix:
                    raise ValueError(f"{backup_path}: existing header backup does not match {path}")

            database_file.seek(0)
            database_file.write(replacement)
            database_file.flush()
            os.fsync(database_file.fileno())

        try:
            _validate_sqlite(path, integrity_check=True)
        except Exception:
            with path.open("r+b") as database_file:
                database_file.seek(0)
                database_file.write(original_prefix)
                database_file.flush()
                os.fsync(database_file.fileno())
            raise

        return True


def validate_and_repair(dataset_dir: Path, region: str) -> tuple[int, int]:
    """Validate one TACO region, repairing only the known upstream defect."""
    database_paths = sorted((dataset_dir / region / "databases").glob("*/*.db"))
    if not database_paths:
        raise FileNotFoundError(f"No TACO databases found for {region} under {dataset_dir}")

    repaired = 0
    for path in database_paths:
        with path.open("rb") as database_file:
            magic = database_file.read(len(SQLITE_MAGIC))
        if magic != SQLITE_MAGIC:
            repaired += int(repair_database(path))
        _validate_sqlite(path)

    return len(database_paths), repaired


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--region", choices=("us", "beijing"), required=True)
    args = parser.parse_args()

    validated, repaired = validate_and_repair(args.dataset_dir, args.region)
    print(f"TACO {args.region}: validated {validated} SQLite databases; repaired {repaired}")


if __name__ == "__main__":
    main()
