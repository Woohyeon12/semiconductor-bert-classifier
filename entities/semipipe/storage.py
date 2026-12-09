import hashlib
import json
import os
import sqlite3
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    return json.loads((ROOT / "checksums.json").read_text(encoding="utf-8"))


def verify():
    files = manifest()
    for name, expected in files.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")
    print(f"Verified {len(files)} packaged files.")


@contextmanager
def single_writer(directory):
    with (directory / ".writer.lock").open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another worker is writing this output directory."
            ) from exc
        # Closing the file releases the OS lock, including after an interrupted process.
        yield


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def open_db(out, stamp):
    db = sqlite3.connect(out / "checkpoint.sqlite3", timeout=20)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY CHECK(id=1), signature TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS documents(seq INTEGER PRIMARY KEY, doc_id TEXT NOT NULL UNIQUE,
          input_sha256 TEXT NOT NULL, result TEXT NOT NULL);
        """)
        with db:
            db.execute("INSERT OR IGNORE INTO settings VALUES(1,?)", (stamp,))
            if (
                db.execute("SELECT signature FROM settings WHERE id=1").fetchone()[0]
                != stamp
            ):
                raise ValueError(
                    "Output checkpoint belongs to different inputs, weights, device or mode. Use a separate output directory."
                )
        return db
    except BaseException:
        db.close()
        raise
