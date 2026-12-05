"""Per-file sync state (design §7.3), kept by the tool beside the index: lite-rag's own document
hash covers title and metadata too, so it cannot say whether the *file* changed."""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

Outcome = Literal["ok", "pending"]
_COLUMNS = "path, sha256, outcome, error, attempts, updated_at, meta"


@dataclass(frozen=True)
class FileState:
    path: str
    sha256: str | None
    outcome: Outcome
    error: str | None
    attempts: int
    updated_at: str
    meta: str | None  # the metadata the index holds for the file (JSON of DocMeta)


class StateDB:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha256 TEXT,"
            " outcome TEXT NOT NULL, error TEXT, attempts INTEGER NOT NULL,"
            " updated_at TEXT NOT NULL)"
        )
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(files)")}
        if "meta" not in columns:  # tables created before metadata was tracked
            self._db.execute("ALTER TABLE files ADD COLUMN meta TEXT")

    def _rows(self, where: str = "", *args: object) -> list[FileState]:
        sql = f"SELECT {_COLUMNS} FROM files {where}"
        with self._lock:
            return [FileState(*row) for row in self._db.execute(sql, args).fetchall()]

    def _exec(self, sql: str, *args: object) -> None:
        with self._lock:
            self._db.execute(sql, args)

    def get(self, path: str) -> FileState | None:
        rows = self._rows("WHERE path = ?", path)
        return rows[0] if rows else None

    def mark_ok(self, path: str, sha256: str, meta: str | None = None) -> None:
        self._exec(
            f"INSERT INTO files ({_COLUMNS}) VALUES (?, ?, 'ok', NULL, 0, ?, ?)"
            " ON CONFLICT(path) DO UPDATE SET sha256 = excluded.sha256, outcome = 'ok',"
            " error = NULL, attempts = 0, updated_at = excluded.updated_at, meta = excluded.meta",
            path,
            sha256,
            now_iso(),
            meta,
        )

    def mark_pending(self, path: str, sha256: str | None, error: str) -> None:
        self._exec(
            f"INSERT INTO files ({_COLUMNS}) VALUES (?, ?, 'pending', ?, 1, ?, NULL)"
            " ON CONFLICT(path) DO UPDATE SET"
            " sha256 = excluded.sha256, outcome = 'pending', error = excluded.error,"
            " attempts = files.attempts + 1, updated_at = excluded.updated_at",
            path,
            sha256,
            error,
            now_iso(),
        )

    def remove(self, path: str) -> None:
        self._exec("DELETE FROM files WHERE path = ?", path)

    def pending(self) -> list[FileState]:
        return self._rows("WHERE outcome = 'pending' ORDER BY path")

    def all(self) -> list[FileState]:
        return self._rows("ORDER BY path")

    def all_paths(self) -> set[str]:
        with self._lock:
            return {row[0] for row in self._db.execute("SELECT path FROM files")}

    def indexed_count(self) -> int:
        with self._lock:
            (n,) = self._db.execute("SELECT COUNT(*) FROM files WHERE outcome = 'ok'").fetchone()
        return int(n)

    def close(self) -> None:
        with self._lock:
            self._db.close()


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
