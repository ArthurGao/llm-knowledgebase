from pathlib import Path

from llm_kb.state import StateDB


def test_state_pending_roundtrip(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.sqlite")
    db.mark_pending("a.md", "h1", "down")
    db.mark_pending("a.md", "h1", "down again")
    s = db.get("a.md")
    assert s is not None
    assert (s.outcome, s.error, s.attempts, s.sha256) == ("pending", "down again", 2, "h1")
    assert [p.path for p in db.pending()] == ["a.md"]
    db.mark_ok("a.md", "h2")
    s = db.get("a.md")
    assert s is not None
    assert (s.outcome, s.error, s.attempts, s.sha256) == ("ok", None, 0, "h2")
    assert db.pending() == []
    assert db.all_paths() == {"a.md"}
    db.remove("a.md")
    assert db.get("a.md") is None


def test_state_survives_reopen(tmp_path: Path) -> None:
    StateDB(tmp_path / "s.sqlite").mark_ok("a.md", "h")
    s = StateDB(tmp_path / "s.sqlite").get("a.md")
    assert s is not None and s.sha256 == "h"


def test_state_all_and_indexed_count(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "s.sqlite")
    db.mark_ok("b.md", "h2")
    db.mark_ok("a.md", "h1")
    db.mark_pending("c.md", None, "down")
    assert [(s.path, s.outcome) for s in db.all()] == [
        ("a.md", "ok"),
        ("b.md", "ok"),
        ("c.md", "pending"),
    ]
    assert db.indexed_count() == 2
    assert db.all_paths() == {"a.md", "b.md", "c.md"}


def test_state_opens_table_without_meta_column(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE files (path TEXT PRIMARY KEY, sha256 TEXT, outcome TEXT NOT NULL,"
            " error TEXT, attempts INTEGER NOT NULL, updated_at TEXT NOT NULL)"
        )
        db.execute("INSERT INTO files VALUES ('a.md', 'h', 'ok', NULL, 0, 't')")
    state = StateDB(path)
    s = state.get("a.md")
    assert s is not None
    assert (s.sha256, s.meta) == ("h", None)
    state.mark_ok("a.md", "h", '{"scope": "root"}')
    s = state.get("a.md")
    assert s is not None
    assert s.meta == '{"scope": "root"}'
