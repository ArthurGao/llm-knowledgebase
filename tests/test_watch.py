import os
import threading
import time
from collections.abc import Callable, Iterator

import pytest
from conftest import DownEmbedder, MakeKb, wait_until

from llm_kb.config import MachineConfig
from llm_kb.index import Index
from llm_kb.service import KbService
from llm_kb.watch import watch_kb

MachineCfg = Callable[..., MachineConfig]
FILES = {"a.md": "# A\n\nalpha original words\n", "x/doc.md": "# X\n\nxylophone notes\n"}


@pytest.fixture
def watched(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> Iterator[KbService]:
    root = make_kb(dict(FILES))
    cfg = machine_config(root)
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    service.reconcile()
    stop = threading.Event()
    thread = threading.Thread(
        target=watch_kb, args=(service,), kwargs={"debounce_ms": 100, "stop": stop}, daemon=True
    )
    thread.start()
    time.sleep(0.3)  # the watcher is subscribed before the test changes anything
    yield service
    stop.set()
    thread.join(5)
    service.close()


def _paths(service: KbService, query: str) -> list[str]:
    return [h["path"] for h in service.search(query)["hits"]]


def test_watch_new_file_becomes_searchable(watched: KbService) -> None:
    (watched.root / "b.md").write_text("# B\n\nbanana zeppelin\n")
    assert wait_until(lambda: watched.state.get("b.md") is not None)
    assert _paths(watched, "banana zeppelin")[0] == "b.md"


def test_watch_delete_removes_from_index(watched: KbService) -> None:
    (watched.root / "a.md").unlink()
    assert wait_until(lambda: watched.state.get("a.md") is None)
    assert "a.md" not in watched.index.doc_ids()  # type: ignore[union-attr]


def test_watch_atomic_rename_indexes_final_text(watched: KbService) -> None:
    tmp = watched.root / "a.md.tmp"
    tmp.write_text("# A\n\nfirst saved quokka\n")
    os.replace(tmp, watched.root / "a.md")
    time.sleep(0.05)
    (watched.root / "a.md").write_text("# A\n\nsecond saved wombat\n")
    final = (watched.root / "a.md").read_bytes()
    import hashlib

    want = hashlib.sha256(final).hexdigest()
    assert wait_until(lambda: (s := watched.state.get("a.md")) is not None and s.sha256 == want)
    assert _paths(watched, "second saved wombat")[0] == "a.md"
    assert watched.state.get("a.md.tmp") is None


def test_watch_config_change_reconciles(watched: KbService) -> None:
    (watched.root / ".llm-kb.toml").write_text('exclude = ["x/**"]\n')
    assert wait_until(lambda: watched.state.get("x/doc.md") is None)
    assert "x/doc.md" not in watched.index.doc_ids()  # type: ignore[union-attr]
    assert "x/doc.md" not in _paths(watched, "xylophone notes")


def test_watch_ignores_non_kb_file(watched: KbService) -> None:
    (watched.root / "notes.txt").write_text("plain text")
    (watched.root / "c.md").write_text("# C\n\nmarker\n")  # a KB change after it, as a barrier
    assert wait_until(lambda: watched.state.get("c.md") is not None)
    assert watched.state.get("notes.txt") is None


def test_watcher_survives_unexpected_error(
    watched: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = watched.sync_changed
    failures: list[int] = []

    def flaky(rels: object) -> None:
        if not failures:
            failures.append(1)
            raise ValueError("unexpected")
        real(rels)  # type: ignore[arg-type]

    monkeypatch.setattr(watched, "sync_changed", flaky)
    (watched.root / "first.md").write_text("# First\n\nlost to the error\n")
    assert wait_until(lambda: bool(failures))
    time.sleep(0.3)
    (watched.root / "second.md").write_text("# Second\n\nafter the error\n")
    assert wait_until(lambda: watched.state.get("second.md") is not None)


def test_watch_sees_a_tool_created_page_deleted_and_a_tool_edited_page_deleted(
    watched: KbService,
) -> None:
    """macOS FSEvents reports later events of a file made by hard-linking a temp file under the
    temp file's name: a page kb_create made that way and then deleted stayed in the index
    (found live 2026-12-06)."""
    watched.create("made.md", "# Made\n\nokapi\n", "r")
    watched.edit("x/doc.md", "xylophone notes", "xylophone tunes", "r")
    time.sleep(0.5)  # the watcher's own events for the writes have passed
    (watched.root / "made.md").unlink()
    (watched.root / "x/doc.md").unlink()
    assert wait_until(lambda: watched.state.get("made.md") is None)
    assert wait_until(lambda: watched.state.get("x/doc.md") is None)
