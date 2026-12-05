import threading
import time
from collections.abc import Callable
from pathlib import Path

from conftest import DownEmbedder, MakeKb, git

from llm_kb.config import KbConfig, MachineConfig, RemotePolicy
from llm_kb.index import Index, IndexUnavailable
from llm_kb.paths import DocMeta
from llm_kb.state import StateDB
from llm_kb.sync import Syncer

MachineCfg = Callable[..., MachineConfig]


def _syncer(root: Path, machine_config: MachineCfg, emb: DownEmbedder) -> tuple[Syncer, Index]:
    cfg = machine_config(root)
    index = Index.open(cfg, embedder=emb)
    state = StateDB(cfg.index_dir / "state.sqlite")
    return Syncer(root, KbConfig(), state, index), index


def _found(index: Index, query: str) -> list[str]:
    return [h.doc_id for h in index.search(query, k=10, mode="bm25", where=None)]


def test_sync_new_file_upserts_then_skips(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"a.md": "# A\n\nalpha words\n"})
    syncer, index = _syncer(root, machine_config, embedder)
    first = syncer.reconcile()
    assert (first.upserted, first.skipped, first.deleted) == (1, 0, 0)
    second = syncer.reconcile()
    assert (second.upserted, second.skipped) == (0, 1)
    assert _found(index, "alpha") == ["a.md"]


def test_sync_embedder_down_marks_pending_then_recovers(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"a.md": "# A\n\nalpha words\n"})
    syncer, index = _syncer(root, machine_config, embedder)
    embedder.down = True
    report = syncer.reconcile()
    assert [p for p, _ in report.transient] == ["a.md"]
    assert [s.path for s in syncer.state.pending()] == ["a.md"]
    embedder.down = False
    assert syncer.reconcile().upserted == 1
    assert syncer.state.pending() == []
    assert _found(index, "alpha") == ["a.md"]


def test_sync_deleted_file_removed_from_index(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"a.md": "# A\n\nalpha words\n", "b.md": "# B\n\nbeta\n"})
    syncer, index = _syncer(root, machine_config, embedder)
    syncer.reconcile()
    (root / "a.md").unlink()
    assert syncer.reconcile().deleted == 1
    assert _found(index, "alpha") == []
    assert syncer.state.get("a.md") is None


def test_sync_rename_removes_old_doc(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"a.md": "# A\n\nalpha words\n"})
    syncer, index = _syncer(root, machine_config, embedder)
    syncer.reconcile()
    git(root, "mv", "a.md", "b.md")
    report = syncer.reconcile()
    assert (report.upserted, report.deleted) == (1, 1)
    assert _found(index, "alpha") == ["b.md"]


def test_sync_non_utf8_is_transient_not_fatal(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"bad.md": b"\xff\xfe\x00bad", "good.md": "# G\n\ngood words\n"})
    syncer, index = _syncer(root, machine_config, embedder)
    report = syncer.reconcile()
    assert report.transient == [("bad.md", "not UTF-8")]
    assert _found(index, "good") == ["good.md"]


class _RewritingIndex:
    """Stands in for Index: a local editor saves the file while it is being indexed."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None:
        self.path.write_text("# A\n\nchanged meanwhile\n")

    def delete(self, rel: str) -> None:
        pass


def test_sync_change_during_sync_is_not_recorded_ok(make_kb: MakeKb, tmp_path: Path) -> None:
    root = make_kb({"a.md": "# A\n\nalpha\n"})
    state = StateDB(tmp_path / "state.sqlite")
    syncer = Syncer(root, KbConfig(), state, _RewritingIndex(root / "a.md"))
    assert syncer.sync_path("a.md") == "transient"
    s = state.get("a.md")
    assert s is not None
    assert (s.outcome, s.error) == ("pending", "changed during sync")
    assert s.sha256 == Syncer.file_sha256(root / "a.md")


class _SlowIndex:
    def __init__(self) -> None:
        self.active = 0
        self.overlapped = False

    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None:
        self.active += 1
        if self.active > 1:
            self.overlapped = True
        time.sleep(0.05)
        self.active -= 1

    def delete(self, rel: str) -> None:
        pass


def test_sync_concurrent_same_path_serialised(make_kb: MakeKb, tmp_path: Path) -> None:
    root = make_kb({"a.md": "# A\n\nalpha\n"})
    slow = _SlowIndex()
    syncer = Syncer(root, KbConfig(), StateDB(tmp_path / "state.sqlite"), slow)
    threads = [threading.Thread(target=syncer.sync_path, args=("a.md",)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not slow.overlapped


class _UnavailableIndex:
    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None:
        raise IndexUnavailable("database is locked")

    def delete(self, rel: str) -> None:
        raise IndexUnavailable("database is locked")


def test_sync_index_unavailable_is_transient(make_kb: MakeKb, tmp_path: Path) -> None:
    root = make_kb({"a.md": "# A\n\nalpha\n"})
    state = StateDB(tmp_path / "state.sqlite")
    syncer = Syncer(root, KbConfig(), state, _UnavailableIndex())
    assert syncer.sync_path("a.md") == "transient"
    assert syncer.sync_path("gone.md") == "transient"
    assert [(s.path, s.error) for s in state.pending()] == [
        ("a.md", "database is locked"),
        ("gone.md", "delete failed: database is locked"),
    ]


def test_sync_prune_removes_index_only_orphans(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"a.md": "# A\n\nalpha words\n", "b.md": "# B\n\nbeta words\n"})
    syncer, index = _syncer(root, machine_config, embedder)
    syncer.reconcile()
    syncer.state.remove("b.md")  # the state table lost it; the index still holds it
    (root / "b.md").unlink()
    assert syncer.reconcile().deleted == 0  # reconcile works from the state table only
    assert syncer.prune(index.doc_ids()) == ["b.md"]
    assert index.doc_ids() == {"a.md"}
    assert syncer.verify(index.doc_ids()).ok


def test_title_of_uses_first_level_one_heading() -> None:
    assert Syncer.title_of("intro\n## Sub\n# Real Title #\n", "x/y.md") == "Real Title"
    assert Syncer.title_of("#\tTabbed\n", "x/y.md") == "Tabbed"
    assert Syncer.title_of("no heading\n", "x/y.md") == "y"


def test_sync_reindexes_when_policy_changes_metadata(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"global/machine/ports.md": "# P\n\nports 8770\n"})
    cfg = machine_config(root)
    index = Index.open(cfg, embedder=embedder)
    state = StateDB(cfg.index_dir / "state.sqlite")
    Syncer(root, KbConfig(), state, index).reconcile()
    remote = {"remote_visible": True}
    assert [h.doc_id for h in index.search("8770", k=5, mode="bm25", where=remote)] == [
        "global/machine/ports.md"
    ]
    denied = KbConfig(remote=RemotePolicy(read_deny=["global/machine/**"]))
    syncer = Syncer(root, denied, state, index)  # .llm-kb.toml changed; the file did not
    assert not syncer.verify(index.doc_ids()).ok
    assert syncer.reconcile().upserted == 1
    assert index.search("8770", k=5, mode="bm25", where=remote) == []
    assert syncer.verify(index.doc_ids()).ok
    assert syncer.reconcile().skipped == 1
