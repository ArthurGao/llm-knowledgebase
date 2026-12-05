import io
import json
import tarfile
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import DownEmbedder, MakeKb

import llm_kb
from llm_kb.config import EmbeddingSettings, KbConfig, MachineConfig
from llm_kb.errors import LlmKbError
from llm_kb.index import Index
from llm_kb.search import Searcher
from llm_kb.snapshot import export_snapshot, import_snapshot
from llm_kb.state import StateDB
from llm_kb.sync import Syncer

MachineCfg = Callable[..., MachineConfig]
FILES = {
    "a.md": "# A\n\n## Ports\n\nlistener ports 8770\n",
    "b.md": "# B\n\nother ports notes\n",
    "c.md": "# C\n\nunrelated zebra\n",
}


def _cfg(root: Path, index_dir: Path) -> MachineConfig:
    return MachineConfig(
        kb_root=root.resolve(), index_dir=index_dir, embedding=EmbeddingSettings(tokenizer="")
    )


def _build(cfg: MachineConfig, emb: DownEmbedder) -> tuple[Syncer, Searcher, Index]:
    index = Index.open(cfg, embedder=emb)
    state = StateDB(cfg.index_dir / "state.sqlite")
    return (
        Syncer(cfg.kb_root, KbConfig(), state, index),
        Searcher(cfg.kb_root, KbConfig(), cfg, state, index),
        index,
    )


def _spans(searcher: Searcher, query: str) -> list[tuple[str, int, int]]:
    return [(h.path, h.start_line, h.end_line) for h in searcher.search(query).hits]


@pytest.fixture
def exported(make_kb: MakeKb, tmp_path: Path) -> tuple[Path, Path, Searcher]:
    root = make_kb(dict(FILES))
    syncer, searcher, _index = _build(_cfg(root, tmp_path / "idx_a"), DownEmbedder())
    syncer.reconcile()
    dest = tmp_path / "snap.tar.gz"
    export_snapshot(_cfg(root, tmp_path / "idx_a"), dest)
    return root, dest, searcher


def test_snapshot_roundtrip_same_results(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, dest, searcher_a = exported
    cfg_b = _cfg(root, tmp_path / "idx_b")
    manifest = import_snapshot(cfg_b, dest)
    assert manifest.files == 3
    _, searcher_b, _ = _build(cfg_b, DownEmbedder())
    assert _spans(searcher_b, "listener ports") == _spans(searcher_a, "listener ports")
    assert _spans(searcher_b, "listener ports")[0][0] == "a.md"


def test_snapshot_import_reembeds_only_changed(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, dest, _ = exported
    (root / "b.md").write_text("# B\n\nchanged after the snapshot\n")
    cfg_b = _cfg(root, tmp_path / "idx_b")
    import_snapshot(cfg_b, dest)
    emb = DownEmbedder()
    syncer, _, _ = _build(cfg_b, emb)
    report = syncer.reconcile()
    assert (report.upserted, report.skipped) == (1, 2)
    assert len(emb.calls) == 1


def test_snapshot_import_refuses_other_embedding(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, dest, _ = exported
    cfg_b = _cfg(root, tmp_path / "idx_b")
    cfg_b = cfg_b.model_copy(
        update={"embedding": cfg_b.embedding.model_copy(update={"dimensions": 768})}
    )
    with pytest.raises(LlmKbError, match=r"1024.*768|768.*1024"):
        import_snapshot(cfg_b, dest)
    assert not (tmp_path / "idx_b").exists()


def test_snapshot_import_refuses_nonempty_without_force(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, dest, _ = exported
    target = tmp_path / "idx_b"
    target.mkdir()
    (target / "old").write_text("keep me")
    with pytest.raises(LlmKbError, match="not empty"):
        import_snapshot(_cfg(root, target), dest)
    import_snapshot(_cfg(root, target), dest, force=True)
    backups = list(tmp_path.glob("idx_b.bak-*"))
    assert len(backups) == 1
    assert (backups[0] / "old").read_text() == "keep me"
    assert (target / "state.sqlite").is_file()


def test_snapshot_refuses_path_traversal_member(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, good, _ = exported
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(good) as src, tarfile.open(evil, "w:gz") as out:
        member = src.getmember("manifest.json")
        data = src.extractfile(member)
        assert data is not None
        out.addfile(member, io.BytesIO(data.read()))
        bad = tarfile.TarInfo("../escaped.txt")
        payload = b"pwned"
        bad.size = len(payload)
        out.addfile(bad, io.BytesIO(payload))
    with pytest.raises(LlmKbError):
        import_snapshot(_cfg(root, tmp_path / "idx_c"), evil)
    assert not (tmp_path / "escaped.txt").exists()


def test_snapshot_export_refuses_dest_inside_kb(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, _, _ = exported
    with pytest.raises(LlmKbError, match="inside"):
        export_snapshot(_cfg(root, tmp_path / "idx_a"), root / "snap.tar.gz")


def test_snapshot_manifest_records_identity(exported: tuple[Path, Path, Searcher]) -> None:
    _, dest, _ = exported
    with tarfile.open(dest) as tar:
        f = tar.extractfile("manifest.json")
        assert f is not None
        manifest = json.load(f)
    assert manifest["embedding_dimensions"] == 1024
    assert manifest["lite_rag_commit"] == llm_kb.LITE_RAG_COMMIT
    assert manifest["files"] == 3
    assert manifest["kb_head"] is not None


def test_lite_rag_commit_matches_pyproject_pin() -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    assert any(d.endswith(f"@{llm_kb.LITE_RAG_COMMIT}") for d in deps)


def test_snapshot_failed_force_import_keeps_old_index(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, _, _ = exported
    target = tmp_path / "idx_b"
    target.mkdir()
    (target / "old").write_text("keep me")
    hollow = tmp_path / "hollow.tar.gz"
    with tarfile.open(exported[1]) as src, tarfile.open(hollow, "w:gz") as out:
        member = src.getmember("manifest.json")
        data = src.extractfile(member)
        assert data is not None
        out.addfile(member, io.BytesIO(data.read()))  # a manifest, but no index/
    with pytest.raises(LlmKbError, match="no index"):
        import_snapshot(_cfg(root, target), hollow, force=True)
    assert (target / "old").read_text() == "keep me"
    assert list(tmp_path.glob("idx_b.bak-*")) == []


def test_snapshot_import_unreadable_archive_is_llmkb_error(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    root, _, _ = exported
    junk = tmp_path / "junk.tar.gz"
    junk.write_bytes(b"not a tarball")
    with pytest.raises(LlmKbError, match="cannot open snapshot"):
        import_snapshot(_cfg(root, tmp_path / "idx_c"), junk)
    with pytest.raises(LlmKbError, match="cannot open snapshot"):
        import_snapshot(_cfg(root, tmp_path / "idx_c"), tmp_path / "missing.tar.gz")


def _with_extra_member(good: Path, out_path: Path, member: tarfile.TarInfo, payload: bytes) -> Path:
    with tarfile.open(good) as src, tarfile.open(out_path, "w:gz") as out:
        for m in src.getmembers():
            out.addfile(m, src.extractfile(m) if m.isfile() else None)
        member.size = len(payload)
        out.addfile(member, io.BytesIO(payload))
    return out_path


class _Payload:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (Path.touch, (str(self.marker),))  # code that runs on pickle.load


def test_snapshot_refuses_pickle_that_would_run_code(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    import pickle

    root, good, _ = exported
    marker = tmp_path / "pwned"
    evil = _with_extra_member(
        good,
        tmp_path / "evil.tar.gz",
        tarfile.TarInfo("index/lite_rag/chroma/seg/index_metadata.pickle"),
        pickle.dumps(_Payload(marker)),
    )
    target = tmp_path / "idx_p"
    with pytest.raises(LlmKbError, match="pickle"):
        import_snapshot(_cfg(root, target), evil)
    assert not marker.exists()
    assert not target.exists()


def test_snapshot_accepts_plain_data_pickle(
    exported: tuple[Path, Path, Searcher], tmp_path: Path
) -> None:
    import pickle

    root, good, _ = exported
    data = {"dimensionality": 1024, "id_to_label": {"a.md#0": 1}, "max_seq_id": None}
    ok = _with_extra_member(
        good,
        tmp_path / "ok.tar.gz",
        tarfile.TarInfo("index/lite_rag/chroma/seg/index_metadata.pickle"),
        pickle.dumps(data),
    )
    import_snapshot(_cfg(root, tmp_path / "idx_q"), ok)
    assert (tmp_path / "idx_q/lite_rag/chroma/seg/index_metadata.pickle").is_file()


@pytest.mark.parametrize("kind", ["script", "symlink"])
def test_snapshot_refuses_unexpected_file_kinds(
    exported: tuple[Path, Path, Searcher], tmp_path: Path, kind: str
) -> None:
    root, good, _ = exported
    if kind == "script":
        member = tarfile.TarInfo("index/lite_rag/run.py")
    else:
        member = tarfile.TarInfo("index/link.sqlite")
        member.type = tarfile.SYMTYPE
        member.linkname = "state.sqlite"
    bad = _with_extra_member(
        good, tmp_path / "bad.tar.gz", member, b"" if kind == "symlink" else b"x"
    )
    with pytest.raises(LlmKbError, match="unexpected snapshot member"):
        import_snapshot(_cfg(root, tmp_path / "idx_r"), bad)
