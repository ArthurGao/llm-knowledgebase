import json
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import DownEmbedder, MakeKb

from llm_kb import cli
from llm_kb.config import KbConfig, MachineConfig
from llm_kb.index import Index
from llm_kb.state import StateDB
from llm_kb.sync import Syncer

MachineCfg = Callable[..., MachineConfig]
FILES = {
    "global/machine/ports.md": "# Machine\n\n## Ports\n\nThe local listener uses 8770.\n",
    "notes.md": "# Notes\n\nzebra facts\n",
}


@pytest.fixture
def setup(
    make_kb: MakeKb,
    machine_config: MachineCfg,
    embedder: DownEmbedder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, MachineConfig, DownEmbedder]:
    root = make_kb(dict(FILES))
    cfg = machine_config(root)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'kb_root = "{root}"\nindex_dir = "{cfg.index_dir}"\n[embedding]\ntokenizer = ""\n'
    )
    monkeypatch.setenv("LLM_KB_CONFIG", str(cfg_file))
    monkeypatch.setattr(cli, "open_index", lambda c: Index.open(c, embedder=embedder))
    return root, cfg, embedder


def test_cli_index_then_search_prints_path_and_lines(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["index"]) == 0
    assert "upserted 2" in capsys.readouterr().out
    assert cli.main(["search", "listener 8770"]) == 0
    out = capsys.readouterr().out
    assert "global/machine/ports.md:" in out
    assert "8770" in out


def test_cli_search_json_shape(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["search", "listener 8770", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["level"] == "hybrid"
    assert set(data["hits"][0]) == {
        "path",
        "start_line",
        "end_line",
        "heading_path",
        "snippet",
        "score",
        "fresh",
        "source",
    }


def test_cli_empty_query_exit_2(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "  "]) == 2
    assert "empty query" in capsys.readouterr().err


def test_cli_read_refused_exit_3(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["read", "../x.md"]) == 3
    assert cli.main(["read", "notes.md", "--start", "3"]) == 0
    assert "3\tzebra facts" in capsys.readouterr().out


def test_cli_bad_config_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_KB_CONFIG", str(tmp_path / "missing.toml"))
    assert cli.main(["status"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_status_lists_pending(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    _, _, emb = setup
    emb.down = True
    cli.main(["index"])
    capsys.readouterr()
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "pending 2" in out
    assert "notes.md" in out
    assert "embedder: unreachable" in out


def _syncer(root: Path, cfg: MachineConfig, emb: DownEmbedder) -> tuple[Syncer, Index]:
    index = Index.open(cfg, embedder=emb)
    return Syncer(root, KbConfig(), StateDB(cfg.index_dir / "state.sqlite"), index), index


def test_verify_clean_after_reconcile(setup: tuple[Path, MachineConfig, DownEmbedder]) -> None:
    root, cfg, emb = setup
    syncer, index = _syncer(root, cfg, emb)
    syncer.reconcile()
    report = syncer.verify(index.doc_ids())
    assert report.ok
    assert report.in_sync == 2


def test_verify_reports_each_kind(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    root, cfg, emb = setup
    syncer, index = _syncer(root, cfg, emb)
    syncer.reconcile()
    (root / "notes.md").write_text("# Notes\n\nedited, not synced\n")
    (root / "new.md").write_text("# New\n")
    syncer.state.mark_ok("gone.md", "x")
    report = syncer.verify(index.doc_ids())
    assert (report.stale, report.missing, report.orphaned) == (
        ["notes.md"],
        ["new.md"],
        ["gone.md"],
    )
    assert not report.ok
    emb.down = True
    syncer.reconcile()
    assert [p for p, _ in syncer.verify(index.doc_ids()).pending] == ["new.md", "notes.md"]
    assert cli.main(["status", "--verify"]) == 1


def test_verify_fix_repairs(setup: tuple[Path, MachineConfig, DownEmbedder]) -> None:
    root, cfg, emb = setup
    syncer, index = _syncer(root, cfg, emb)
    syncer.reconcile()
    (root / "notes.md").write_text("# Notes\n\nedited\n")
    index.close()
    assert cli.main(["status", "--verify", "--fix"]) == 0


def test_index_doc_ids_matches_upserts(setup: tuple[Path, MachineConfig, DownEmbedder]) -> None:
    root, cfg, emb = setup
    syncer, index = _syncer(root, cfg, emb)
    assert index.doc_ids() == set()
    syncer.reconcile()
    assert index.doc_ids() == {"global/machine/ports.md", "notes.md"}


def test_cli_snapshot_export_import_then_verify(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, _, _ = setup
    assert cli.main(["index"]) == 0
    snap = tmp_path / "out" / "kb.tar.gz"
    assert cli.main(["snapshot", "export", str(snap)]) == 0
    other = tmp_path / "other.toml"
    other.write_text(
        f'kb_root = "{root}"\nindex_dir = "{tmp_path / "idx2"}"\n[embedding]\ntokenizer = ""\n'
    )
    monkeypatch.setenv("LLM_KB_CONFIG", str(other))
    assert cli.main(["snapshot", "import", str(snap)]) == 0
    assert "skipped 2" in capsys.readouterr().out
    assert cli.main(["status", "--verify"]) == 0
    assert cli.main(["snapshot", "import", str(snap)]) == 2  # not empty, no --force


def test_cli_os_errors_exit_2_with_message(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, _, _ = setup
    assert cli.main(["snapshot", "import", str(tmp_path / "missing.tar.gz")]) == 2
    assert "llm-kb:" in capsys.readouterr().err
    (root / "notes.md").chmod(0)
    try:
        assert cli.main(["read", "notes.md"]) == 2
        assert "notes.md" in capsys.readouterr().err
    finally:
        (root / "notes.md").chmod(0o644)
