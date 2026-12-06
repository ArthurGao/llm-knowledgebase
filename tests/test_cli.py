import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from conftest import DownEmbedder, MakeKb, running

from llm_kb import cli
from llm_kb.auth import ensure_token
from llm_kb.config import KbConfig, MachineConfig
from llm_kb.index import Index
from llm_kb.serve import build_app
from llm_kb.service import KbService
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
    unused_tcp_port: int,
) -> tuple[Path, MachineConfig, DownEmbedder]:
    root = make_kb(dict(FILES))
    cfg = machine_config(root)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(  # a port nothing listens on: never the owner's real serve on 8770
        f'kb_root = "{root}"\nindex_dir = "{cfg.index_dir}"\n'
        f'[local]\nport = {unused_tcp_port}\n[embedding]\ntokenizer = ""\n'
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
        "similarity",  # the vector cosine, the auto-retrieval hook's signal (K7)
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
    index.close()  # the CLI is another opener of the same index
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


def test_cli_serve_refuses_busy_index(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    _, cfg, embedder = setup
    held = Index.open(cfg, embedder=embedder)
    try:
        assert cli.main(["serve"]) == 2
    finally:
        held.close()
    assert "in use" in capsys.readouterr().err


@pytest.fixture
def busy(
    setup: tuple[Path, MachineConfig, DownEmbedder],
) -> Iterator[tuple[Path, MachineConfig, DownEmbedder]]:
    """The index held by another process, as `serve` holds it."""
    _, cfg, embedder = setup
    assert cli.main(["index"]) == 0
    held = Index.open(cfg, embedder=embedder)
    yield setup
    held.close()


@pytest.mark.parametrize(
    "argv",
    [["index"], ["snapshot", "export", "SNAP"], ["status", "--verify", "--fix"]],
)
def test_cli_index_refused_while_serve_runs(
    busy: tuple[Path, MachineConfig, DownEmbedder],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    argv: list[str],
) -> None:
    capsys.readouterr()
    argv = [str(tmp_path / "s.tar.gz") if a == "SNAP" else a for a in argv]
    assert cli.main(argv) == 2
    assert "llm-kb serve is running (it keeps the index current); stop it first" in (
        capsys.readouterr().err
    )
    assert not (tmp_path / "s.tar.gz").exists()


@pytest.fixture
def serving(setup: tuple[Path, MachineConfig, DownEmbedder], tmp_path: Path) -> Iterator[KbService]:
    """serve up on an ephemeral port, and the CLI's config pointing at it."""
    root, cfg, embedder = setup
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    service.reconcile()
    with running(build_app(service, token=ensure_token(cfg))) as url:
        port = url.rsplit(":", 1)[1]
        Path(os.environ["LLM_KB_CONFIG"]).write_text(
            f'kb_root = "{root}"\nindex_dir = "{cfg.index_dir}"\n[local]\nport = {port}\n'
        )
        yield service
    service.close()


def test_cli_search_forwards_to_serve(
    serving: KbService, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "listener 8770", "--json"]) == 0  # in-process: index busy
    out = json.loads(capsys.readouterr().out)
    assert out["level"] == "hybrid"
    assert out["hits"][0]["path"] == "global/machine/ports.md"


def test_cli_status_from_serve(serving: KbService, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["status", "--verify", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["indexed"] == 2
    assert out["verify"]["ok"] is True
    assert out["serve"].startswith("http://127.0.0.1:")


def test_cli_read_works_while_serve_runs(
    busy: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["read", "notes.md"]) == 0
    assert "zebra facts" in capsys.readouterr().out


def test_cli_mode_files_then_search_without_install(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess

    calls: list[list[str]] = []

    def fake_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(cli, "mode_runner", fake_run)
    monkeypatch.setattr(cli, "DESKTOP_CONFIG", tmp_path / "absent.json")
    monkeypatch.setattr(cli, "which", lambda name: None)
    assert cli.main(["mode", "files"]) == 0
    assert 'mode = "files"' in Path(os.environ["LLM_KB_CONFIG"]).read_text()
    assert [c[:3] for c in calls] == [["claude", "mcp", "remove"], ["codex", "mcp", "remove"]]
    assert "claude: removed" in capsys.readouterr().out
    assert cli.main(["mode", "search"]) == 2
    assert "uv tool install --editable" in capsys.readouterr().err


def test_cli_service_install_status_uninstall(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import plistlib
    import subprocess

    calls: list[list[str]] = []

    def fake_launchctl(args: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "state = running\n", "")

    monkeypatch.setattr(cli, "mode_runner", fake_launchctl)
    monkeypatch.setattr(cli, "AGENTS_DIR", tmp_path / "agents")
    monkeypatch.setattr(cli, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cli, "which", lambda name: "/opt/tools/llm-kb")
    assert cli.main(["service", "install"]) == 0
    plist = plistlib.loads((tmp_path / "agents/io.github.llm-kb.serve.plist").read_bytes())
    config = str(Path(os.environ["LLM_KB_CONFIG"]))
    assert plist["ProgramArguments"] == ["/opt/tools/llm-kb", "--config", config, "serve"]
    assert cli.main(["service", "status"]) == 0
    assert "launchd agent: loaded (state = running)" in capsys.readouterr().out
    assert cli.main(["service", "uninstall"]) == 0
    assert not (tmp_path / "agents/io.github.llm-kb.serve.plist").exists()
    assert {c[1] for c in calls} == {"bootout", "bootstrap", "print"}


def test_cli_eval_uses_its_own_index_and_prints_the_report(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cfg, _ = setup
    golden = tmp_path / "golden.jsonl"
    row = {
        "id": "port",
        "question": "Which port does the local listener use?",
        "file": "global/machine/ports.md",
        "evidence": "The local listener uses 8770.",
    }
    golden.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(cli, "eval_counter", lambda path: lambda text: len(text.split()))
    out_file = tmp_path / "report.md"
    args = ["eval", str(golden), "--modes", "files,bm25", "--runs", str(tmp_path / "runs")]
    assert cli.main([*args, "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "| files | 1.00 | 1.00 | 1.00 | 1.00 |" in out  # no README here: the page first
    assert "| bm25 | 1.00 |" in out
    assert out_file.read_text() == out.rstrip("\n")
    assert (cfg.index_dir.with_name("eval-index") / "state.sqlite").is_file()
    assert not cfg.index_dir.exists()  # serve's index is never opened


def test_cli_writes_lists_uncommitted_tool_writes(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    _, cfg, embedder = setup
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    try:
        service.create("global/new.md", "# New\n", "a new page", client="claude-desktop")
    finally:
        service.close()
    capsys.readouterr()
    assert cli.main(["writes"]) == 0
    out = capsys.readouterr().out
    assert "kb_create  global/new.md  a new page  (claude-desktop, local)" in out


def test_cli_writes_escapes_control_characters(
    setup: tuple[Path, MachineConfig, DownEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    _, cfg, embedder = setup
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    try:
        service.create("global/esc.md", "# E\n", "clear\x1b[2J screen", client="evil\x07")
    finally:
        service.close()
    capsys.readouterr()
    assert cli.main(["writes"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    assert "clear\\x1b[2J screen" in out


def test_cli_service_installs_the_tunnel_with_the_remote_listener(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import plistlib
    import socket
    import subprocess

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        remote_port = s.getsockname()[1]

    def fake_launchctl(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 0, "state = running\n", "")

    cfg_file = Path(os.environ["LLM_KB_CONFIG"])
    cfg_file.write_text(
        cfg_file.read_text()
        + f"[remote]\nenabled = true\nport = {remote_port}\n"
        + 'tunnel = ["ngrok", "http", "--url=kb-test.ngrok-free.app", "8771"]\n'
    )
    monkeypatch.setattr(cli, "mode_runner", fake_launchctl)
    monkeypatch.setattr(cli, "AGENTS_DIR", tmp_path / "agents")
    monkeypatch.setattr(cli, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cli, "which", lambda name: f"/opt/tools/{name}")
    assert cli.main(["service", "install"]) == 0
    tunnel = plistlib.loads((tmp_path / "agents/io.github.llm-kb.tunnel.plist").read_bytes())
    # a bare command name is resolved now: launchd's PATH may not hold it
    assert tunnel["ProgramArguments"][0] == "/opt/tools/ngrok"
    capsys.readouterr()
    assert cli.main(["service", "status"]) == 0
    out = capsys.readouterr().out
    assert "tunnel agent: loaded (state = running)" in out
    assert f"remote listener: not answering at http://127.0.0.1:{remote_port}" in out
    assert cli.main(["service", "uninstall"]) == 0
    assert not (tmp_path / "agents/io.github.llm-kb.tunnel.plist").exists()


def test_cli_remote_token_prints_the_bearer(
    setup: tuple[Path, MachineConfig, DownEmbedder],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_KB_BEARER", "b" * 40)
    assert cli.main(["remote-token"]) == 0
    assert capsys.readouterr().out.strip() == "b" * 40
