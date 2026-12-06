import json
import subprocess
from pathlib import Path

import pytest

from llm_kb.errors import ConfigError
from llm_kb.mode import default_exe, set_mode

EXE = "/Users/someone/.local/bin/llm-kb"
CONFIG = '# my machine\nkb_root = "~/kb"\nindex_dir = "~/ix"\n\n[local]\n# keep this\nport = 8770\n'
DESKTOP = {"mcpServers": {"other": {"command": "x"}}, "preferences": {"theme": "dark"}}


class FakeRunner:
    def __init__(self, missing: set[str] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.missing = missing or set()

    def __call__(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        if args[0] in self.missing:
            raise FileNotFoundError(args[0])
        self.calls.append(args)
        failed = args[2] == "remove"  # "not found": nothing registered yet
        return subprocess.CompletedProcess(args, 1 if failed else 0, "", "")


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    cfg = tmp_path / "config.toml"
    cfg.write_text(CONFIG)
    desktop = tmp_path / "claude_desktop_config.json"
    desktop.write_text(json.dumps(DESKTOP, indent=2))
    return cfg, desktop


def _set(mode: str, files: tuple[Path, Path], run: FakeRunner) -> list[str]:
    cfg, desktop = files
    return set_mode(mode, cfg_path=cfg, exe=EXE, desktop_config=desktop, run=run)  # type: ignore[arg-type]


def test_mode_search_registers_all_three(files: tuple[Path, Path]) -> None:
    run = FakeRunner()
    _set("search", files, run)
    assert run.calls == [
        ["claude", "mcp", "remove", "--scope", "user", "kb"],
        ["claude", "mcp", "add", "--scope", "user", "kb", "--", EXE, "mcp", "--stdio"],
        ["codex", "mcp", "remove", "kb"],
        ["codex", "mcp", "add", "kb", "--", EXE, "mcp", "--stdio"],
    ]
    cfg, desktop = files
    data = json.loads(desktop.read_text())
    assert data["mcpServers"] == {
        "other": {"command": "x"},
        "kb": {"command": EXE, "args": ["mcp", "--stdio"]},
    }
    assert data["preferences"] == {"theme": "dark"}
    backups = list(desktop.parent.glob("claude_desktop_config.json.bak-*"))
    assert len(backups) == 1 and json.loads(backups[0].read_text()) == DESKTOP
    text = cfg.read_text()
    assert "# my machine" in text and "# keep this" in text
    assert 'mode = "search"' in text and "port = 8770" in text


def test_mode_files_unregisters(files: tuple[Path, Path]) -> None:
    _set("search", files, FakeRunner())
    run = FakeRunner()
    _set("files", files, run)
    assert run.calls == [
        ["claude", "mcp", "remove", "--scope", "user", "kb"],
        ["codex", "mcp", "remove", "kb"],
    ]
    cfg, desktop = files
    assert json.loads(desktop.read_text()) == DESKTOP
    assert 'mode = "files"' in cfg.read_text()


def test_mode_is_idempotent(files: tuple[Path, Path]) -> None:
    _set("search", files, FakeRunner())
    first = (files[0].read_text(), files[1].read_text())
    lines = _set("search", files, FakeRunner())
    assert (files[0].read_text(), files[1].read_text()) == first
    assert "claude desktop: unchanged" in lines  # no rewrite, no second backup


def test_mode_files_restores_desktop_without_servers(files: tuple[Path, Path]) -> None:
    _, desktop = files
    desktop.write_text(json.dumps({"preferences": {"theme": "dark"}}))
    _set("search", files, FakeRunner())
    _set("files", files, FakeRunner())
    assert json.loads(desktop.read_text()) == {"preferences": {"theme": "dark"}}


def test_mode_skips_missing_client_cli(files: tuple[Path, Path]) -> None:
    lines = _set("search", files, FakeRunner(missing={"codex"}))
    assert "codex: not installed, skipped" in lines
    assert any(line.startswith("claude: registered") for line in lines)


def test_mode_missing_desktop_config_is_skipped(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(CONFIG)
    lines = set_mode(
        "search", cfg_path=cfg, exe=EXE, desktop_config=tmp_path / "none.json", run=FakeRunner()
    )
    assert "claude desktop: not installed, skipped" in lines
    assert not (tmp_path / "none.json").exists()


def test_mode_add_failure_is_an_error(files: tuple[Path, Path]) -> None:
    class Failing(FakeRunner):
        def __call__(self, args: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args, 1, "", "boom")

    with pytest.raises(ConfigError, match="boom"):
        _set("search", files, Failing())


def test_default_exe_refuses_missing_and_venv() -> None:
    with pytest.raises(ConfigError, match="uv tool install --editable"):
        default_exe(lambda name: None)
    with pytest.raises(ConfigError, match="uv tool install --editable"):
        default_exe(lambda name: "/code/llm-knowledgebase/.venv/bin/llm-kb")
    assert default_exe(lambda name: EXE) == EXE


OTHER_HOOK = {"hooks": [{"type": "command", "command": "~/bin/my-own-hook"}]}


def _settings(tmp_path: Path) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"model": "x", "hooks": {"UserPromptSubmit": [OTHER_HOOK]}}))
    return path


def _ours(path: Path) -> list[dict[str, object]]:
    groups = json.loads(path.read_text()).get("hooks", {}).get("UserPromptSubmit", [])
    return [h for g in groups for h in g["hooks"] if h["command"] == f"{EXE} hook"]


def test_mode_search_with_the_hook_registers_it_beside_other_hooks(
    files: tuple[Path, Path], tmp_path: Path
) -> None:
    cfg, desktop = files
    settings = _settings(tmp_path)
    for _ in range(2):  # idempotent
        lines = set_mode(
            "search",
            cfg_path=cfg,
            exe=EXE,
            desktop_config=desktop,
            run=FakeRunner(),
            claude_settings=settings,
            hook=True,
        )
    assert _ours(settings) == [{"type": "command", "command": f"{EXE} hook", "timeout": 5}]
    data = json.loads(settings.read_text())
    assert OTHER_HOOK in data["hooks"]["UserPromptSubmit"] and data["model"] == "x"
    assert any(line.startswith("claude hook:") for line in lines)
    assert list(settings.parent.glob("settings.json.bak-*"))  # backed up before the first write


def test_mode_files_or_a_disabled_hook_removes_only_ours(
    files: tuple[Path, Path], tmp_path: Path
) -> None:
    cfg, desktop = files
    settings = _settings(tmp_path)
    kw = {"cfg_path": cfg, "exe": EXE, "desktop_config": desktop, "claude_settings": settings}
    set_mode("search", run=FakeRunner(), hook=True, **kw)  # type: ignore[arg-type]
    set_mode("search", run=FakeRunner(), hook=False, **kw)  # type: ignore[arg-type]
    assert _ours(settings) == []
    set_mode("search", run=FakeRunner(), hook=True, **kw)  # type: ignore[arg-type]
    set_mode("files", run=FakeRunner(), hook=True, **kw)  # type: ignore[arg-type]
    assert _ours(settings) == []
    assert json.loads(settings.read_text())["hooks"]["UserPromptSubmit"] == [OTHER_HOOK]


def test_mode_never_creates_claude_settings_without_the_hook(
    files: tuple[Path, Path], tmp_path: Path
) -> None:
    cfg, desktop = files
    missing = tmp_path / "no-settings.json"
    set_mode(
        "search",
        cfg_path=cfg,
        exe=EXE,
        desktop_config=desktop,
        run=FakeRunner(),
        claude_settings=missing,
        hook=False,
    )
    assert not missing.exists()
