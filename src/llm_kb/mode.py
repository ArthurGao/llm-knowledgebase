"""`llm-kb mode search|files` (design §15): register the `kb` MCP server with Claude Code, Codex and
Claude Desktop, or remove it so every client is back to reading the files."""

import json
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import tomlkit

from llm_kb.errors import ConfigError

NAME = "kb"
STDIO_ARGS = ["mcp", "--stdio"]
DESKTOP_CONFIG = Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
INSTALL_HINT = "install with `uv tool install --editable <repo>` first"


class Runner(Protocol):
    def __call__(self, args: list[str]) -> subprocess.CompletedProcess[str]: ...


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, timeout=60, check=False)


def default_exe(which: Callable[[str], str | None] = shutil.which) -> str:
    """The installed `llm-kb`: clients keep starting it after the repo's venv is rebuilt or gone."""
    exe = which("llm-kb")
    if exe is None or ".venv" in Path(exe).parts:
        raise ConfigError(
            f"llm-kb is not installed as a tool ({exe or 'not on PATH'}); {INSTALL_HINT}"
        )
    return exe


def _cli_client(name: str, remove: list[str], add: list[str] | None, run: Runner) -> str:
    try:
        run(remove)  # fails when nothing is registered: fine either way
        if add is None:
            return f"{name}: removed"
        done = run(add)
    except FileNotFoundError:
        return f"{name}: not installed, skipped"
    if done.returncode != 0:
        raise ConfigError(f"{name}: `{' '.join(add)}` failed: {done.stderr.strip() or done.stdout}")
    return f"{name}: registered"


def _desktop(path: Path, entry: dict[str, object] | None) -> str:
    if not path.is_file():
        return "claude desktop: not installed, skipped"
    data = json.loads(path.read_text(encoding="utf-8"))
    servers = data.setdefault("mcpServers", {})
    if servers.get(NAME) == entry or (entry is None and NAME not in servers):
        return "claude desktop: unchanged"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy2(path, path.with_name(f"{path.name}.bak-{stamp}"))
    if entry is None:
        del servers[NAME]
        if not servers:
            del data["mcpServers"]
    else:
        servers[NAME] = entry
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return "claude desktop: " + ("removed" if entry is None else "registered") + " (restart it)"


def _write_mode(cfg_path: Path, mode: str) -> None:
    doc = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
    local = doc.get("local")
    if local is None:
        local = tomlkit.table()
        doc["local"] = local
    local["mode"] = mode
    cfg_path.write_text(tomlkit.dumps(doc), encoding="utf-8")


def set_mode(
    mode: Literal["search", "files"],
    *,
    cfg_path: Path,
    exe: str,
    desktop_config: Path,
    run: Runner,
) -> list[str]:
    """One line per client saying what changed."""
    command = [exe, *STDIO_ARGS]
    search = mode == "search"
    lines = [
        _cli_client(
            "claude",
            ["claude", "mcp", "remove", "--scope", "user", NAME],
            ["claude", "mcp", "add", "--scope", "user", NAME, "--", *command] if search else None,
            run,
        ),
        _cli_client(
            "codex",
            ["codex", "mcp", "remove", NAME],
            ["codex", "mcp", "add", NAME, "--", *command] if search else None,
            run,
        ),
        _desktop(desktop_config, {"command": exe, "args": STDIO_ARGS} if search else None),
    ]
    _write_mode(cfg_path, mode)
    return lines
