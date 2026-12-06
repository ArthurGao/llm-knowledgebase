"""`llm-kb mode search|files` (design §15): register the `kb` MCP server with Claude Code, Codex and
Claude Desktop, or remove it so every client is back to reading the files."""

import json
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import tomlkit

from llm_kb.errors import ConfigError
from llm_kb.hook import CLAUDE_HOOK_TIMEOUT_S

NAME = "kb"
STDIO_ARGS = ["mcp", "--stdio"]
HOOK_ARGS = ["hook"]
DESKTOP_CONFIG = Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
CLAUDE_SETTINGS = Path.home() / ".claude/settings.json"
HOOK_EVENT = "UserPromptSubmit"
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
    if entry is None:
        del servers[NAME]
        if not servers:
            del data["mcpServers"]
    else:
        servers[NAME] = entry
    _save_json(path, data)
    return "claude desktop: " + ("removed" if entry is None else "registered") + " (restart it)"


def _save_json(path: Path, data: dict[str, Any]) -> None:
    """Write a client's config, keeping a timestamped copy of what was there."""
    if path.is_file():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(path, path.with_name(f"{path.name}.bak-{stamp}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _is_our_hook(entry: object) -> bool:
    command = entry.get("command") if isinstance(entry, dict) else None
    parts = command.split() if isinstance(command, str) else []
    return (
        len(parts) == 1 + len(HOOK_ARGS)
        and Path(parts[0]).name == "llm-kb"
        and (parts[1:] == HOOK_ARGS)
    )


def _claude_hook(path: Path, command: str | None) -> str:
    """Add (or with None remove) the auto-retrieval hook in Claude Code's user settings, leaving
    every other setting and hook as it was."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    before = json.dumps(data, sort_keys=True)
    hooks = dict(data.get("hooks", {}))
    groups = [
        {**g, "hooks": [h for h in g.get("hooks", []) if not _is_our_hook(h)]}
        for g in hooks.get(HOOK_EVENT, [])
    ]
    groups = [g for g in groups if g["hooks"]]
    if command is not None:
        hook = {"type": "command", "command": command, "timeout": CLAUDE_HOOK_TIMEOUT_S}
        groups.append({"hooks": [hook]})
    if groups:
        hooks[HOOK_EVENT] = groups
    else:
        hooks.pop(HOOK_EVENT, None)
    if hooks:
        data["hooks"] = hooks
    else:
        data.pop("hooks", None)
    if json.dumps(data, sort_keys=True) == before:
        return "claude hook: unchanged"
    _save_json(path, data)
    return "claude hook: " + ("enabled" if command else "removed")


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
    claude_settings: Path | None = None,
    hook: bool = False,
) -> list[str]:
    """One line per client saying what changed. With `claude_settings`, the auto-retrieval hook
    (§12) is registered there in search mode when `hook` is set, and removed otherwise."""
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
    if claude_settings is not None:
        lines.append(
            _claude_hook(claude_settings, " ".join([exe, *HOOK_ARGS]) if search and hook else None)
        )
    _write_mode(cfg_path, mode)
    return lines
