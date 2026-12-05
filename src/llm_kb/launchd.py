"""`llm-kb service install|uninstall|status`: a per-user launchd agent that starts `serve` at login
and restarts it after a crash (design §11). Local listener only; the remote listener and its tunnel
come with K5."""

import os
import plistlib
from pathlib import Path

from llm_kb.auth import local_url
from llm_kb.config import MachineConfig
from llm_kb.errors import ConfigError
from llm_kb.mode import Runner
from llm_kb.serve import fetch_status

LABEL = "io.github.llm-kb.serve"
AGENTS_DIR = Path.home() / "Library/LaunchAgents"
LOG_DIR = Path.home() / "Library/Logs/llm-kb"
PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"  # launchd starts with a bare PATH (git)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def plist_for(exe: str, config_path: Path, log_dir: Path) -> dict[str, object]:
    log = str(log_dir / "serve.log")
    return {
        "Label": LABEL,
        "ProgramArguments": [exe, "--config", str(config_path), "serve"],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},  # restart after a crash, not after a clean stop
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PATH": PATH},
    }


def _plist_path(agents_dir: Path) -> Path:
    return agents_dir / f"{LABEL}.plist"


def install(*, exe: str, config_path: Path, agents_dir: Path, log_dir: Path, run: Runner) -> str:
    agents_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = _plist_path(agents_dir)
    path.write_bytes(plistlib.dumps(plist_for(exe, config_path, log_dir)))
    run(["launchctl", "bootout", f"{_domain()}/{LABEL}"])  # "not loaded" on a first install
    done = run(["launchctl", "bootstrap", _domain(), str(path)])
    if done.returncode != 0:
        raise ConfigError(f"launchctl bootstrap {path} failed: {done.stderr.strip()}")
    return f"installed {path}; serve starts now and at every login (log {log_dir / 'serve.log'})"


def uninstall(*, agents_dir: Path, run: Runner) -> str:
    run(["launchctl", "bootout", f"{_domain()}/{LABEL}"])
    path = _plist_path(agents_dir)
    if not path.exists():
        return "launchd agent: not installed"
    path.unlink()
    return f"removed {path}; serve stopped"


def status(cfg: MachineConfig, *, agents_dir: Path, run: Runner) -> list[str]:
    url = local_url(cfg)
    if not _plist_path(agents_dir).exists():
        agent = "launchd agent: not installed"
    else:
        done = run(["launchctl", "print", f"{_domain()}/{LABEL}"])
        state = next(
            (line.strip() for line in done.stdout.splitlines() if line.strip().startswith("state")),
            "state unknown",
        )
        loaded = done.returncode == 0
        agent = (
            f"launchd agent: loaded ({state})" if loaded else "launchd agent: installed, not loaded"
        )
    info = fetch_status(cfg, timeout_s=5)
    if info is None:
        return [agent, f"serve: not answering at {url}"]
    pending, embedder = len(info["pending"]), info["embedder"]
    return [agent, f"serve: up at {url}, pending {pending}, embedder {embedder}"]
