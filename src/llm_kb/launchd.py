"""`llm-kb service install|uninstall|status`: a per-user launchd agent that starts `serve` at login
and restarts it after a crash (design §11); and, when the remote listener is enabled, a second agent
for the tunnel that points a public HTTPS name at it (`remote.tunnel`: ngrok, cloudflared, ...)."""

import os
import plistlib
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from llm_kb.auth import local_url
from llm_kb.config import MachineConfig
from llm_kb.errors import ConfigError
from llm_kb.mode import Runner
from llm_kb.serve import fetch_status

LABEL = "io.github.llm-kb.serve"
TUNNEL_LABEL = "io.github.llm-kb.tunnel"
AGENTS_DIR = Path.home() / "Library/LaunchAgents"
LOG_DIR = Path.home() / "Library/Logs/llm-kb"
_sleep = time.sleep  # tests replace it
BOOTSTRAP_TRIES, BOOTSTRAP_WAIT_S = 25, 0.5  # 12 s: past serve's 10 s graceful shutdown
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


def _bootstrap(
    label: str, plist: dict[str, object], *, agents_dir: Path, log_dir: Path, run: Runner
) -> Path:
    agents_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = agents_dir / f"{label}.plist"
    path.write_bytes(plistlib.dumps(plist))
    run(["launchctl", "bootout", f"{_domain()}/{label}"])  # "not loaded" on a first install
    # bootout returns before the old process has exited (serve drains for up to 10 s) and launchd
    # refuses the bootstrap with "5: Input/output error" until it has, so retry for a while
    for _ in range(BOOTSTRAP_TRIES):
        done = run(["launchctl", "bootstrap", _domain(), str(path)])
        if done.returncode == 0:
            break
        _sleep(BOOTSTRAP_WAIT_S)
    else:
        raise ConfigError(f"launchctl bootstrap {path} failed: {done.stderr.strip()}")
    return path


def _bootout(label: str, *, agents_dir: Path, run: Runner) -> Path | None:
    """The removed plist, or None when it was not installed."""
    run(["launchctl", "bootout", f"{_domain()}/{label}"])
    path = agents_dir / f"{label}.plist"
    if not path.exists():
        return None
    path.unlink()
    return path


def install(*, exe: str, config_path: Path, agents_dir: Path, log_dir: Path, run: Runner) -> str:
    plist = plist_for(exe, config_path, log_dir)
    path = _bootstrap(LABEL, plist, agents_dir=agents_dir, log_dir=log_dir, run=run)
    return f"installed {path}; serve starts now and at every login (log {log_dir / 'serve.log'})"


def uninstall(*, agents_dir: Path, run: Runner) -> str:
    path = _bootout(LABEL, agents_dir=agents_dir, run=run)
    return "launchd agent: not installed" if path is None else f"removed {path}; serve stopped"


def tunnel_plist(command: list[str], log_dir: Path) -> dict[str, object]:
    log = str(log_dir / "tunnel.log")
    return {
        "Label": TUNNEL_LABEL,
        "ProgramArguments": command,
        "RunAtLoad": True,
        "KeepAlive": True,  # a tunnel client may exit cleanly on a lost session: always restart
        "ThrottleInterval": 10,
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PATH": PATH},
    }


def install_tunnel(
    command: list[str],
    *,
    agents_dir: Path,
    log_dir: Path,
    run: Runner,
    which: Callable[[str], str | None] = shutil.which,
) -> str:
    """`command[0]` is resolved here, on the owner's PATH: launchd's is bare."""
    if not command:
        raise ConfigError(
            'remote.tunnel: no command (e.g. ["ngrok", "http", "--url=<domain>", "8771"])'
        )
    first = command[0] if "/" in command[0] else which(command[0]) or command[0]
    plist = tunnel_plist([first, *command[1:]], log_dir)
    path = _bootstrap(TUNNEL_LABEL, plist, agents_dir=agents_dir, log_dir=log_dir, run=run)
    return (
        f"installed {path}; the tunnel starts now and at every login (log {log_dir / 'tunnel.log'})"
    )


def uninstall_tunnel(*, agents_dir: Path, run: Runner) -> str:
    path = _bootout(TUNNEL_LABEL, agents_dir=agents_dir, run=run)
    return "tunnel agent: not installed" if path is None else f"removed {path}; tunnel stopped"


def _agent_line(name: str, label: str, agents_dir: Path, run: Runner) -> str:
    if not (agents_dir / f"{label}.plist").exists():
        return f"{name}: not installed"
    done = run(["launchctl", "print", f"{_domain()}/{label}"])
    if done.returncode != 0:
        return f"{name}: installed, not loaded"
    state = next(
        (line.strip() for line in done.stdout.splitlines() if line.strip().startswith("state")),
        "state unknown",
    )
    return f"{name}: loaded ({state})"


def status(cfg: MachineConfig, *, agents_dir: Path, run: Runner) -> list[str]:
    url = local_url(cfg)
    lines = [_agent_line("launchd agent", LABEL, agents_dir, run)]
    info = fetch_status(cfg, timeout_s=5)
    if info is None:
        lines.append(f"serve: not answering at {url}")
    else:
        pending, embedder = len(info["pending"]), info["embedder"]
        lines.append(f"serve: up at {url}, pending {pending}, embedder {embedder}")
    if cfg.remote.enabled:
        lines.append(_agent_line("tunnel agent", TUNNEL_LABEL, agents_dir, run))
        remote = f"http://127.0.0.1:{cfg.remote.port}"
        try:
            up = httpx.get(f"{remote}/health", timeout=5).status_code == 200
        except httpx.TransportError:
            up = False
        where = f" behind {cfg.remote.public_url}" if cfg.remote.public_url else ""
        lines.append(
            f"remote listener: up at {remote}{where}"
            if up
            else f"remote listener: not answering at {remote}"
        )
    return lines
