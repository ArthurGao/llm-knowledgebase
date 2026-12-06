import os
import plistlib
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from llm_kb.config import LocalSettings, MachineConfig
from llm_kb.launchd import LABEL, install, plist_for, status, uninstall

EXE = "/Users/someone/.local/bin/llm-kb"
DOMAIN = f"gui/{os.getuid()}"


class FakeLaunchctl:
    def __init__(self, loaded: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.loaded = loaded

    def __call__(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        verb = args[1]
        if verb == "bootout":
            was, self.loaded = self.loaded, False
            return subprocess.CompletedProcess(args, 0 if was else 3, "", "No such process")
        if verb == "bootstrap":
            self.loaded = True
        if verb == "print" and not self.loaded:
            return subprocess.CompletedProcess(args, 113, "", "Could not find service")
        return subprocess.CompletedProcess(args, 0, "state = running\n", "")


@pytest.fixture
def dirs(tmp_path: Path) -> dict[str, Path]:
    return {
        "config_path": tmp_path / "config.toml",
        "agents_dir": tmp_path / "LaunchAgents",
        "log_dir": tmp_path / "Logs/llm-kb",
    }


def test_plist_contents(tmp_path: Path) -> None:
    plist = plist_for(EXE, tmp_path / "config.toml", tmp_path / "logs")
    assert plist["Label"] == LABEL == "io.github.llm-kb.serve"
    assert plist["ProgramArguments"] == [EXE, "--config", str(tmp_path / "config.toml"), "serve"]
    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert (
        plist["StandardOutPath"] == plist["StandardErrorPath"] == str(tmp_path / "logs/serve.log")
    )
    assert plist["EnvironmentVariables"] == {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    }


def test_install_bootstraps_and_is_idempotent(dirs: dict[str, Path]) -> None:
    run = FakeLaunchctl()
    install(exe=EXE, run=run, **dirs)
    install(exe=EXE, run=run, **dirs)
    plist_path = dirs["agents_dir"] / f"{LABEL}.plist"
    assert [c[1] for c in run.calls] == ["bootout", "bootstrap", "bootout", "bootstrap"]
    assert run.calls[1] == ["launchctl", "bootstrap", DOMAIN, str(plist_path)]
    assert run.calls[0] == ["launchctl", "bootout", f"{DOMAIN}/{LABEL}"]
    assert list(dirs["agents_dir"].iterdir()) == [plist_path]
    assert plistlib.loads(plist_path.read_bytes())["ProgramArguments"][0] == EXE
    assert dirs["log_dir"].is_dir()


def test_install_reports_bootstrap_failure(dirs: dict[str, Path]) -> None:
    def failing(args: list[str]) -> subprocess.CompletedProcess[str]:
        code = 5 if args[1] == "bootstrap" else 0
        return subprocess.CompletedProcess(args, code, "", "Input/output error")

    from llm_kb.errors import ConfigError

    with pytest.raises(ConfigError, match="Input/output error"):
        install(exe=EXE, run=failing, **dirs)


def test_uninstall_removes_plist(dirs: dict[str, Path]) -> None:
    run = FakeLaunchctl()
    install(exe=EXE, run=run, **dirs)
    uninstall(agents_dir=dirs["agents_dir"], run=run)
    assert not (dirs["agents_dir"] / f"{LABEL}.plist").exists()
    assert run.calls[-1] == ["launchctl", "bootout", f"{DOMAIN}/{LABEL}"]
    uninstall(agents_dir=dirs["agents_dir"], run=run)  # not installed: still fine


def _cfg_on_port(
    machine_config: Callable[..., MachineConfig], dirs: dict[str, Path], port: int
) -> MachineConfig:
    kb = dirs["config_path"].parent / "kb"
    kb.mkdir()
    return machine_config(kb).model_copy(update={"local": LocalSettings(port=port)})


def test_status_reports_agent_and_health(
    dirs: dict[str, Path], unused_tcp_port: int, machine_config: Callable[..., MachineConfig]
) -> None:
    run = FakeLaunchctl()
    cfg = _cfg_on_port(machine_config, dirs, unused_tcp_port)
    url = f"http://127.0.0.1:{unused_tcp_port}"
    assert status(cfg, agents_dir=dirs["agents_dir"], run=run) == [
        "launchd agent: not installed",
        f"serve: not answering at {url}",
    ]
    install(exe=EXE, run=run, **dirs)
    assert status(cfg, agents_dir=dirs["agents_dir"], run=run)[0] == (
        "launchd agent: loaded (state = running)"
    )


def test_status_installed_but_not_loaded(
    dirs: dict[str, Path], unused_tcp_port: int, machine_config: Callable[..., MachineConfig]
) -> None:
    run = FakeLaunchctl()
    install(exe=EXE, run=run, **dirs)
    run(["launchctl", "bootout", f"{DOMAIN}/{LABEL}"])  # stopped by hand
    cfg = _cfg_on_port(machine_config, dirs, unused_tcp_port)
    lines = status(cfg, agents_dir=dirs["agents_dir"], run=run)
    assert lines[0] == "launchd agent: installed, not loaded"


TUNNEL = ["/opt/homebrew/bin/ngrok", "http", "--url=kb-test.ngrok-free.app", "8771"]


def test_tunnel_agent_runs_the_configured_command(dirs: dict[str, Path]) -> None:
    from llm_kb.launchd import TUNNEL_LABEL, install_tunnel

    run = FakeLaunchctl()
    install_tunnel(TUNNEL, agents_dir=dirs["agents_dir"], log_dir=dirs["log_dir"], run=run)
    path = dirs["agents_dir"] / f"{TUNNEL_LABEL}.plist"
    plist = plistlib.loads(path.read_bytes())
    assert TUNNEL_LABEL == "io.github.llm-kb.tunnel"
    assert plist["ProgramArguments"] == TUNNEL
    assert plist["KeepAlive"] is True  # a tunnel that exits is restarted, clean exit or not
    assert plist["StandardOutPath"] == str(dirs["log_dir"] / "tunnel.log")
    assert run.calls[-1] == ["launchctl", "bootstrap", DOMAIN, str(path)]


def test_tunnel_agent_uninstall(dirs: dict[str, Path]) -> None:
    from llm_kb.launchd import TUNNEL_LABEL, install_tunnel, uninstall_tunnel

    run = FakeLaunchctl()
    install_tunnel(TUNNEL, agents_dir=dirs["agents_dir"], log_dir=dirs["log_dir"], run=run)
    uninstall_tunnel(agents_dir=dirs["agents_dir"], run=run)
    assert not (dirs["agents_dir"] / f"{TUNNEL_LABEL}.plist").exists()
    assert run.calls[-1] == ["launchctl", "bootout", f"{DOMAIN}/{TUNNEL_LABEL}"]


def test_tunnel_refuses_an_empty_command(dirs: dict[str, Path]) -> None:
    from llm_kb.errors import ConfigError
    from llm_kb.launchd import install_tunnel

    with pytest.raises(ConfigError, match=r"remote\.tunnel"):
        install_tunnel(
            [], agents_dir=dirs["agents_dir"], log_dir=dirs["log_dir"], run=FakeLaunchctl()
        )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr("llm_kb.launchd._sleep", slept.append)
    return slept


def test_install_waits_for_the_old_agent_to_stop(
    dirs: dict[str, Path], no_sleep: list[float]
) -> None:
    # bootout returns before the old serve has exited (it shuts down gracefully for up to 10 s);
    # launchd refuses the bootstrap with EIO until then (seen live 2026-12-06)
    run = FakeLaunchctl(loaded=True)
    refusals = iter([True, True, False])
    plain = run.__call__

    def slow_exit(args: list[str]) -> subprocess.CompletedProcess[str]:
        if args[1] == "bootstrap" and next(refusals):
            run.calls.append(args)
            return subprocess.CompletedProcess(
                args, 5, "", "Bootstrap failed: 5: Input/output error"
            )
        return plain(args)

    install(exe=EXE, run=slow_exit, **dirs)
    assert [c[1] for c in run.calls] == ["bootout", "bootstrap", "bootstrap", "bootstrap"]
    assert run.loaded
    assert len(no_sleep) == 2


def test_install_gives_up_after_the_shutdown_window(
    dirs: dict[str, Path], no_sleep: list[float]
) -> None:
    def failing(args: list[str]) -> subprocess.CompletedProcess[str]:
        code = 5 if args[1] == "bootstrap" else 0
        return subprocess.CompletedProcess(args, code, "", "Input/output error")

    from llm_kb.errors import ConfigError

    with pytest.raises(ConfigError, match="Input/output error"):
        install(exe=EXE, run=failing, **dirs)
    assert 10 <= sum(no_sleep) <= 20  # covers serve's 10 s graceful shutdown, then stops
