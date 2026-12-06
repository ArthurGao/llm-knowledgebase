"""The remote listener (design §5, §10, K5): bearer auth, remote visibility and write policy."""

import json
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import DownEmbedder, MakeKb, running
from fastmcp import Client
from fastmcp.exceptions import ToolError

from llm_kb.config import MachineConfig, RemoteSettings
from llm_kb.errors import ConfigError
from llm_kb.index import Index
from llm_kb.remote import build_remote_app, remote_servers, remote_token
from llm_kb.serve import build_app
from llm_kb.service import KbService

MachineCfg = Callable[..., MachineConfig]
LOCAL = "l" * 64
BEARER = "r" * 64
AUTH = {"Authorization": f"Bearer {BEARER}"}
KB_TOML = """
[remote]
read_deny = ["global/machine/**", "inbox/**"]
write_deny = ["global/machine/**", "**/CLAUDE.md"]
[write]
guidelines = "WRITING-GUIDE.md"
inbox = "inbox/"
"""
FILES = {
    "global/machine/ports.md": "# Ports\n\n## Listener\n\nThe zebra listener uses 8770.\n",
    "global/practice.md": "# Practice\n\n## Zebra\n\nZebra crossings are drawn in white.\n",
    "projects/alpha/README.md": "# Alpha\n\n## Notes\n\nAlpha notes.\n",
    "WRITING-GUIDE.md": "# Writing guide\n\nWrite short pages.\n",
}


@pytest.fixture
def service(make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder) -> KbService:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    (root / ".gitignore").write_text("inbox/\n")
    cfg = machine_config(root)
    svc = KbService(cfg, Index.open(cfg, embedder=embedder))
    svc.reconcile()
    return svc


def test_remote_listener_requires_the_bearer_everywhere_but_health(service: KbService) -> None:
    with running(build_remote_app(service, token=BEARER)) as url:
        assert httpx.post(f"{url}/mcp").status_code == 401
        assert httpx.post(f"{url}/mcp", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert (
            httpx.post(f"{url}/mcp", headers={"Authorization": f"Bearer {LOCAL}"}).status_code
            == 401
        )
        health = httpx.get(f"{url}/health")
        assert health.status_code == 200 and health.json() == {"ok": True}  # nothing about the KB
        # the local listener's routes do not exist here, with or without the bearer
        assert httpx.get(f"{url}/status", headers=AUTH).status_code == 404
        assert httpx.get(f"{url}/auth", params={"nonce": "ab" * 16}).status_code in (401, 404)


def test_local_token_does_not_open_the_remote_listener_and_vice_versa(service: KbService) -> None:
    with running(build_app(service, token=LOCAL)) as url:
        assert httpx.get(f"{url}/status", headers=AUTH).status_code == 401


def test_remote_host_must_be_the_public_name(service: KbService) -> None:
    app = build_remote_app(service, token=BEARER, public_url="https://kb.example.org")
    with running(app) as url:
        evil = httpx.post(f"{url}/mcp", headers=AUTH | {"Host": "evil.example"})
        assert evil.status_code in (403, 421)
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        }
        accept = {"Accept": "application/json, text/event-stream"}
        public = httpx.post(
            f"{url}/mcp", json=init, headers=AUTH | accept | {"Host": "kb.example.org"}
        )
        assert public.status_code == 200  # what the tunnel forwards


@pytest.mark.anyio
async def test_remote_clients_never_see_denied_areas(service: KbService) -> None:
    with running(build_remote_app(service, token=BEARER)) as url:
        async with Client(f"{url}/mcp", auth=BEARER) as client:
            found = await client.call_tool("kb_search", {"query": "zebra"})
            paths = {h["path"] for h in found.data["hits"]}
            # the fake embedder ranks every page: what matters is that the denied one is absent
            assert "global/practice.md" in paths and "global/machine/ports.md" not in paths
            listed = await client.call_tool("kb_list", {"path_prefix": "global/"})
            assert [f["path"] for f in listed.data["files"]] == ["global/practice.md"]
            with pytest.raises(ToolError, match="not readable remotely"):
                await client.call_tool("kb_read", {"path": "global/machine/ports.md"})
            ok = await client.call_tool("kb_read", {"path": "global/practice.md"})
            assert "white" in ok.data["text"]
            guide = await client.call_tool("kb_guidelines", {})
            assert guide.data["path"] == "WRITING-GUIDE.md"


@pytest.mark.anyio
async def test_the_local_listener_still_sees_everything(service: KbService) -> None:
    with running(build_app(service, token=LOCAL)) as url:
        async with Client(f"{url}/mcp", auth=LOCAL) as client:
            found = await client.call_tool("kb_search", {"query": "zebra"})
    assert "global/machine/ports.md" in {h["path"] for h in found.data["hits"]}


@pytest.mark.anyio
async def test_remote_writes_follow_the_remote_policy_and_are_journaled_as_remote(
    service: KbService,
) -> None:
    with running(build_remote_app(service, token=BEARER)) as url:
        async with Client(f"{url}/mcp", auth=BEARER) as client:
            with pytest.raises(ToolError, match="remote"):
                await client.call_tool(
                    "kb_edit",
                    {
                        "path": "global/machine/ports.md",
                        "old_text": "8770",
                        "new_text": "1",
                        "reason": "r",
                    },
                )
            with pytest.raises(ToolError, match="writing guide"):
                await client.call_tool(
                    "kb_edit",
                    {
                        "path": "WRITING-GUIDE.md",
                        "old_text": "short",
                        "new_text": "long",
                        "reason": "r",
                    },
                )
            made = await client.call_tool(
                "kb_create",
                {
                    "path": "projects/alpha/new.md",
                    "content": "# New\n",
                    "reason": "phone",
                    "client": "claude-ios",
                },
            )
    assert made.data["path"] == "projects/alpha/new.md"
    assert "1" not in (service.root / "global/machine/ports.md").read_text().split("uses ")[1][:2]
    journal = service.writer.journal.read_text().splitlines()
    assert json.loads(journal[-1])["listener"] == "remote"


def _cfg(machine_config: MachineCfg, tmp_path: Path, **remote: Any) -> MachineConfig:
    base = machine_config(tmp_path)
    return base.model_copy(update={"remote": RemoteSettings(enabled=True, **remote)})


def test_remote_token_from_the_environment(
    machine_config: MachineCfg, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(machine_config, tmp_path, bearer_token_env="KB_TEST_BEARER")
    monkeypatch.setenv("KB_TEST_BEARER", BEARER)
    assert remote_token(cfg) == BEARER
    monkeypatch.setenv("KB_TEST_BEARER", "short")
    with pytest.raises(ConfigError, match="at least 32"):
        remote_token(cfg)


def test_remote_token_file_when_the_environment_has_none(
    machine_config: MachineCfg, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(machine_config, tmp_path, bearer_token_env="KB_TEST_BEARER")
    monkeypatch.delenv("KB_TEST_BEARER", raising=False)
    first = remote_token(cfg)
    path = cfg.index_dir.with_name("remote.token")
    assert len(first) >= 32 and path.read_text().strip() == first
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert remote_token(cfg) == first  # stable across restarts


def test_serve_refuses_oauth_until_it_is_built(
    machine_config: MachineCfg, tmp_path: Path, service: KbService
) -> None:
    cfg = _cfg(machine_config, tmp_path, auth="oauth")
    with pytest.raises(ConfigError, match="oauth"):
        remote_servers(service, cfg)


def test_remote_listener_binds_loopback_on_its_own_port(
    machine_config: MachineCfg, tmp_path: Path, service: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_KB_BEARER", BEARER)
    servers = remote_servers(service, _cfg(machine_config, tmp_path, port=8771))
    assert [(s.config.host, s.config.port) for s in servers] == [("127.0.0.1", 8771)]
    off = machine_config(tmp_path)
    assert remote_servers(service, off) == []


@pytest.mark.anyio
async def test_remote_guidelines_obey_read_deny(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    toml = '[remote]\nread_deny = ["private/**"]\n[write]\nguidelines = "private/GUIDE.md"\n'
    root = make_kb({"private/GUIDE.md": "# Guide\n\nsecret house rules\n"}, kb_toml=toml)
    cfg = machine_config(root)
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    try:
        with running(build_remote_app(service, token=BEARER)) as url:
            async with Client(f"{url}/mcp", auth=BEARER) as client:
                with pytest.raises(ToolError, match="not readable remotely"):
                    await client.call_tool("kb_guidelines", {})
        assert service.guidelines()["text"].endswith("secret house rules\n")  # local: unchanged
    finally:
        service.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("kb_edit", {"path": "inbox/2026-12-06-n.md", "old_text": "guess", "new_text": "x"}),
        ("kb_edit", {"path": "inbox/missing.md", "old_text": "guess", "new_text": "x"}),
        ("kb_create", {"path": "inbox/2026-12-06-n.md", "content": "# x\n"}),
        ("kb_create", {"path": "inbox/missing.md", "content": "# x\n"}),
    ],
)
async def test_remote_writes_never_probe_read_denied_paths(
    service: KbService, tool: str, args: dict[str, str]
) -> None:
    """A read-denied page must not be guessed through edit errors ("occurs 0 times") nor its
    existence tested through create ("already exists"): one refusal, whatever is on disk."""
    note = service.root / "inbox/2026-12-06-n.md"
    note.parent.mkdir(exist_ok=True)
    note.write_text("# Note\n\nguess what\n")
    with running(build_remote_app(service, token=BEARER)) as url:
        async with Client(f"{url}/mcp", auth=BEARER) as client:
            with pytest.raises(ToolError) as refused:
                await client.call_tool(tool, args | {"reason": "r"})
    assert str(refused.value) == f"{args['path']}: not readable remotely"
    assert note.read_text() == "# Note\n\nguess what\n"
    assert not (service.root / "inbox/missing.md").exists()


@pytest.mark.anyio
async def test_remote_kb_delete_removes_a_note_and_nothing_else(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    toml = KB_TOML.replace('inbox = "inbox/"', 'inbox = "notes/"')
    files = dict(FILES) | {"notes/2026-12-06-zebra.md": "# Zebra note\n\nzebra from the phone\n"}
    root = make_kb(files, kb_toml=toml)
    cfg = machine_config(root)
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    service.reconcile()
    with running(build_remote_app(service, token=BEARER)) as url:
        async with Client(f"{url}/mcp", auth=BEARER) as client:
            for denied in ["global/practice.md", "global/machine/ports.md"]:
                with pytest.raises(ToolError, match=r"only notes|denied to remote writes"):
                    await client.call_tool("kb_delete", {"path": denied, "reason": "x"})
            out = await client.call_tool(
                "kb_delete", {"path": "notes/2026-12-06-zebra.md", "reason": "phone test"}
            )
    assert out.data["path"] == "notes/2026-12-06-zebra.md"
    assert not (root / "notes/2026-12-06-zebra.md").exists()
    assert (root / "global/practice.md").exists() and (root / "global/machine/ports.md").exists()
    entry = json.loads(service.writer.journal.read_text().splitlines()[-1])
    assert (entry["tool"], entry["listener"]) == ("kb_delete", "remote")
