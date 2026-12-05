import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from conftest import DownEmbedder, MakeKb, running
from fastmcp import Client
from fastmcp.exceptions import ToolError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from llm_kb.auth import ensure_token
from llm_kb.config import LocalSettings, MachineConfig, ProjectSettings
from llm_kb.index import Index
from llm_kb.serve import build_app
from llm_kb.service import FILES_ONLY_NOTE, KbService
from llm_kb.stdio_front import build_front

MachineCfg = Callable[..., MachineConfig]
KB_TOML = '[[scopes]]\npattern = "projects/{project}/**"\nscope = "project"\n'
FILES = {
    "global/ports.md": "# Machine\n\n## Ports\n\nThe local listener uses 8770.\n",
    "projects/alpha/README.md": "# Alpha\n\n## Notes\n\nalpha deploy notes here.\n",
    "projects/beta/README.md": "# Beta\n\n## Notes\n\nbeta deploy notes here.\n",
}

pytestmark = pytest.mark.anyio


@pytest.fixture
def served(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> Iterator[tuple[MachineConfig, KbService]]:
    """serve running on an ephemeral port; the returned config points the front at it. The
    caller's cwd (this test process's) belongs to project beta."""
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    cfg = machine_config(root).model_copy(
        update={"projects": [ProjectSettings(name="beta", paths=[Path(os.getcwd())])]}
    )
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    service.reconcile()
    with running(build_app(service, token=ensure_token(cfg))) as url:
        port = int(url.rsplit(":", 1)[1])
        yield cfg.model_copy(update={"local": LocalSettings(port=port)}), service
    service.close()


async def _call(cfg: MachineConfig, tool: str, args: dict[str, object]) -> dict[str, object]:
    async with Client(build_front(cfg)) as client:
        return (await client.call_tool(tool, args)).data  # type: ignore[no-any-return]


async def test_stdio_forwards_to_serve(served: tuple[MachineConfig, KbService]) -> None:
    cfg, service = served
    data = await _call(cfg, "kb_search", {"query": "listener 8770", "cwd": "/nowhere"})
    direct = service.search("listener 8770", cwd="/nowhere")
    assert data == json.loads(json.dumps(direct))  # as it crosses the wire
    assert data["level"] == "hybrid" and "note" not in data


async def test_stdio_adds_cwd(served: tuple[MachineConfig, KbService]) -> None:
    cfg, _ = served
    data = await _call(cfg, "kb_search", {"query": "deploy notes"})
    assert data["hits"][0]["path"] == "projects/beta/README.md"  # type: ignore[index]


async def test_stdio_passes_tool_errors_through(
    served: tuple[MachineConfig, KbService], capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _ = served
    async with Client(build_front(cfg)) as client:
        with pytest.raises(ToolError, match="not a file of this knowledge base"):
            await client.call_tool("kb_read", {"path": "../x.md"})
    assert "serve unavailable" not in capsys.readouterr().err  # serve's answer, not a fallback


async def test_stdio_falls_back_when_serve_down(
    make_kb: MakeKb, machine_config: MachineCfg, unused_tcp_port: int
) -> None:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    cfg = machine_config(root).model_copy(update={"local": LocalSettings(port=unused_tcp_port)})
    data = await _call(cfg, "kb_search", {"query": "listener 8770"})
    assert data["level"] == "grep"
    assert data["note"] == FILES_ONLY_NOTE
    assert data["hits"][0]["path"] == "global/ports.md"  # type: ignore[index]
    read = await _call(cfg, "kb_read", {"path": "global/ports.md", "start_line": 3})
    assert read["text"] == "3\t## Ports\n4\t\n5\tThe local listener uses 8770."
    assert not (cfg.index_dir / "state.sqlite").exists()  # the fallback writes nothing


async def test_cli_mcp_stdio_subprocess(
    make_kb: MakeKb, machine_config: MachineCfg, unused_tcp_port: int, tmp_path: Path
) -> None:
    from fastmcp.client.transports import StdioTransport

    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'kb_root = "{root}"\nindex_dir = "{tmp_path / "ix"}"\n[local]\nport = {unused_tcp_port}\n'
    )
    transport = StdioTransport(
        command=sys.executable,
        args=["-c", "import sys; from llm_kb.cli import main; sys.exit(main())", "mcp", "--stdio"],
        env={**os.environ, "LLM_KB_CONFIG": str(cfg_file)},
    )
    async with Client(transport) as client:
        result = await client.call_tool("kb_search", {"query": "listener 8770"})
    assert result.data["level"] == "grep"
    assert result.data["hits"][0]["path"] == "global/ports.md"


async def test_stdio_never_sends_the_token_to_an_unproven_server(
    make_kb: MakeKb, machine_config: MachineCfg
) -> None:
    """Something else listens on serve's port (another local user, a stale process): it cannot
    prove it holds the token, so the front answers from the files and never sends the token."""
    seen: list[str | None] = []

    async def anything(request: Request) -> JSONResponse:
        seen.append(request.headers.get("authorization"))
        return JSONResponse({"proof": "0" * 64})

    impostor = Starlette(routes=[Route("/{path:path}", anything, methods=["GET", "POST"])])
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    with running(impostor) as url:
        cfg = machine_config(root).model_copy(
            update={"local": LocalSettings(port=int(url.rsplit(":", 1)[1]))}
        )
        ensure_token(cfg)
        data = await _call(cfg, "kb_search", {"query": "listener 8770"})
    assert data["level"] == "grep" and data["note"] == FILES_ONLY_NOTE
    assert seen and all(h is None for h in seen)


async def test_stdio_forwards_writes_to_serve(served: tuple[MachineConfig, KbService]) -> None:
    cfg, service = served
    out = await _call(
        cfg,
        "kb_create",
        {"path": "global/new.md", "content": "# New\n\nnarwhal\n", "reason": "r"},
    )
    assert out["path"] == "global/new.md"
    hits = service.search("narwhal", k=20)["hits"]
    assert [h["source"] for h in hits if h["path"] == "global/new.md"] == ["index"]  # serve synced


async def test_stdio_writes_to_the_files_when_serve_is_down(
    make_kb: MakeKb, machine_config: MachineCfg, unused_tcp_port: int
) -> None:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    cfg = machine_config(root).model_copy(update={"local": LocalSettings(port=unused_tcp_port)})
    out = await _call(
        cfg, "kb_create", {"path": "global/new.md", "content": "# N\n", "reason": "r"}
    )
    assert out["path"] == "global/new.md"
    assert (root / "global/new.md").read_text() == "# N\n"


async def test_stdio_never_repeats_a_write_serve_took(
    served: tuple[MachineConfig, KbService], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, service = served
    import time

    from llm_kb import stdio_front

    def slow_create(*args: object, **kwargs: object) -> dict[str, object]:
        time.sleep(2)  # serve took the call; its answer comes too late
        return {"path": "global/slow.md", "sha256": "x"}

    monkeypatch.setattr(service, "create", slow_create)
    monkeypatch.setattr(stdio_front, "CALL_TIMEOUT_S", 0.5)
    async with Client(build_front(cfg)) as client:
        with pytest.raises(ToolError, match="may have"):
            await client.call_tool(
                "kb_create", {"path": "global/slow.md", "content": "# S\n", "reason": "r"}
            )
    assert not (service.root / "global/slow.md").exists()  # the files fallback did not run it
