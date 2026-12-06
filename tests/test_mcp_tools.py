import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import DownEmbedder, MakeKb
from fastmcp import Client
from fastmcp.exceptions import ToolError

from llm_kb.config import MachineConfig, ProjectSettings
from llm_kb.index import Index
from llm_kb.mcp_tools import build_mcp
from llm_kb.service import KbService

MachineCfg = Callable[..., MachineConfig]
KB_TOML = """
[[scopes]]
pattern = "projects/{project}/**"
scope = "project"
[[scopes]]
pattern = "global/**"
scope = "global"
[write]
guidelines = "WRITING-GUIDE.md"
"""
FILES = {
    "global/machine/ports.md": "# Machine\n\n## Ports\n\nThe local listener uses 8770.\n",
    "projects/alpha/README.md": (
        "# Alpha\n\n## Notes\n\nalpha deploy notes here.\n\n## Runbook\n\nx\n"
    ),
    "projects/beta/README.md": "# Beta\n\n## Notes\n\nbeta deploy notes here.\n",
}

pytestmark = pytest.mark.anyio


def _service(
    root: Path, cfg: MachineConfig, emb: DownEmbedder, *, with_index: bool = True
) -> KbService:
    service = KbService(cfg, Index.open(cfg, embedder=emb) if with_index else None)
    service.reconcile()
    return service


@pytest.fixture
def service(make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder) -> KbService:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    return _service(root, machine_config(root), embedder)


async def _call(service: KbService, tool: str, args: dict[str, Any]) -> Any:
    async with Client(build_mcp(service)) as client:
        return (await client.call_tool(tool, args)).data


async def test_read_tools_are_read_only_and_write_tools_are_not(service: KbService) -> None:
    async with Client(build_mcp(service)) as client:
        tools = {t.name: t.annotations for t in await client.list_tools()}
    reads = {"kb_search", "kb_read", "kb_list", "kb_guidelines"}
    writes = {"kb_edit", "kb_create", "kb_note", "kb_delete"}
    assert set(tools) == reads | writes
    assert all(tools[n].read_only_hint for n in reads)
    # no readOnlyHint: clients ask the user to confirm each write (design §9)
    assert all(tools[n].read_only_hint is False for n in writes)
    assert tools["kb_edit"].destructive_hint is True
    assert tools["kb_create"].destructive_hint is False
    assert tools["kb_delete"].destructive_hint is True


async def test_tool_order_and_idempotent_hints(service: KbService) -> None:
    async with Client(build_mcp(service)) as client:
        listed = await client.list_tools()
    assert [t.name for t in listed] == [
        "kb_search",
        "kb_read",
        "kb_list",
        "kb_guidelines",
        "kb_edit",
        "kb_create",
        "kb_note",
        "kb_delete",
    ]
    tools = {t.name: t.annotations for t in listed}
    assert all(a is not None and a.open_world_hint is False for a in tools.values())
    assert tools["kb_note"].destructive_hint is False
    assert tools["kb_create"].idempotent_hint is True
    assert tools["kb_delete"].idempotent_hint is True
    assert tools["kb_note"].idempotent_hint is not True
    assert tools["kb_edit"].idempotent_hint is not True


async def test_kb_edit_and_create_over_mcp(service: KbService) -> None:
    seen = await _call(service, "kb_read", {"path": "projects/alpha/README.md"})
    out = await _call(
        service,
        "kb_edit",
        {
            "path": "projects/alpha/README.md",
            "old_text": "alpha deploy notes here.",
            "new_text": "alpha deploys on Fridays.",
            "reason": "deploy day",
            "client": "test",
            "expected_sha256": seen["sha256"],
        },
    )
    assert out["path"] == "projects/alpha/README.md"
    assert "Fridays" in (service.root / "projects/alpha/README.md").read_text()
    made = await _call(
        service,
        "kb_create",
        {"path": "projects/alpha/runbook.md", "content": "# Runbook\n", "reason": "new"},
    )
    assert made["path"] == "projects/alpha/runbook.md"
    async with Client(build_mcp(service)) as client:
        with pytest.raises(ToolError, match="already exists"):
            await client.call_tool(
                "kb_create",
                {"path": "projects/alpha/runbook.md", "content": "# x\n", "reason": "again"},
            )
        with pytest.raises(ToolError, match="no inbox"):
            await client.call_tool("kb_note", {"title": "t", "content": "c"})


async def test_kb_search_result_shape(service: KbService) -> None:
    data = await _call(service, "kb_search", {"query": "listener 8770"})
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
    assert data["hits"][0]["path"] == "global/machine/ports.md"


async def test_kb_search_cwd_boosts_project(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder, tmp_path: Path
) -> None:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    cfg = machine_config(root).model_copy(
        update={"projects": [ProjectSettings(name="beta", paths=[tmp_path / "repo-beta"])]}
    )
    service = _service(root, cfg, embedder)
    data = await _call(
        service, "kb_search", {"query": "deploy notes", "cwd": str(tmp_path / "repo-beta/src")}
    )
    assert data["hits"][0]["path"] == "projects/beta/README.md"


async def test_kb_read_section_and_hash(service: KbService) -> None:
    data = await _call(service, "kb_read", {"path": "projects/alpha/README.md", "start_line": 3})
    assert (data["start_line"], data["end_line"], data["total_lines"]) == (3, 5, 9)
    assert data["text"].splitlines()[0] == "3\t## Notes"
    expected = hashlib.sha256(FILES["projects/alpha/README.md"].encode()).hexdigest()
    assert data["sha256"] == expected


async def test_kb_list_headings_and_prefix(service: KbService) -> None:
    data = await _call(service, "kb_list", {"path_prefix": "projects/"})
    assert data["truncated"] is False
    assert data["files"] == [
        {"path": "projects/alpha/README.md", "headings": ["Notes", "Runbook"]},
        {"path": "projects/beta/README.md", "headings": ["Notes"]},
    ]


async def test_kb_guidelines_missing_and_present(service: KbService) -> None:
    missing = await _call(service, "kb_guidelines", {})
    assert missing == {"path": None, "text": "This knowledge base has no writing guide."}
    (service.root / "WRITING-GUIDE.md").write_text("# Writing\n\nBe brief.\n")
    present = await _call(service, "kb_guidelines", {})
    assert present == {"path": "WRITING-GUIDE.md", "text": "# Writing\n\nBe brief.\n"}


async def test_tool_refusal_is_tool_error_and_server_survives(service: KbService) -> None:
    async with Client(build_mcp(service)) as client:
        with pytest.raises(ToolError, match="not a file of this knowledge base"):
            await client.call_tool("kb_read", {"path": "../secret.md"})
        with pytest.raises(ToolError, match="empty query"):
            await client.call_tool("kb_search", {"query": "  "})
        ok = await client.call_tool("kb_search", {"query": "8770"})
    assert ok.data["hits"]


async def test_files_only_service_greps(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    service = _service(root, machine_config(root), embedder, with_index=False)
    data = await _call(service, "kb_search", {"query": "8770"})
    assert data["level"] == "grep"
    assert data["hits"][0]["path"] == "global/machine/ports.md"
    assert "note" in data
