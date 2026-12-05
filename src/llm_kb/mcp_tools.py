"""The read tools (design §8) as an MCP server. Each docstring is what clients show the model."""

from collections.abc import Callable
from typing import Any, Protocol

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

from llm_kb.errors import LlmKbError

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
INSTRUCTIONS = (
    "The owner's knowledge base: their projects, engineering practices, machines and accounts. "
    "Search it before answering questions about those; read the lines a hit points to with kb_read."
)


class KbTools(Protocol):
    """What the tools call: `KbService` in serve, the forwarding front in `llm-kb mcp --stdio`."""

    def search(
        self,
        query: str,
        project: str | None = None,
        scope: str | None = None,
        k: int | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]: ...

    def read(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> dict[str, Any]: ...

    def list(self, path_prefix: str = "") -> dict[str, Any]: ...

    def guidelines(self) -> dict[str, Any]: ...


def _tool_errors[T](call: Callable[[], T]) -> T:
    """A refusal or bad input reaches the client as a tool error with its message."""
    try:
        return call()
    except LlmKbError as exc:
        raise ToolError(str(exc)) from exc


def build_mcp(service: KbTools) -> FastMCP:
    mcp = FastMCP("llm-kb", instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_ONLY)
    def kb_search(
        query: str,
        project: str | None = None,
        scope: str | None = None,
        k: int | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        """Search the knowledge base. Returns up to k (≤ 20) hits, each a file path with a line
        range, its heading path and a snippet; `level` says how it searched (hybrid, bm25, grep).
        `project` limits to one project; `scope` to "global" or "project"; `cwd` (the caller's
        working directory) ranks that project's pages first."""
        return _tool_errors(lambda: service.search(query, project, scope, k, cwd))

    @mcp.tool(annotations=READ_ONLY)
    def kb_read(
        path: str, start_line: int | None = None, end_line: int | None = None
    ) -> dict[str, Any]:
        """Read lines of a knowledge-base file, numbered. With only start_line, returns the
        section that starts or contains it; with neither, the whole file (capped at 200 lines).
        `sha256` identifies the version read."""
        return _tool_errors(lambda: service.read(path, start_line, end_line))

    @mcp.tool(annotations=READ_ONLY)
    def kb_list(path_prefix: str = "") -> dict[str, Any]:
        """List knowledge-base files under a path prefix (e.g. "projects/") with each file's
        second-level headings: an outline for browsing."""
        return _tool_errors(lambda: service.list(path_prefix))

    @mcp.tool(annotations=READ_ONLY)
    def kb_guidelines() -> dict[str, Any]:
        """The knowledge base's writing guide: where things go and how pages are written. Read it
        before proposing changes to the knowledge base."""
        return _tool_errors(service.guidelines)

    return mcp
