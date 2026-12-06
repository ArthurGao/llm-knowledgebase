"""The read tools (design §8) as an MCP server. Each docstring is what clients show the model."""

from collections.abc import Callable
from typing import Any, Protocol

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AuthProvider
from mcp.types import ToolAnnotations

from llm_kb.errors import LlmKbError

READ_TOOLS = frozenset({"kb_search", "kb_read", "kb_list", "kb_guidelines"})  # safe to repeat
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
# No readOnlyHint: Claude and ChatGPT ask the user to confirm each write (design §9).
# Idempotent: a repeat has no further effect (a second create is refused, a second delete
# finds nothing). Not kb_note (each call adds a note) nor kb_edit (new_text may hold old_text).
ADDS = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
ADDS_ONCE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
CHANGES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)
REMOVES = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)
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

    def edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        reason: str,
        client: str | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]: ...

    def create(
        self, path: str, content: str, reason: str, client: str | None = None
    ) -> dict[str, Any]: ...

    def note(
        self,
        title: str,
        content: str,
        suggested_target: str | None = None,
        client: str | None = None,
    ) -> dict[str, Any]: ...

    def delete(self, path: str, reason: str, client: str | None = None) -> dict[str, Any]: ...


def _tool_errors[T](call: Callable[[], T]) -> T:
    """A refusal or bad input reaches the client as a tool error with its message."""
    try:
        return call()
    except LlmKbError as exc:
        raise ToolError(str(exc)) from exc


def build_mcp(service: KbTools, *, auth: AuthProvider | None = None) -> FastMCP:
    mcp = FastMCP("llm-kb", instructions=INSTRUCTIONS, auth=auth)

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

    @mcp.tool(annotations=CHANGES)
    def kb_edit(
        path: str,
        old_text: str,
        new_text: str,
        reason: str,
        client: str | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Replace text in a knowledge-base page. `old_text` must occur exactly once in the file
        (copy it from kb_read, without line numbers); pass `expected_sha256` from that kb_read so
        a page changed since is refused. `reason` says why, for the owner's review. Follow
        kb_guidelines. Written to the working tree, never committed."""
        return _tool_errors(
            lambda: service.edit(path, old_text, new_text, reason, client, expected_sha256)
        )

    @mcp.tool(annotations=ADDS_ONCE)
    def kb_create(
        path: str, content: str, reason: str, client: str | None = None
    ) -> dict[str, Any]:
        """Create a new Markdown page (refused if it exists: use kb_edit). Place it where
        kb_guidelines says; `reason` says why. Written to the working tree, never committed."""
        return _tool_errors(lambda: service.create(path, content, reason, client))

    @mcp.tool(annotations=ADDS)
    def kb_note(
        title: str,
        content: str,
        suggested_target: str | None = None,
        client: str | None = None,
    ) -> dict[str, Any]:
        """Leave a short note in the knowledge base's notes folder (`[write] inbox`), when you are
        not sure which page something belongs in; `suggested_target` is the page you would put
        it in. Never put keys, passwords or customer material in a note."""
        return _tool_errors(lambda: service.note(title, content, suggested_target, client))

    @mcp.tool(annotations=REMOVES)
    def kb_delete(path: str, reason: str, client: str | None = None) -> dict[str, Any]:
        """Delete a note from the notes folder (only notes: pages are never deleted). The note is
        kept in the owner's trash, so a mistaken delete can be undone."""
        return _tool_errors(lambda: service.delete(path, reason, client))

    return mcp
