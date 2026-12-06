"""`llm-kb mcp --stdio`: what Claude Code, Codex and Claude Desktop start (design §5). It holds no
index: each call goes to `serve` on 127.0.0.1, and when `serve` is down the same tools answer from
the files, so a client never loses the knowledge base."""

import os
import sys
import threading
from typing import Any

import anyio
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from llm_kb.auth import local_url, verified_token
from llm_kb.config import MachineConfig
from llm_kb.errors import ServeCallFailed, ServeUnavailable
from llm_kb.mcp_tools import READ_TOOLS, build_mcp
from llm_kb.service import KbService

CALL_TIMEOUT_S = 60  # a search re-embeds nothing, but serve may be busy indexing


async def call_serve(
    cfg: MachineConfig, tool: str, args: dict[str, Any], *, timeout_s: float = 1.0
) -> dict[str, Any]:
    """One tool call on `serve`. A refusal from serve is a ToolError; failing to reach it is
    ServeUnavailable; failing after the call was sent is ServeCallFailed (it may have run)."""
    sent = False
    try:
        token = await anyio.to_thread.run_sync(lambda: verified_token(cfg, timeout_s=timeout_s))
        async with Client(
            local_url(cfg) + "/mcp", auth=token, timeout=CALL_TIMEOUT_S, init_timeout=timeout_s
        ) as client:
            sent = True  # from here the call may have run
            result = await client.call_tool(tool, args)
    except ToolError:
        raise
    except Exception as exc:
        problem = f"{local_url(cfg)}: {type(exc).__name__}: {exc}"
        raise (ServeCallFailed if sent else ServeUnavailable)(problem) from exc
    data: dict[str, Any] = result.data
    return data


class Forwarder:
    """The tools, answered by `serve` when it is up and by the files when it is not. A write that
    serve took but did not answer is never repeated against the files."""

    def __init__(self, cfg: MachineConfig, connect_timeout_s: float) -> None:
        self.cfg = cfg
        self.timeout_s = connect_timeout_s
        self._files: KbService | None = None
        self._files_lock = threading.Lock()

    def _files_only(self) -> KbService:
        with self._files_lock:
            if self._files is None:
                self._files = KbService(self.cfg, None)
            return self._files

    def _forward(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """`tool` on serve, else the files-only service's method of the same name (`kb_x` → `x`)
        with the same arguments."""

        def fallback(files: KbService) -> dict[str, Any]:
            result: dict[str, Any] = getattr(files, tool.removeprefix("kb_"))(**args)
            return result

        try:
            return anyio.run(lambda: call_serve(self.cfg, tool, args, timeout_s=self.timeout_s))
        except ServeUnavailable as exc:
            print(f"llm-kb: serve unavailable, answering from the files ({exc})", file=sys.stderr)
            return fallback(self._files_only())
        except ServeCallFailed as exc:
            if tool in READ_TOOLS:  # a read can safely run again
                return fallback(self._files_only())
            raise ToolError(
                f"serve took {tool} but did not answer; the write may have happened: check with "
                f"kb_read before trying again ({exc})"
            ) from exc

    def search(
        self,
        query: str,
        project: str | None = None,
        scope: str | None = None,
        k: int | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        cwd = cwd or os.getcwd()  # the client started this process in its project
        args = {"query": query, "project": project, "scope": scope, "k": k, "cwd": cwd}
        return self._forward("kb_search", args)

    def read(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> dict[str, Any]:
        return self._forward(
            "kb_read", {"path": path, "start_line": start_line, "end_line": end_line}
        )

    def list(self, path_prefix: str = "") -> dict[str, Any]:
        return self._forward("kb_list", {"path_prefix": path_prefix})

    def guidelines(self) -> dict[str, Any]:
        return self._forward("kb_guidelines", {})

    def edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        reason: str,
        client: str | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        args = {
            "path": path,
            "old_text": old_text,
            "new_text": new_text,
            "reason": reason,
            "client": client,
            "expected_sha256": expected_sha256,
        }
        return self._forward("kb_edit", args)

    def create(
        self, path: str, content: str, reason: str, client: str | None = None
    ) -> dict[str, Any]:
        args = {"path": path, "content": content, "reason": reason, "client": client}
        return self._forward("kb_create", args)

    def note(
        self,
        title: str,
        content: str,
        suggested_target: str | None = None,
        client: str | None = None,
    ) -> dict[str, Any]:
        args = {
            "title": title,
            "content": content,
            "suggested_target": suggested_target,
            "client": client,
        }
        return self._forward("kb_note", args)

    def delete(self, path: str, reason: str, client: str | None = None) -> dict[str, Any]:
        return self._forward("kb_delete", {"path": path, "reason": reason, "client": client})


def build_front(cfg: MachineConfig, *, connect_timeout_s: float = 1.0) -> FastMCP:
    return build_mcp(Forwarder(cfg, connect_timeout_s))
