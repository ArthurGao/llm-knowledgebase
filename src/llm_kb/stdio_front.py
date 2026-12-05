"""`llm-kb mcp --stdio`: what Claude Code, Codex and Claude Desktop start (design §5). It holds no
index: each call goes to `serve` on 127.0.0.1, and when `serve` is down the same tools answer from
the files, so a client never loses the knowledge base."""

import os
import sys
import threading
from collections.abc import Callable
from typing import Any

import anyio
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from llm_kb.auth import local_url, verified_token
from llm_kb.config import MachineConfig
from llm_kb.errors import ServeUnavailable
from llm_kb.mcp_tools import build_mcp
from llm_kb.service import KbService

CALL_TIMEOUT_S = 60  # a search re-embeds nothing, but serve may be busy indexing


async def call_serve(
    cfg: MachineConfig, tool: str, args: dict[str, Any], *, timeout_s: float = 1.0
) -> dict[str, Any]:
    """One tool call on `serve`. A refusal from serve is a ToolError; any failure to reach it or
    get an answer is ServeUnavailable."""
    try:
        token = await anyio.to_thread.run_sync(lambda: verified_token(cfg, timeout_s=timeout_s))
        async with Client(
            local_url(cfg) + "/mcp", auth=token, timeout=CALL_TIMEOUT_S, init_timeout=timeout_s
        ) as client:
            result = await client.call_tool(tool, args)
    except ToolError:
        raise
    except Exception as exc:
        raise ServeUnavailable(f"{local_url(cfg)}: {exc}") from exc
    data: dict[str, Any] = result.data
    return data


class Forwarder:
    """The four tools, answered by `serve` when it is up and by the files when it is not."""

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

    def _forward(
        self, tool: str, args: dict[str, Any], fallback: Callable[[KbService], dict[str, Any]]
    ) -> dict[str, Any]:
        try:
            return anyio.run(lambda: call_serve(self.cfg, tool, args, timeout_s=self.timeout_s))
        except ServeUnavailable as exc:
            print(f"llm-kb: serve unavailable, answering from the files ({exc})", file=sys.stderr)
            return fallback(self._files_only())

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
        return self._forward("kb_search", args, lambda f: f.search(query, project, scope, k, cwd))

    def read(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> dict[str, Any]:
        args = {"path": path, "start_line": start_line, "end_line": end_line}
        return self._forward("kb_read", args, lambda f: f.read(path, start_line, end_line))

    def list(self, path_prefix: str = "") -> dict[str, Any]:
        args = {"path_prefix": path_prefix}
        return self._forward("kb_list", args, lambda f: f.list(path_prefix))

    def guidelines(self) -> dict[str, Any]:
        return self._forward("kb_guidelines", {}, lambda f: f.guidelines())


def build_front(cfg: MachineConfig, *, connect_timeout_s: float = 1.0) -> FastMCP:
    return build_mcp(Forwarder(cfg, connect_timeout_s))
