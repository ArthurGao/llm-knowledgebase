"""`llm-kb serve`: the one process that holds the index (design §5), listening on loopback only."""

import sys
import threading
from collections.abc import Callable
from typing import Any

import anyio
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from llm_kb.auth import NONCE, bearer_ok, ensure_token, local_url, proof, verified_token
from llm_kb.config import MachineConfig
from llm_kb.errors import ConfigError, IndexBusy, LlmKbError, ServeUnavailable
from llm_kb.index import Index
from llm_kb.mcp_tools import build_mcp
from llm_kb.remote import remote_servers
from llm_kb.service import KbService
from llm_kb.watch import watch_kb

RECONCILE_S = 300
LOOPBACK_NAMES = {"127.0.0.1", "localhost"}


OPEN_PATHS = {"/health", "/auth"}  # no secret in either answer


class Guard:
    """Refuses any request a browser could send (it carries `Origin`) and any Host other than the
    loopback names, so a web page cannot reach the KB through DNS rebinding or a cross-site POST;
    and, outside OPEN_PATHS, any request without the token (other local users)."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = {k.decode("latin-1"): v for k, v in scope["headers"]}
            host = headers.get("host", b"").decode("latin-1")
            name = host.rsplit(":", 1)[0]  # "[::1]:8770" gives "[::1]": refused
            if "origin" in headers:
                reason, status = "requests from a browser are refused", 403
            elif name not in LOOPBACK_NAMES:
                reason, status = f"host {host!r} is refused: use 127.0.0.1", 403
            elif scope["path"] not in OPEN_PATHS and not bearer_ok(scope, self.expected):
                reason, status = "missing or wrong token (see serve.token)", 401
            else:
                return await self.app(scope, receive, send)
            return await JSONResponse({"error": reason}, status_code=status)(scope, receive, send)
        await self.app(scope, receive, send)


def build_app(service: KbService, *, token: str) -> Guard:
    mcp = build_mcp(service)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        # status reads files and asks the embedder: in a worker thread, never on the event loop
        status = await anyio.to_thread.run_sync(service.status)
        return JSONResponse(
            {"ok": True, "pending": len(status["pending"]), "embedder": status["embedder"]}
        )

    @mcp.custom_route("/auth", methods=["GET"])
    async def auth(request: Request) -> JSONResponse:
        """Proves to a client that this listener holds the token, before it sends the token."""
        nonce = request.query_params.get("nonce", "")
        if not NONCE.fullmatch(nonce):
            return JSONResponse({"error": "nonce: 32-128 hex characters"}, status_code=400)
        return JSONResponse({"proof": proof(token, nonce)})

    @mcp.custom_route("/search", methods=["POST"])
    async def search(request: Request) -> JSONResponse:
        """`kb_search` without an MCP session, for the per-prompt hook (`llm_kb.hook`, §12)."""
        try:
            body = await request.json()
            args = {k: body[k] for k in ("query", "k", "cwd") if k in body}
            result = await anyio.to_thread.run_sync(lambda: service.search(**args))
        except (ValueError, TypeError, LlmKbError) as exc:
            return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=400)
        return JSONResponse(result)

    @mcp.custom_route("/status", methods=["GET"])
    async def status(request: Request) -> JSONResponse:
        verify = request.query_params.get("verify") == "1"
        return JSONResponse(await anyio.to_thread.run_sync(lambda: service.status(verify=verify)))

    app: Starlette = mcp.http_app(path="/mcp", host_origin_protection=True)
    return Guard(app, token)


def fetch_status(
    cfg: MachineConfig, *, verify: bool = False, timeout_s: float = 60
) -> dict[str, Any] | None:
    """A running serve's `/status`, or None when nothing (trustworthy) answers there."""
    url = local_url(cfg)
    try:
        token = verified_token(cfg, timeout_s=min(timeout_s, 5))
        resp = httpx.get(
            f"{url}/status",
            params={"verify": "1"} if verify else {},
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout_s,
        )
    except (ServeUnavailable, httpx.TransportError):
        return None
    if resp.status_code != 200:
        return None
    info: dict[str, Any] = resp.json()
    return info


def uvicorn_config(app: ASGIApp, cfg: MachineConfig) -> uvicorn.Config:
    return uvicorn.Config(
        app, host="127.0.0.1", port=cfg.local.port, log_level="info", timeout_graceful_shutdown=10
    )


def _reconcile_loop(service: KbService, stop: threading.Event) -> None:
    """At start, then every RECONCILE_S: catches changes the watcher missed (design §7.3)."""
    while True:
        try:
            report = service.reconcile(stop)
            print(f"reconcile: {report}", file=sys.stderr)
        except Exception as exc:  # the loop must outlive any one failure, or the index goes stale
            print(f"reconcile failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if stop.wait(RECONCILE_S):
            return


def start_workers(service: KbService) -> Callable[[], None]:
    """The reconcile loop and the watcher, each in a daemon thread; returns the function that stops
    both."""
    stop = threading.Event()
    threads = [
        threading.Thread(
            target=_reconcile_loop, args=(service, stop), name="reconcile", daemon=True
        ),
        threading.Thread(
            target=watch_kb, args=(service,), kwargs={"stop": stop}, name="watch", daemon=True
        ),
    ]
    for t in threads:
        t.start()

    def stopper() -> None:
        stop.set()
        for t in threads:
            t.join(30)

    return stopper


async def _serve_all(servers: list[uvicorn.Server]) -> None:
    """Every listener in one event loop: when one stops (a signal, a failed bind), all stop."""

    async def one(server: uvicorn.Server) -> None:
        await server.serve()  # each drains within its timeout_graceful_shutdown
        for other in servers:
            other.should_exit = True

    async with anyio.create_task_group() as tg:
        for server in servers:
            tg.start_soon(one, server)


def run_serve(cfg: MachineConfig) -> int:
    try:
        index = Index.open(cfg)
    except IndexBusy as exc:
        print(f"llm-kb serve: {exc}", file=sys.stderr)
        return 2
    service = KbService(cfg, index)
    try:
        token = ensure_token(cfg)
        servers = [uvicorn.Server(uvicorn_config(build_app(service, token=token), cfg))]
        servers += remote_servers(service, cfg)  # refuses an unsafe remote configuration
    except ConfigError as exc:
        service.close()
        print(f"llm-kb serve: {exc}", file=sys.stderr)
        return 2
    stop_workers = start_workers(service)
    try:
        anyio.run(_serve_all, servers)
    finally:
        stop_workers()
        service.close()
    return 0
