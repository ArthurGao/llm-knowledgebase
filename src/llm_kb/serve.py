"""`llm-kb serve`: the one process that holds the index (design §5), listening on loopback only."""

import json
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

from llm_kb.config import MachineConfig
from llm_kb.errors import IndexBusy
from llm_kb.index import Index
from llm_kb.mcp_tools import build_mcp
from llm_kb.service import KbService
from llm_kb.watch import watch_kb

RECONCILE_S = 300
LOOPBACK_NAMES = {"127.0.0.1", "localhost"}


def local_url(cfg: MachineConfig) -> str:
    return f"http://127.0.0.1:{cfg.local.port}"


class LoopbackOnly:
    """Refuses any request a browser could send (it carries `Origin`) and any Host other than the
    loopback names: a web page cannot reach the KB through DNS rebinding or a cross-site POST."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
            host = headers.get("host", "")
            name = host.rsplit(":", 1)[0]  # "[::1]:8770" gives "[::1]": refused
            reason = None
            if "origin" in headers:
                reason = "requests from a browser are refused"
            elif name not in LOOPBACK_NAMES:
                reason = f"host {host!r} is refused: use 127.0.0.1 or localhost"
            if reason is not None:
                body = json.dumps({"error": reason}).encode()
                await send(
                    {
                        "type": "http.response.start",
                        "status": 403,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def build_app(service: KbService) -> LoopbackOnly:
    mcp = build_mcp(service)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        # status reads files and asks the embedder: in a worker thread, never on the event loop
        status = await anyio.to_thread.run_sync(service.status)
        return JSONResponse(
            {"ok": True, "pending": len(status["pending"]), "embedder": status["embedder"]}
        )

    @mcp.custom_route("/status", methods=["GET"])
    async def status(request: Request) -> JSONResponse:
        verify = request.query_params.get("verify") == "1"
        return JSONResponse(await anyio.to_thread.run_sync(lambda: service.status(verify=verify)))

    app: Starlette = mcp.http_app(path="/mcp", host_origin_protection=True)
    return LoopbackOnly(app)


def fetch_status(url: str, *, verify: bool = False, timeout_s: float = 60) -> dict[str, Any] | None:
    """A running serve's `/status`, or None when nothing answers there."""
    try:
        resp = httpx.get(
            f"{url}/status", params={"verify": "1"} if verify else {}, timeout=timeout_s
        )
    except httpx.TransportError:
        return None
    if resp.status_code != 200:
        return None
    info: dict[str, Any] = resp.json()
    return info


def uvicorn_config(app: ASGIApp, cfg: MachineConfig) -> uvicorn.Config:
    return uvicorn.Config(app, host="127.0.0.1", port=cfg.local.port, log_level="info")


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


def run_serve(cfg: MachineConfig) -> int:
    try:
        index = Index.open(cfg)
    except IndexBusy as exc:
        print(f"llm-kb serve: {exc}", file=sys.stderr)
        return 2
    service = KbService(cfg, index)
    stop_workers = start_workers(service)
    try:
        uvicorn.Server(uvicorn_config(build_app(service), cfg)).run()
    finally:
        stop_workers()
        service.close()
    return 0
