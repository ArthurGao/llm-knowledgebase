"""The remote listener (design §5, §10): what a tunnel points at, for Claude web, desktop and phone.
Every request but `/health` needs the remote bearer, or with `remote.auth = "oauth"` a token from
the OAuth sign-in (`llm_kb.oauth`; its metadata and sign-in routes are open, as OAuth needs); every
tool runs with the remote policy (no `read_deny` area is searched, listed or read; writes obey
`write_deny`). Which policy applies is decided by the listener a request arrived on, never by the
request."""

from typing import Any
from urllib.parse import urlparse

import uvicorn
from fastmcp.server.auth import AuthProvider
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from llm_kb.auth import bearer_ok, env_or_token
from llm_kb.config import MachineConfig
from llm_kb.errors import ConfigError
from llm_kb.mcp_tools import build_mcp
from llm_kb.oauth import oauth_provider
from llm_kb.service import KbService

MIN_TOKEN = 32


class RemoteTools:
    """The tools' view of the service from the remote listener."""

    def __init__(self, service: KbService) -> None:
        self.service = service

    def search(
        self,
        query: str,
        project: str | None = None,
        scope: str | None = None,
        k: int | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        # a hosted client's working directory is not on this machine: no project boost
        return self.service.search(query, project, scope, k, None, remote=True)

    def read(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> dict[str, Any]:
        return self.service.read(path, start_line, end_line, remote=True)

    def list(self, path_prefix: str = "") -> dict[str, Any]:
        return self.service.list(path_prefix, remote=True)

    def guidelines(self) -> dict[str, Any]:
        return self.service.guidelines(remote=True)

    def edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        reason: str,
        client: str | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        return self.service.edit(
            path, old_text, new_text, reason, client, expected_sha256, remote=True
        )

    def create(
        self, path: str, content: str, reason: str, client: str | None = None
    ) -> dict[str, Any]:
        return self.service.create(path, content, reason, client, remote=True)

    def note(
        self,
        title: str,
        content: str,
        suggested_target: str | None = None,
        client: str | None = None,
    ) -> dict[str, Any]:
        return self.service.note(title, content, suggested_target, client, remote=True)

    def delete(self, path: str, reason: str, client: str | None = None) -> dict[str, Any]:
        return self.service.delete(path, reason, client, remote=True)


class BearerGuard:
    """Refuses every request but `/health` without `Authorization: Bearer <token>` (compared in
    constant time)."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] != "/health":
            if not bearer_ok(scope, self.expected):
                response = JSONResponse({"error": "missing or wrong bearer token"}, 401)
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def build_remote_app(
    service: KbService,
    *,
    token: str | None = None,
    auth: AuthProvider | None = None,
    public_url: str | None = None,
) -> ASGIApp:
    """Exactly one of `token` (the static bearer) and `auth` (OAuth)."""
    if (token is None) == (auth is None):
        raise ValueError(
            "give the remote listener exactly one of a bearer token and an auth provider"
        )
    mcp = build_mcp(RemoteTools(service), auth=auth)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})  # liveness for the tunnel; nothing about the KB

    host = urlparse(public_url).hostname if public_url else None
    app = mcp.http_app(
        path="/mcp",
        host_origin_protection=True if host else None,
        allowed_hosts=[host] if host else None,
    )
    return app if token is None else BearerGuard(app, token)


def remote_token(cfg: MachineConfig) -> str:
    """The bearer from `remote.bearer_token_env`, else from `remote.token` beside the index (made
    on first use, mode 0600): a launchd agent then needs no secret in its plist."""
    name = cfg.remote.bearer_token_env
    token = env_or_token(cfg, name, "remote.token")
    if len(token) < MIN_TOKEN:
        raise ConfigError(
            f"the remote bearer (${name} or remote.token) must be at least {MIN_TOKEN} characters"
        )
    return token


def remote_servers(service: KbService, cfg: MachineConfig) -> list[uvicorn.Server]:
    """The remote listener's server when it is enabled (none otherwise). Refuses a configuration it
    cannot serve safely: the remote listener never runs without auth (§6.2)."""
    settings = cfg.remote
    if not settings.enabled:
        return []
    if settings.port == cfg.local.port:
        raise ConfigError("remote.port must differ from local.port")
    if settings.auth == "oauth":
        app = build_remote_app(service, auth=oauth_provider(cfg), public_url=settings.public_url)
    else:
        app = build_remote_app(service, token=remote_token(cfg), public_url=settings.public_url)
    config = uvicorn.Config(
        app, host="127.0.0.1", port=settings.port, log_level="info", timeout_graceful_shutdown=10
    )
    return [uvicorn.Server(config)]
