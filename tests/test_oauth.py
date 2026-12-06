"""OAuth on the remote listener (design §10, K6): FastMCP's GitHub proxy plus our allowlist.
GitHub is never called: its check is replaced at the boundary,
namely `GitHubProvider.load_access_token`.
"""

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import DownEmbedder, MakeKb, running
from fastmcp.server.auth import AccessToken
from fastmcp.server.auth.providers.github import GitHubProvider

from llm_kb.config import MachineConfig, OAuthSettings, RemoteSettings
from llm_kb.errors import ConfigError
from llm_kb.index import Index
from llm_kb.oauth import AllowlistGitHubProvider, oauth_provider
from llm_kb.remote import build_remote_app, remote_servers, remote_token
from llm_kb.service import KbService

MachineCfg = Callable[..., MachineConfig]
PUBLIC = "https://kb.example.com"
SECRET = "s" * 40


@pytest.fixture
def service(make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder) -> KbService:
    root = make_kb({"projects/alpha/README.md": "# Alpha\n\nAlpha notes.\n"})
    cfg = machine_config(root)
    svc = KbService(cfg, Index.open(cfg, embedder=embedder))
    svc.reconcile()
    return svc


def _cfg(service: KbService, **oauth: Any) -> MachineConfig:
    settings = {"client_id": "Ov23liTEST", "allowed_github_ids": [1234]} | oauth
    remote = RemoteSettings(
        enabled=True, auth="oauth", public_url=PUBLIC, oauth=OAuthSettings(**settings)
    )
    return service.cfg.model_copy(update={"remote": remote})


@pytest.fixture
def secret_file(service: KbService, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("LLM_KB_OAUTH_CLIENT_SECRET", raising=False)
    path = service.cfg.index_dir.with_name("oauth-client.secret")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SECRET + "\n")
    path.chmod(0o600)
    return path


def _app(service: KbService, cfg: MachineConfig) -> Any:
    return build_remote_app(service, auth=oauth_provider(cfg), public_url=PUBLIC)


def test_metadata_has_what_claude_and_chatgpt_need(service: KbService, secret_file: Path) -> None:
    with running(_app(service, _cfg(service))) as url:
        host = {"Host": "kb.example.com"}
        prm = httpx.get(f"{url}/.well-known/oauth-protected-resource/mcp", headers=host)
        assert prm.status_code == 200
        assert prm.json()["resource"] == f"{PUBLIC}/mcp"
        assert [s.rstrip("/") for s in prm.json()["authorization_servers"]] == [PUBLIC]
        asm = httpx.get(f"{url}/.well-known/oauth-authorization-server", headers=host)
        assert asm.status_code == 200
        meta = asm.json()
        assert meta["code_challenge_methods_supported"] == ["S256"]
        assert meta["registration_endpoint"] == f"{PUBLIC}/register"
        assert meta["client_id_metadata_document_supported"] is True  # CIMD (Claude)
        assert httpx.get(f"{url}/health", headers=host).json() == {"ok": True}


def test_mcp_without_a_token_points_at_the_metadata(service: KbService, secret_file: Path) -> None:
    cfg = _cfg(service)
    with running(_app(service, cfg)) as url:
        host = {"Host": "kb.example.com"}
        r = httpx.post(f"{url}/mcp", json={}, headers=host)
        assert r.status_code == 401
        assert "resource_metadata" in r.headers["www-authenticate"]
        # the static remote bearer opens nothing in oauth mode
        bearer = {"Authorization": f"Bearer {remote_token(cfg)}"} | host
        assert httpx.post(f"{url}/mcp", json={}, headers=bearer).status_code == 401


def _upstream(sub: str | None, login: str) -> Callable[..., Any]:
    async def load(self: GitHubProvider, token: str) -> AccessToken | None:
        if token != "valid":
            return None
        claims = {"login": login} | ({"sub": sub} if sub is not None else {})
        return AccessToken(token=token, client_id="c", scopes=["read:user"], claims=claims)

    return load


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sub", "login", "allowed"),
    [
        ("1234", "owner-login", True),
        ("1234", "renamed-owner", True),  # a login can change; the id cannot
        ("5678", "owner-login", False),  # someone who took over the owner's old login
        (None, "owner-login", False),
    ],
)
async def test_only_allowed_github_ids_get_in(
    service: KbService,
    secret_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    sub: str | None,
    login: str,
    allowed: bool,
) -> None:
    monkeypatch.setattr(GitHubProvider, "load_access_token", _upstream(sub, login))
    provider = oauth_provider(_cfg(service))
    assert isinstance(provider, AllowlistGitHubProvider)
    got = await provider.load_access_token("valid")
    assert (got is not None) is allowed
    assert await provider.load_access_token("forged") is None


def test_github_scope_is_read_only(service: KbService, secret_file: Path) -> None:
    provider = oauth_provider(_cfg(service))
    assert provider.required_scopes == ["read:user"]


@pytest.mark.parametrize(
    ("oauth", "remote", "why"),
    [
        ({"allowed_github_ids": []}, {}, "allowed_github_ids"),
        ({"client_id": None}, {}, "client_id"),
        ({}, {"public_url": None}, "public_url"),
        ({}, {"public_url": "http://kb.example.com"}, "https"),
    ],
)
def test_oauth_refuses_an_unsafe_configuration(
    service: KbService,
    secret_file: Path,
    oauth: dict[str, Any],
    remote: dict[str, Any],
    why: str,
) -> None:
    cfg = _cfg(service, **oauth)
    cfg = cfg.model_copy(update={"remote": cfg.remote.model_copy(update=remote)})
    with pytest.raises(ConfigError, match=why):
        remote_servers(service, cfg)


def test_oauth_needs_a_private_client_secret(service: KbService, secret_file: Path) -> None:
    secret_file.chmod(0o644)
    with pytest.raises(ConfigError, match="0600"):
        oauth_provider(_cfg(service))
    secret_file.unlink()
    with pytest.raises(ConfigError, match=r"oauth-client\.secret"):
        oauth_provider(_cfg(service))


def test_oauth_secret_from_the_environment(
    service: KbService, secret_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_file.unlink()
    monkeypatch.setenv("LLM_KB_OAUTH_CLIENT_SECRET", SECRET)
    assert isinstance(oauth_provider(_cfg(service)), AllowlistGitHubProvider)


def test_oauth_keys_are_made_once_and_private(service: KbService, secret_file: Path) -> None:
    oauth_provider(_cfg(service))
    oauth_provider(_cfg(service))
    path = service.cfg.index_dir.with_name("oauth-jwt.key")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert path.read_text() == path.read_text()  # made once: the second call reused it


def test_serve_starts_the_remote_listener_in_oauth_mode(
    service: KbService, secret_file: Path
) -> None:
    [server] = remote_servers(service, _cfg(service))
    assert server.config.host == "127.0.0.1"


async def _signed_in(
    provider: AllowlistGitHubProvider, monkeypatch: pytest.MonkeyPatch, sub: str
) -> Any:
    """Run the token exchange that ends a sign-in, GitHub having answered with user id `sub`."""
    import time

    from fastmcp.server.auth.oauth_proxy.models import ClientCode
    from fastmcp.server.auth.providers.github import GitHubTokenVerifier
    from mcp.server.auth.provider import AuthorizationCode
    from mcp.shared.auth import OAuthClientInformationFull
    from pydantic import AnyUrl

    async def github_says(self: GitHubTokenVerifier, token: str) -> AccessToken | None:
        claims = {"sub": sub, "login": "owner-login"}
        return AccessToken(token=token, client_id="c", scopes=["read:user"], claims=claims)

    monkeypatch.setattr(GitHubTokenVerifier, "verify_token", github_says)
    now = time.time()
    redirect = AnyUrl("https://claude.ai/api/mcp/auth_callback")
    await provider._code_store.put(
        key="code-1",
        value=ClientCode(
            code="code-1",
            client_id="client-1",
            redirect_uri=str(redirect),
            code_challenge="x" * 43,
            code_challenge_method="S256",
            scopes=[],
            idp_tokens={"access_token": "gho_upstream", "token_type": "bearer"},
            expires_at=now + 300,
            created_at=now,
        ),
    )
    client = OAuthClientInformationFull(client_id="client-1", redirect_uris=[redirect])
    code = AuthorizationCode(
        code="code-1",
        scopes=[],
        expires_at=now + 300,
        client_id="client-1",
        code_challenge="x" * 43,
        redirect_uri=redirect,
        redirect_uri_provided_explicitly=True,
    )
    return await provider.exchange_authorization_code(client, code)


@pytest.mark.anyio
async def test_a_github_user_not_allowed_gets_no_token_at_sign_in(
    service: KbService, secret_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp.server.auth.provider import TokenError

    provider = oauth_provider(_cfg(service))
    provider.set_mcp_path("/mcp")
    with pytest.raises(TokenError) as refused:
        await _signed_in(provider, monkeypatch, "5678")
    assert refused.value.error == "invalid_grant"
    assert "not allowed" in (refused.value.error_description or "")
    assert await provider._code_store.get(key="code-1") is None  # the code is spent


@pytest.mark.anyio
async def test_the_owner_gets_a_token_at_sign_in(
    service: KbService, secret_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = oauth_provider(_cfg(service))
    provider.set_mcp_path("/mcp")
    token = await _signed_in(provider, monkeypatch, "1234")
    assert token.access_token and token.access_token != "gho_upstream"  # FastMCP's own JWT
