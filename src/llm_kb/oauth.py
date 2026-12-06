"""OAuth on the remote listener (design §10, K6), for clients that take no static header (ChatGPT)
and for a Claude connector that signs in. FastMCP's GitHub proxy does the protocol (DCR, CIMD, PKCE
S256, metadata, its own JWTs over the GitHub token, an encrypted store that culls what expired);
this module adds what is ours: only the GitHub accounts in `remote.oauth.allowed_github_ids` get
in (by numeric id: a login can be renamed and then taken by someone else), the GitHub grant is
read-only, and the secrets live in 0600 files beside the index (or environment
variables), never in a plist."""

import os
import stat
from typing import Any

from fastmcp.server.auth import AccessToken
from fastmcp.server.auth.providers.github import GitHubProvider
from mcp.server.auth.provider import AuthorizationCode, TokenError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from llm_kb.auth import env_or_token, read_token, token_path
from llm_kb.config import MachineConfig
from llm_kb.errors import ConfigError

CLIENT_SECRET_FILE = "oauth-client.secret"
GITHUB_SCOPES = ["read:user"]  # FastMCP's default, "user", may also write the profile
GITHUB_CHECK_CACHE_S = 300  # else every MCP request asks GitHub twice; revocation lags this much


class AllowlistGitHubProvider(GitHubProvider):
    """GitHub sign-in, and only the allowed account ids (`sub`, GitHub's user id). Someone else is
    refused when the sign-in ends, before any token is issued or stored; a token is checked again
    on every request."""

    def __init__(self, *, allowed_github_ids: list[int], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.allowed = {str(i) for i in allowed_github_ids}

    def _is_allowed(self, token: AccessToken | None) -> bool:
        sub = (token.claims or {}).get("sub") if isinstance(token, AccessToken) else None
        return isinstance(sub, str) and sub in self.allowed

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        code = await self._code_store.get(key=authorization_code.code)
        if code is not None:  # an unknown code: the proxy refuses it itself
            upstream = code.idp_tokens.get("access_token")
            who = await self._token_validator.verify_token(upstream) if upstream else None
            if not self._is_allowed(who):
                await self._code_store.delete(key=authorization_code.code)
                raise TokenError("invalid_grant", "this GitHub account is not allowed here")
        return await super().exchange_authorization_code(client, authorization_code)

    async def load_access_token(self, token: str) -> AccessToken | None:
        got = await super().load_access_token(token)
        return got if isinstance(got, AccessToken) and self._is_allowed(got) else None


def _client_secret(cfg: MachineConfig) -> str:
    env = cfg.remote.oauth.client_secret_env
    if from_env := os.environ.get(env, "").strip():
        return from_env
    path = token_path(cfg, CLIENT_SECRET_FILE)
    value = read_token(cfg, CLIENT_SECRET_FILE)
    if value is None:
        raise ConfigError(
            f"remote.auth = 'oauth' needs the GitHub OAuth app's client secret in ${env} or in "
            f"{path} (mode 0600)"
        )
    if stat.S_IMODE(os.stat(path).st_mode) & 0o077:
        raise ConfigError(f"{path} must be readable by its owner only (chmod 0600)")
    return value


def oauth_provider(cfg: MachineConfig) -> AllowlistGitHubProvider:
    """The auth provider for `remote.auth = 'oauth'`; refuses a configuration that would let anyone
    but the owner in or that cannot work."""
    remote = cfg.remote
    settings = remote.oauth
    if settings.provider != "github":
        raise ConfigError(f"remote.oauth.provider = {settings.provider!r}: only github is built")
    if not settings.allowed_github_ids:
        raise ConfigError(
            "remote.oauth.allowed_github_ids is empty: every GitHub account could sign in "
            "(an id: gh api user --jq .id)"
        )
    if not remote.public_url or not remote.public_url.startswith("https://"):
        raise ConfigError(
            "remote.auth = 'oauth' needs remote.public_url, the tunnel's https:// URL (sign-in "
            "codes and tokens pass through it)"
        )
    if not settings.client_id:
        raise ConfigError("remote.oauth.client_id is not set: the GitHub OAuth app's client id")
    return AllowlistGitHubProvider(
        allowed_github_ids=settings.allowed_github_ids,
        client_id=settings.client_id,
        client_secret=_client_secret(cfg),
        base_url=remote.public_url.rstrip("/"),
        required_scopes=GITHUB_SCOPES,
        cache_ttl_seconds=GITHUB_CHECK_CACHE_S,
        jwt_signing_key=env_or_token(cfg, settings.jwt_signing_key_env, "oauth-jwt.key"),
    )
