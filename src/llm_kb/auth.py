"""The local listener's secret (design §5): any local user can reach 127.0.0.1, so `serve` answers
only clients holding a token from a file only the owner can read, and a client sends that token only
to a listener that first proves it holds it (another process on the port gets nothing)."""

import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path

import httpx
from starlette.types import Scope

from llm_kb.config import MachineConfig
from llm_kb.errors import ServeUnavailable

NONCE = re.compile(r"[0-9a-f]{32,128}")


def token_path(cfg: MachineConfig, name: str = "serve.token") -> Path:
    """Beside the index and its lock, outside the KB."""
    return cfg.index_dir.with_name(name)


def read_token(cfg: MachineConfig, name: str = "serve.token") -> str | None:
    try:
        return token_path(cfg, name).read_text(encoding="ascii").strip() or None
    except FileNotFoundError:
        return None


def env_or_token(cfg: MachineConfig, env: str, name: str) -> str:
    """`$env` when set, else the token file `name` (made on first use): a launchd agent then needs
    no secret in its plist."""
    return os.environ.get(env, "").strip() or ensure_token(cfg, name)


def ensure_token(cfg: MachineConfig, name: str = "serve.token") -> str:
    """The token in `name`, created on first use (mode 0600, never rewritten). Written to a private
    temp file and linked into place, so a reader never sees a half-written token."""
    path = token_path(cfg, name)
    if (existing := read_token(cfg, name)) is not None:
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(32)
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")  # unique per call
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(token)
    try:
        os.link(tmp, path)  # fails if another process won the race: use its token
    except FileExistsError:
        token = read_token(cfg, name) or token
    finally:
        tmp.unlink()
    return token


def bearer_ok(scope: Scope, expected: bytes) -> bool:
    """`Authorization` equals `expected` (b"Bearer <token>"), compared in constant time."""
    given = dict(scope["headers"]).get(b"authorization", b"")
    return hmac.compare_digest(given, expected)


def proof(token: str, nonce: str) -> str:
    return hmac.new(token.encode(), nonce.encode(), hashlib.sha256).hexdigest()


def local_url(cfg: MachineConfig) -> str:
    return f"http://127.0.0.1:{cfg.local.port}"


def verified_token(cfg: MachineConfig, *, timeout_s: float) -> str:
    """The token, once the listener on the local port has proved it holds it; else
    ServeUnavailable."""
    url = local_url(cfg)
    token = read_token(cfg)
    if token is None:
        raise ServeUnavailable(f"no token at {token_path(cfg)} (serve has not started yet)")
    nonce = secrets.token_hex(16)
    try:
        resp = httpx.get(f"{url}/auth", params={"nonce": nonce}, timeout=timeout_s)
        answer = resp.json().get("proof") if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        raise ServeUnavailable(f"{url}: {exc}") from exc
    if not isinstance(answer, str) or not hmac.compare_digest(answer, proof(token, nonce)):
        raise ServeUnavailable(f"{url} did not prove it is this machine's llm-kb serve")
    return token
