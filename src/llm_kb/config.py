"""The two configuration files (design §6): `.llm-kb.toml` describes a KB and is committed in it;
`~/.config/llm-kb/config.toml` describes one machine's deployment."""

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from llm_kb.errors import ConfigError

KB_CONFIG_NAME = ".llm-kb.toml"
DEFAULT_MACHINE_CONFIG = Path("~/.config/llm-kb/config.toml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScopeRule(_Strict):
    pattern: str
    scope: str


class RemotePolicy(_Strict):
    read_deny: list[str] = []
    write_deny: list[str] = []
    writes: bool = True


class WritePolicy(_Strict):
    guidelines: str | None = None
    inbox: str | None = None
    max_bytes: int = 20000


class KbConfig(_Strict):
    version: Literal[1] = 1
    include: list[str] = ["**/*.md"]
    exclude: list[str] = []
    scopes: list[ScopeRule] = []
    remote: RemotePolicy = RemotePolicy()
    write: WritePolicy = WritePolicy()


class LocalSettings(_Strict):
    mode: Literal["search", "files"] = "search"
    port: int = 8770


class OAuthSettings(_Strict):
    provider: str = "github"
    client_id: str | None = None  # the GitHub OAuth app's; not a secret
    client_secret_env: str = "LLM_KB_OAUTH_CLIENT_SECRET"
    jwt_signing_key_env: str = "LLM_KB_JWT_KEY"
    allowed_github_ids: list[int] = []  # numeric ids: a login can be renamed and re-taken


class RemoteSettings(_Strict):
    enabled: bool = False
    port: int = 8771
    public_url: str | None = None
    auth: Literal["bearer", "oauth"] = "bearer"
    bearer_token_env: str = "LLM_KB_BEARER"  # unset: remote.token beside the index
    tunnel: list[str] = []  # the command a launchd agent keeps running, e.g. ngrok http …
    oauth: OAuthSettings = OAuthSettings()


class SearchSettings(_Strict):
    backend: Literal["hybrid", "bm25", "grep"] = "hybrid"
    default_k: int = 5
    snippet_chars: int = 300


class EmbeddingSettings(_Strict):
    provider: str = "ollama"
    model: str = "bge-m3:567m"
    base_url: str | None = None
    dimensions: int = 1024  # always set: lite-rag probes the embedder for it otherwise (§7.4)
    timeout_s: float = 10.0
    # Sizes chunks in the model's tokens. None = lite-rag's profile for the model (downloads the
    # tokenizer once from Hugging Face); "" = estimate from characters, no network.
    tokenizer: str | None = None


class ProjectSettings(_Strict):
    """A project's repositories on this machine: a client working inside one gets that project's
    hits ranked first (design §8)."""

    name: str
    paths: list[Path]
    search_scope: Literal["all", "own"] = "all"

    @field_validator("paths")
    @classmethod
    def _absolute(cls, paths: list[Path]) -> list[Path]:
        return [p.expanduser().resolve() for p in paths]


class HookSettings(_Strict):
    """The optional auto-retrieval hook (§12, K7): off unless the owner turns it on."""

    enabled: bool = False
    threshold: float = 0.63  # vector similarity; measured 2026-12-06 (design §12)
    k: int = 3


class MachineConfig(_Strict):
    kb_root: Path
    index_dir: Path
    projects: list[ProjectSettings] = []
    local: LocalSettings = LocalSettings()
    remote: RemoteSettings = RemoteSettings()
    search: SearchSettings = SearchSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    hook: HookSettings = HookSettings()


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not valid TOML: {exc}") from exc


def _validate[M: BaseModel](model: type[M], path: Path) -> M:
    try:
        return model.model_validate(_read_toml(path))
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_kb_config(kb_root: Path) -> KbConfig:
    """The KB's own rules; a KB without `.llm-kb.toml` gets the defaults."""
    path = kb_root / KB_CONFIG_NAME
    if not path.exists():
        return KbConfig()
    return _validate(KbConfig, path)


def machine_config_path(path: Path | None = None) -> Path:
    """`path`, else `$LLM_KB_CONFIG`, else the default location."""
    if path is None:
        path = Path(os.environ.get("LLM_KB_CONFIG") or DEFAULT_MACHINE_CONFIG)
    return path.expanduser()


def load_machine_config(path: Path | None = None) -> MachineConfig:
    """This machine's deployment: `path`, else `$LLM_KB_CONFIG`, else the default location."""
    path = machine_config_path(path)
    if not path.exists():
        raise ConfigError(f"{path}: machine config not found")
    cfg = _validate(MachineConfig, path)
    kb_root = cfg.kb_root.expanduser().resolve()
    index_dir = cfg.index_dir.expanduser().resolve()
    if not kb_root.is_dir():
        raise ConfigError(f"{path}: kb_root {kb_root} is not a directory")
    if index_dir == kb_root or index_dir.is_relative_to(kb_root):
        raise ConfigError(
            f"{path}: index_dir {index_dir} is inside kb_root {kb_root}; "
            "the index must live outside the KB (design §7.5)"
        )
    return cfg.model_copy(update={"kb_root": kb_root, "index_dir": index_dir})


def project_for_cwd(cfg: MachineConfig, cwd: Path) -> ProjectSettings | None:
    """The project whose repository contains `cwd`; the deepest repository path wins."""
    here = cwd.expanduser().resolve()
    best: tuple[int, ProjectSettings] | None = None
    for project in cfg.projects:
        for path in project.paths:
            if here.is_relative_to(path) and (best is None or len(path.parts) > best[0]):
                best = (len(path.parts), project)
    return best[1] if best else None
