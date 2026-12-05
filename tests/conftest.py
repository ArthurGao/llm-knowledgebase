import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from lite_rag.embedding import EmbeddingError
from lite_rag.testing import FakeEmbedder

from llm_kb.config import EmbeddingSettings, MachineConfig, SearchSettings

MakeKb = Callable[..., Path]


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def make_kb(tmp_path: Path) -> MakeKb:
    """A KB folder with `files` (text or bytes); a committed git repo unless `git=False`."""

    def _make(
        files: dict[str, str | bytes], *, use_git: bool = True, kb_toml: str | None = None
    ) -> Path:
        root = tmp_path / "kb"
        root.mkdir()
        if kb_toml is not None:
            (root / ".llm-kb.toml").write_text(kb_toml)
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf-8")
        if use_git:
            git(root, "init", "-q", "-b", "main")
            git(root, "config", "user.email", "test@example.invalid")
            git(root, "config", "user.name", "test")
            git(root, "add", "-A")
            git(root, "commit", "-q", "-m", "init")
        return root

    return _make


class DownEmbedder(FakeEmbedder):
    """FakeEmbedder that fails like an unreachable embedding service while `down` is set."""

    def __init__(self) -> None:
        super().__init__(dim=1024, model="bge-m3:567m")
        self.down = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.down:
            raise EmbeddingError("down")
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self.down:
            raise EmbeddingError("down")
        return super().embed_query(text)


@pytest.fixture
def embedder() -> DownEmbedder:
    return DownEmbedder()


@pytest.fixture
def machine_config(tmp_path: Path) -> Callable[[Path], MachineConfig]:
    """A machine config for `kb_root` with the index in tmp and no network (estimated tokens)."""

    def _cfg(kb_root: Path, **search: Any) -> MachineConfig:
        return MachineConfig(
            kb_root=kb_root.resolve(),
            index_dir=(tmp_path / "index").resolve(),
            search=SearchSettings(**search),
            embedding=EmbeddingSettings(tokenizer=""),
        )

    return _cfg
