import contextlib
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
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


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@contextlib.contextmanager
def running(app: Any) -> Iterator[str]:
    """Serve an ASGI app with uvicorn on an ephemeral loopback port; yields its base URL."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("test server did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture
def unused_tcp_port() -> int:
    """A loopback port nothing listens on (bound, read, then released)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
    return port


def wait_until(predicate: Callable[[], bool], timeout: float = 5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()
