"""The only module that imports lite-rag (AGENTS.md rule 2): one kb on the embedded Chroma +
SQLite backend, with the settings the design fixes (Global Constraints of the K1 plan)."""

import contextlib
import fcntl
import os
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from lite_rag.config import (
    ChunkingConfig,
    EmbeddingConfig,
    LineageConfig,
    RerankConfig,
    Settings,
    StoreConfig,
)
from lite_rag.embedding import CachingEmbedder, Embedder, EmbeddingError, build_embedder
from lite_rag.engine import RagEngine, RagRuntime
from lite_rag.errors import KbNotFound, LiteRagError
from lite_rag.stores.factory import migrate_store, open_store
from lite_rag.text import terms
from lite_rag.types import Hit as Hit  # re-exported: callers never import lite-rag

from llm_kb.config import MachineConfig
from llm_kb.errors import IndexBusy, LlmKbError
from llm_kb.paths import DocMeta

NAMESPACE = "llm-kb"
KB = "kb"


def query_terms(text: str) -> list[str]:
    """Words as the bm25 index splits them (jieba for Chinese), for the grep fallback."""
    return terms(text)


class EmbedderDown(LlmKbError):
    """The embedding service did not answer; bm25 and grep still work (design §7.4)."""


class IndexUnavailable(LlmKbError):
    """The index could not be read or written (storage error, locked or damaged database)."""


def literag_settings(cfg: MachineConfig) -> Settings:
    e = cfg.embedding
    return Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        namespace=NAMESPACE,
        store=StoreConfig(backend="chroma", data_dir=cfg.index_dir / "lite_rag"),
        embedding=EmbeddingConfig(
            provider=e.provider,  # type: ignore[arg-type]  # validated by lite-rag
            model=e.model,
            base_url=e.base_url,
            dimensions=e.dimensions,
            timeout_s=e.timeout_s,
            max_retries=1,
            tokenizer=e.tokenizer,
        ),
        chunking=ChunkingConfig(strategy="markdown"),
        rerank=RerankConfig(enabled=False),
        lineage=LineageConfig(enabled=False),
    )


def _acquire(index_dir: Path) -> int:
    """An exclusive lock on the index for this process: two Chroma clients on one store can
    corrupt it, so a second llm-kb process gets IndexBusy instead of opening it. The lock file sits
    beside the index, so a snapshot import can swap the directory while holding it."""
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(index_dir.with_name(index_dir.name + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = os.pread(fd, 32, 0).decode(errors="replace").strip() or "unknown"
        os.close(fd)
        raise IndexBusy(f"{index_dir} is in use by another llm-kb process (pid {holder})") from None
    os.ftruncate(fd, 0)
    os.pwrite(fd, str(os.getpid()).encode(), 0)
    return fd


@contextlib.contextmanager
def index_lock(index_dir: Path) -> Iterator[None]:
    """Hold the index without opening it (snapshot export and import)."""
    fd = _acquire(index_dir)
    try:
        yield
    finally:
        os.close(fd)


class Index:
    def __init__(self, runtime: RagRuntime, lock_fd: int) -> None:
        self._runtime = runtime
        self._engine: RagEngine = runtime.engine(NAMESPACE)
        self._lock_fd = lock_fd
        self._closed = False
        # serve calls the index from tool threads, the watcher and reconcile at once; lite-rag's
        # store is not documented as thread-safe, so one call runs at a time.
        self._calls = threading.RLock()

    @classmethod
    def open(cls, cfg: MachineConfig, *, embedder: Embedder | None = None) -> "Index":
        with contextlib.ExitStack() as undo:  # on any failure: close what was opened, in reverse
            lock_fd = _acquire(cfg.index_dir)
            undo.callback(os.close, lock_fd)  # closing the descriptor releases the flock
            cfg.index_dir.mkdir(parents=True, exist_ok=True)
            settings = literag_settings(cfg)
            migrate_store(settings.store, None)  # idempotent: creates or upgrades the index
            store = open_store(settings.store, None, lineage=False)
            undo.callback(store.close)
            emb = embedder or build_embedder(settings.embedding, cache=store)
            index = cls(RagRuntime(settings, store, emb), lock_fd)
            undo.pop_all()
            return index

    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None:
        with self._calls:
            try:
                self._engine.upsert_text(KB, rel, title, text, metadata=asdict(meta), source=rel)
            except EmbeddingError as exc:
                raise EmbedderDown(str(exc)) from exc
            except (LiteRagError, sqlite3.Error) as exc:
                raise IndexUnavailable(str(exc) or type(exc).__name__) from exc

    def delete(self, rel: str) -> None:
        with self._calls:
            try:
                self._engine.delete(KB, rel)
            except (LiteRagError, sqlite3.Error) as exc:
                raise IndexUnavailable(str(exc) or type(exc).__name__) from exc

    def search(
        self,
        query: str,
        *,
        k: int,
        mode: Literal["hybrid", "bm25"],
        where: dict[str, Any] | None,
    ) -> list[Hit]:
        with self._calls:
            try:
                return self._engine.search(KB, query, top_k=k, mode=mode, rerank=False, where=where)
            except KbNotFound:
                return []  # nothing indexed yet
            except EmbeddingError as exc:
                raise EmbedderDown(str(exc)) from exc
            except (LiteRagError, sqlite3.Error) as exc:
                raise IndexUnavailable(str(exc) or type(exc).__name__) from exc

    def doc_ids(self) -> set[str]:
        """Every document lite-rag holds. lite-rag has no public listing: this is the one use of a
        private name (`_ref`), kept here and pinned by test_index_doc_ids_matches_upserts."""
        with self._calls:
            ref = self._engine._ref(KB)
            return {d.doc_id for d in self._runtime.store.documents(ref)}

    def embedder_reachable(self) -> bool:
        """Asks the embedding service itself: lite-rag's vector cache would answer a repeated
        probe without it. The probe touches no store, so it needs no lock."""
        emb = self._runtime.embedder
        probe = emb.inner if isinstance(emb, CachingEmbedder) else emb
        try:
            probe.embed_query("ping")
        except EmbeddingError:
            return False
        return True

    def close(self) -> None:
        with self._calls:
            if self._closed:
                return
            self._closed = True
            try:
                self._engine.close()
                self._runtime.close()
            finally:
                os.close(self._lock_fd)
