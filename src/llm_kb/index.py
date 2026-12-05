"""The only module that imports lite-rag (AGENTS.md rule 2): one kb on the embedded Chroma +
SQLite backend, with the settings the design fixes (Global Constraints of the K1 plan)."""

import sqlite3
from dataclasses import asdict
from typing import Any, Literal

from lite_rag.config import (
    ChunkingConfig,
    EmbeddingConfig,
    LineageConfig,
    RerankConfig,
    Settings,
    StoreConfig,
)
from lite_rag.embedding import Embedder, EmbeddingError, build_embedder
from lite_rag.engine import RagEngine, RagRuntime
from lite_rag.errors import KbNotFound, LiteRagError
from lite_rag.stores.factory import migrate_store, open_store
from lite_rag.text import terms
from lite_rag.types import Hit as Hit  # re-exported: callers never import lite-rag

from llm_kb.config import MachineConfig
from llm_kb.errors import LlmKbError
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


class Index:
    def __init__(self, runtime: RagRuntime) -> None:
        self._runtime = runtime
        self._engine: RagEngine = runtime.engine(NAMESPACE)

    @classmethod
    def open(cls, cfg: MachineConfig, *, embedder: Embedder | None = None) -> "Index":
        settings = literag_settings(cfg)
        migrate_store(settings.store, None)  # idempotent: creates or upgrades the index
        store = open_store(settings.store, None, lineage=False)
        try:
            emb = embedder or build_embedder(settings.embedding, cache=store)
            return cls(RagRuntime(settings, store, emb))
        except BaseException:
            store.close()
            raise

    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None:
        try:
            self._engine.upsert_text(KB, rel, title, text, metadata=asdict(meta), source=rel)
        except EmbeddingError as exc:
            raise EmbedderDown(str(exc)) from exc
        except (LiteRagError, sqlite3.Error) as exc:
            raise IndexUnavailable(str(exc) or type(exc).__name__) from exc

    def delete(self, rel: str) -> None:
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
        ref = self._engine._ref(KB)
        return {d.doc_id for d in self._runtime.store.documents(ref)}

    def embedder_reachable(self) -> bool:
        try:
            self._runtime.embedder.embed_query("ping")
        except EmbeddingError:
            return False
        return True

    def close(self) -> None:
        self._engine.close()
        self._runtime.close()
