"""One knowledge base behind the tools (design §8): search, read, list, guidelines and status, over
an index (`serve`) or over the files alone (the stdio front when `serve` is down)."""

import threading
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from llm_kb.config import MachineConfig, load_kb_config, project_for_cwd
from llm_kb.enumerate import is_kb_file, list_kb_files
from llm_kb.errors import PathRefused
from llm_kb.hits import heading
from llm_kb.index import Hit, Index, IndexUnavailable
from llm_kb.paths import DocMeta, classify
from llm_kb.read import read_lines
from llm_kb.search import Searcher
from llm_kb.state import StateDB
from llm_kb.sync import Syncer, SyncReport
from llm_kb.write import Writer

FILES_ONLY_NOTE = "llm-kb serve is not running: plain-text search over the files"
NO_GUIDE = "This knowledge base has no writing guide."
MAX_LIST = 500


def journal_path(cfg: MachineConfig) -> Path:
    """The write journal (§9), beside the index: outside the KB, never committed."""
    return cfg.index_dir.with_name("writes.log")


def trash_path(cfg: MachineConfig) -> Path:
    """Where kb_delete keeps each deleted note, beside the journal (never in the KB)."""
    return cfg.index_dir.with_name("trash")


class _NoIndex:
    """Stands in for the index when there is none: the grep backend never calls it."""

    def search(
        self, query: str, *, k: int, mode: Literal["hybrid", "bm25"], where: dict[str, Any] | None
    ) -> list[Hit]:
        raise IndexUnavailable("no index in files-only mode")

    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None:
        raise IndexUnavailable("no index in files-only mode")

    def delete(self, rel: str) -> None:
        raise IndexUnavailable("no index in files-only mode")


class KbService:
    def __init__(self, cfg: MachineConfig, index: Index | None) -> None:
        self.cfg = cfg
        self.root = cfg.kb_root
        self.kb_cfg = load_kb_config(self.root)
        self.index = index
        if index is None:  # nothing written to the index directory
            self.state = StateDB(Path(":memory:"))
            search_cfg = cfg.model_copy(
                update={"search": cfg.search.model_copy(update={"backend": "grep"})}
            )
            backend: Index | _NoIndex = _NoIndex()
        else:
            self.state = StateDB(cfg.index_dir / "state.sqlite")
            search_cfg = cfg
            backend = index
        self.syncer = Syncer(self.root, self.kb_cfg, self.state, backend)
        self._backend = backend
        self.searcher = Searcher(self.root, self.kb_cfg, search_cfg, self.state, backend)
        self.writer = Writer(
            self.root,
            lambda: self.kb_cfg,
            journal_path(cfg),
            trash_path(cfg),
            self.syncer.lock,
            self._after_write,
        )

    def searcher_for(self, backend: Literal["hybrid", "bm25", "grep"]) -> Searcher:
        """A searcher over this KB with another backend (the evaluation compares them)."""
        cfg = self.cfg.model_copy(
            update={"search": self.cfg.search.model_copy(update={"backend": backend})}
        )
        return Searcher(self.root, self.kb_cfg, cfg, self.state, self._backend)

    def search(
        self,
        query: str,
        project: str | None = None,
        scope: str | None = None,
        k: int | None = None,
        cwd: str | None = None,
        *,
        remote: bool = False,
    ) -> dict[str, Any]:
        boost = project_for_cwd(self.cfg, Path(cwd)) if cwd else None
        result = self.searcher.search(
            query, k=k, project=project, scope=scope, remote=remote, boost=boost
        )
        out = asdict(result)
        if self.index is None:
            out["note"] = FILES_ONLY_NOTE
        return out

    def read(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        *,
        remote: bool = False,
    ) -> dict[str, Any]:
        with self.syncer.lock(path):  # a write in progress on this path finishes first
            result = read_lines(self.root, self.kb_cfg, path, start_line, end_line, remote=remote)
            return asdict(result)

    def _after_write(self, rel: str) -> None:
        """Searchable at once. Without an index (the stdio front's files mode) nothing is synced:
        serve's watcher picks the write up when it runs."""
        if self.index is not None:
            self.sync_changed([rel])

    def edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        reason: str,
        client: str | None = None,
        expected_sha256: str | None = None,
        *,
        remote: bool = False,
    ) -> dict[str, Any]:
        return asdict(
            self.writer.edit(
                path,
                old_text,
                new_text,
                reason,
                client=client,
                expected_sha256=expected_sha256,
                remote=remote,
            )
        )

    def create(
        self,
        path: str,
        content: str,
        reason: str,
        client: str | None = None,
        *,
        remote: bool = False,
    ) -> dict[str, Any]:
        return asdict(self.writer.create(path, content, reason, client=client, remote=remote))

    def note(
        self,
        title: str,
        content: str,
        suggested_target: str | None = None,
        client: str | None = None,
        *,
        remote: bool = False,
    ) -> dict[str, Any]:
        return asdict(
            self.writer.note(
                title, content, suggested_target=suggested_target, client=client, remote=remote
            )
        )

    def delete(
        self, path: str, reason: str, client: str | None = None, *, remote: bool = False
    ) -> dict[str, Any]:
        return asdict(self.writer.delete(path, reason, client=client, remote=remote))

    def list(self, path_prefix: str = "", *, remote: bool = False) -> dict[str, Any]:
        paths = [
            p
            for p in list_kb_files(self.root, self.kb_cfg)
            if p.startswith(path_prefix) and (not remote or classify(p, self.kb_cfg).remote_visible)
        ]
        files = []
        for rel in paths[:MAX_LIST]:
            try:
                lines = (self.root / rel).read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                lines = []
            outline = [h[1] for h in map(heading, lines) if h is not None and h[0] == 2]
            files.append({"path": rel, "headings": outline})
        return {"files": files, "truncated": len(paths) > MAX_LIST}

    def guidelines(self, *, remote: bool = False) -> dict[str, Any]:
        rel = self.kb_cfg.write.guidelines
        if not rel or not (self.root / rel).is_file():
            return {"path": None, "text": NO_GUIDE}
        if not is_kb_file(self.root, self.kb_cfg, rel):
            raise PathRefused(f"{rel}: the writing guide is not a file of this knowledge base")
        if remote and not classify(rel, self.kb_cfg).remote_visible:
            raise PathRefused(f"{rel}: not readable remotely")
        return {"path": rel, "text": (self.root / rel).read_text(encoding="utf-8")}

    def status(self, verify: bool = False) -> dict[str, Any]:
        pending = self.state.pending()
        out: dict[str, Any] = {
            "kb_root": str(self.root),
            "index_dir": str(self.cfg.index_dir),
            "indexed": self.state.indexed_count(),
            "pending": [{"path": s.path, "error": s.error} for s in pending],
            "embedder": "none"
            if self.index is None
            else ("reachable" if self.index.embedder_reachable() else "unreachable"),
        }
        if verify and self.index is not None:
            report = self.syncer.verify(self.index.doc_ids())
            out["verify"] = asdict(report) | {"ok": report.ok}
        return out

    def reconcile(self, stop: threading.Event | None = None) -> SyncReport:
        return SyncReport() if self.index is None else self.syncer.reconcile(stop)

    def sync_changed(self, rels: Iterable[str]) -> None:
        """The watcher saw these paths change: index KB files, forget paths the index knows that are
        no longer KB files. Any other path (a temp file, a non-KB file) is never touched."""
        for rel in rels:
            if is_kb_file(self.root, self.kb_cfg, rel):
                self.syncer.sync_path(rel)
            elif self.state.get(rel) is not None:
                self.syncer.forget(rel)

    def reload_kb_config(self) -> None:
        """`.llm-kb.toml` changed: every component uses the new rules from now on."""
        self.kb_cfg = load_kb_config(self.root)
        self.syncer.kb_cfg = self.kb_cfg
        self.searcher.kb_cfg = self.kb_cfg

    def close(self) -> None:
        if self.index is not None:
            self.index.close()
        self.state.close()
