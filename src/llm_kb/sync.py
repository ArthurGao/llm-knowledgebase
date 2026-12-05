"""Keeping the index equal to the files (design §7.3): one outcome per path, decided from the
file system, under one lock per path, recorded in the state table only when the file did not
change while it was being indexed."""

import json
import threading
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from llm_kb.config import KbConfig
from llm_kb.enumerate import list_kb_files
from llm_kb.hits import heading
from llm_kb.index import EmbedderDown, IndexUnavailable
from llm_kb.paths import DocMeta, classify, resolve_inside, sha256_hex
from llm_kb.state import StateDB

SyncOutcome = Literal["upsert", "delete", "skip", "transient"]


class IndexWriter(Protocol):
    def upsert(self, rel: str, title: str, text: str, meta: DocMeta) -> None: ...
    def delete(self, rel: str) -> None: ...


@dataclass
class VerifyReport:
    in_sync: int = 0
    pending: list[tuple[str, str]] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    orphaned: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.pending or self.stale or self.missing or self.orphaned)


@dataclass
class SyncReport:
    upserted: int = 0
    deleted: int = 0
    skipped: int = 0
    transient: list[tuple[str, str]] = field(default_factory=list)


class Syncer:
    def __init__(self, root: Path, kb_cfg: KbConfig, state: StateDB, index: IndexWriter) -> None:
        self.root = root
        self.kb_cfg = kb_cfg
        self.state = state
        self.index = index
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def lock(self, rel: str) -> threading.Lock:
        """The lock that serialises sync and tool writes for `rel` (§7.3, §9)."""
        with self._guard:
            return self._locks[rel]

    @staticmethod
    def file_sha256(path: Path) -> str:
        return sha256_hex(path.read_bytes())

    @staticmethod
    def meta_json(meta: DocMeta) -> str:
        return json.dumps(asdict(meta), sort_keys=True)

    @staticmethod
    def title_of(text: str, rel: str) -> str:
        for line in text.splitlines():
            h = heading(line)
            if h is not None and h[0] == 1:
                return h[1]
        return Path(rel).stem

    def sync_path(self, rel: str) -> SyncOutcome:
        """Bring one listed path's index entry up to date with the file on disk."""
        with self.lock(rel):
            path = resolve_inside(self.root, rel)
            if path is None or not path.exists():
                return self._delete(rel)
            try:
                data = path.read_bytes()
            except OSError as exc:
                self.state.mark_pending(rel, None, f"read failed: {exc}")
                return "transient"
            sha = sha256_hex(data)
            meta = classify(rel, self.kb_cfg)
            meta_json = self.meta_json(meta)
            known = self.state.get(rel)
            recorded = (known.outcome, known.sha256, known.meta) if known else None
            if recorded == ("ok", sha, meta_json):
                return "skip"  # same text and same metadata (a policy change alters the latter)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                self.state.mark_pending(rel, sha, "not UTF-8")
                return "transient"
            try:
                self.index.upsert(rel, self.title_of(text, rel), text, meta)
            except (EmbedderDown, IndexUnavailable) as exc:
                self.state.mark_pending(rel, sha, str(exc) or type(exc).__name__)
                return "transient"
            now = self.file_sha256(path) if path.exists() else None
            if now != sha:
                self.state.mark_pending(rel, now, "changed during sync")
                return "transient"
            self.state.mark_ok(rel, sha, meta_json)
            return "upsert"

    def _delete(self, rel: str) -> SyncOutcome:
        try:
            self.index.delete(rel)
        except IndexUnavailable as exc:
            self.state.mark_pending(rel, None, f"delete failed: {exc}")
            return "transient"
        self.state.remove(rel)
        return "delete"

    def reconcile(self, stop: threading.Event | None = None) -> SyncReport:
        """Every listed file synced; every indexed path no longer listed deleted. `stop` ends it
        between files (serve shutting down); the next reconcile picks up where it left off."""
        report = SyncReport()
        listed = list_kb_files(self.root, self.kb_cfg)
        for rel in listed:
            if stop is not None and stop.is_set():
                return report
            self._count(report, rel, self.sync_path(rel))
        for rel in sorted(self.state.all_paths() - set(listed)):
            self._count(report, rel, self.forget(rel))
        return report

    def forget(self, rel: str) -> SyncOutcome:
        """Remove a path that is no longer a KB file (deleted, now excluded or ignored)."""
        with self.lock(rel):
            return self._delete(rel)

    def prune(self, indexed: set[str]) -> list[str]:
        """Delete documents the index holds that are no longer KB files: `reconcile` sees only the
        state table, so an index-only leftover (§7.6 `orphaned`) needs the index's own ids."""
        listed = set(list_kb_files(self.root, self.kb_cfg))
        gone = sorted((indexed | self.state.all_paths()) - listed)
        return [rel for rel in gone if self.forget(rel) == "delete"]

    def _count(self, report: SyncReport, rel: str, outcome: SyncOutcome) -> None:
        if outcome == "upsert":
            report.upserted += 1
        elif outcome == "delete":
            report.deleted += 1
        elif outcome == "skip":
            report.skipped += 1
        else:
            s = self.state.get(rel)
            report.transient.append((rel, (s.error if s else None) or "unknown"))

    def verify(self, indexed: set[str]) -> VerifyReport:
        """Design §7.6: files, the state table and the documents lite-rag holds (`indexed`)."""
        report = VerifyReport()
        listed = list_kb_files(self.root, self.kb_cfg)
        states = {s.path: s for s in self.state.all()}
        for rel in listed:
            s = states.get(rel)
            real = resolve_inside(self.root, rel)
            if s is None:
                report.missing.append(rel)
            elif s.outcome == "pending":
                report.pending.append((rel, s.error or "unknown"))
            elif (
                real is None
                or self.file_sha256(real) != s.sha256
                or s.meta != self.meta_json(classify(rel, self.kb_cfg))
            ):
                report.stale.append(rel)
            elif rel not in indexed:
                report.missing.append(rel)
            else:
                report.in_sync += 1
        report.orphaned = sorted((set(states) | indexed) - set(listed))
        return report
