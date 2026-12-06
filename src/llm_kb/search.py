"""Search with the fallback ladder (design §7.4): hybrid → bm25 → grep. Hits of pending files are
never served from the index (their text changed); those files are grepped instead (§7.3)."""

import time
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path
from typing import Any, Literal, Protocol

from llm_kb.config import KbConfig, MachineConfig, ProjectSettings
from llm_kb.enumerate import list_kb_files, passes_rules
from llm_kb.errors import InvalidQuery
from llm_kb.grep import grep_files
from llm_kb.hits import SearchHit, SearchResult
from llm_kb.index import EmbedderDown, Hit, IndexUnavailable
from llm_kb.paths import classify, resolve_inside, sha256_hex
from llm_kb.state import StateDB

MAX_K = 20
EMBEDDER_RETRY_S = 30.0


class IndexReader(Protocol):
    def search(
        self, query: str, *, k: int, mode: Literal["hybrid", "bm25"], where: dict[str, Any] | None
    ) -> list[Hit]: ...


def offsets_to_lines(text: str, start: int, end: int) -> tuple[int, int]:
    """1-based inclusive lines covering characters [start, end)."""
    first = text.count("\n", 0, start) + 1
    last = text.count("\n", 0, max(start, end - 1)) + 1
    return first, last


class Searcher:
    def __init__(
        self,
        root: Path,
        kb_cfg: KbConfig,
        machine_cfg: MachineConfig,
        state: StateDB,
        index: IndexReader,
    ) -> None:
        self.root = root
        self.kb_cfg = kb_cfg
        self.settings = machine_cfg.search
        self.state = state
        self.index = index
        self._embedder_down_until = 0.0

    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        project: str | None = None,
        scope: str | None = None,
        remote: bool = False,
        boost: ProjectSettings | None = None,
    ) -> SearchResult:
        """`boost`: the caller's project (§8) — its hits first; with `search_scope = "own"` and no
        explicit `project`, only its own and global hits."""
        if not query.strip():
            raise InvalidQuery("empty query")
        k = max(1, min(k or self.settings.default_k, MAX_K))
        own = boost.name if boost and boost.search_scope == "own" and not project else None
        fetch = MAX_K if boost else k  # room to reorder or drop before cutting to k
        boosted = boost.name if boost else None
        # One set of filters: sent to the index as `where`, applied to grepped files via classify.
        filters: dict[str, Any] = {
            key: value
            for key, value in (("remote_visible", remote), ("project", project), ("scope", scope))
            if value
        }
        where = filters or None

        def allowed(rel: str) -> bool:
            """Checked against the current rules: the index's metadata dates from the last sync."""
            meta = classify(rel, self.kb_cfg)
            if own is not None and meta.scope != "global" and meta.project != own:
                return False
            return all(getattr(meta, key) == value for key, value in filters.items()) and (
                passes_rules(self.root, self.kb_cfg, rel)
            )

        def finish(level: Literal["hybrid", "bm25", "grep"], hits: list[SearchHit]) -> SearchResult:
            return SearchResult(level=level, hits=hits[:k])

        def grep_result() -> SearchResult:
            return finish(
                "grep", boost_ranked(self._grep_all(query, fetch, allowed), boosted, self.kb_cfg)
            )

        if self.settings.backend == "grep":
            return grep_result()
        mode: Literal["hybrid", "bm25"] = self.settings.backend
        if mode == "hybrid" and time.monotonic() < self._embedder_down_until:
            mode = "bm25"
        try:
            try:
                raw = self.index.search(query, k=fetch, mode=mode, where=where)
            except EmbedderDown:
                self._embedder_down_until = time.monotonic() + EMBEDDER_RETRY_S
                mode = "bm25"
                raw = self.index.search(query, k=fetch, mode=mode, where=where)
        except (IndexUnavailable, OSError):
            return grep_result()

        pending = {s.path for s in self.state.pending()}
        texts: dict[str, str | None] = {}  # one read and hash per file, however many chunks hit
        indexed: list[SearchHit] = []
        changed: set[str] = set()  # edited since the last sync: grepped, like pending files
        for hit in raw:
            if hit.doc_id in pending or not allowed(hit.doc_id):
                continue
            mapped = self._map(hit, texts)
            if mapped is None:
                changed.add(hit.doc_id)
            else:
                indexed.append(mapped)
        fresh = grep_files(
            self.root,
            sorted(p for p in pending | changed if allowed(p)),
            query,
            fetch,
            self.settings.snippet_chars,
            fresh=False,
        )
        # scores of the two lists are on different scales: weight each list, then interleave
        pairs = zip_longest(
            boost_ranked(indexed, boosted, self.kb_cfg), boost_ranked(fresh, boosted, self.kb_cfg)
        )
        merged = [h for pair in pairs for h in pair if h is not None]
        return finish(mode, merged)

    def _grep_all(self, query: str, k: int, allowed: Callable[[str], bool]) -> list[SearchHit]:
        files = [p for p in list_kb_files(self.root, self.kb_cfg) if allowed(p)]
        return grep_files(self.root, files, query, k, self.settings.snippet_chars, fresh=True)

    def _current_text(self, rel: str) -> str | None:
        """The file's text when it still is what was indexed, else None."""
        real = resolve_inside(self.root, rel)
        known = self.state.get(rel)
        if real is None or known is None or not real.is_file():
            return None
        try:
            data = real.read_bytes()
        except OSError:
            return None
        return data.decode("utf-8") if sha256_hex(data) == known.sha256 else None

    def _map(self, hit: Hit, texts: dict[str, str | None]) -> SearchHit | None:
        """Line numbers from the file on disk; None when it no longer holds the indexed text."""
        if hit.doc_id not in texts:
            texts[hit.doc_id] = self._current_text(hit.doc_id)
        text = texts[hit.doc_id]
        if text is None:
            return None
        start, end = offsets_to_lines(text, hit.start, hit.end)
        return SearchHit(
            path=hit.doc_id,
            start_line=start,
            end_line=end,
            heading_path=tuple(hit.heading_path),
            snippet=hit.text[: self.settings.snippet_chars],
            score=hit.score,
            fresh=True,
            source="index",
            similarity=hit.scores.get("vector"),
        )


PROJECT_BOOST = 1.2  # the caller's project wins near-ties, never over a clearly better hit


def boost_ranked(hits: list[SearchHit], project: str | None, kb_cfg: KbConfig) -> list[SearchHit]:
    """Hits of one result list (one score scale) reordered with the caller's project weighted."""
    if project is None:
        return hits

    def weighted(h: SearchHit) -> float:
        own = classify(h.path, kb_cfg).project == project
        return h.score * PROJECT_BOOST if own else h.score

    return sorted(hits, key=weighted, reverse=True)
