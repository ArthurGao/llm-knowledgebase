"""Search without the index (design §7.3, §7.4): over pending files, or everything when the index
cannot answer. One hit per file, the line matching most query terms, with two lines around it."""

import re
from collections.abc import Iterable
from pathlib import Path

from llm_kb.hits import SearchHit, heading_path_at
from llm_kb.index import query_terms
from llm_kb.paths import resolve_inside

WINDOW = 2
CJK_RUN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]{3,}")


def _term_score(term: str, line: str) -> float:
    """1 for the whole term; for a Chinese word jieba kept whole ("端口配置"), the share of its
    two-character pieces present, so "端口的配置" still matches."""
    if term in line:
        return 1.0
    if not CJK_RUN.fullmatch(term):
        return 0.0
    pieces = [term[i : i + 2] for i in range(len(term) - 1)]
    return sum(p in line for p in pieces) / len(pieces)


def grep_files(
    root: Path, paths: Iterable[str], query: str, k: int, snippet_chars: int, *, fresh: bool
) -> list[SearchHit]:
    terms = sorted(set(query_terms(query)))  # jieba words, as the bm25 index splits them
    if not terms:
        return []
    hits = []
    for rel in paths:
        real = resolve_inside(root, rel)
        if real is None or not real.is_file():
            continue
        try:
            lines = real.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        best, best_score = -1, 0.0
        for i, line in enumerate(lines):
            low = line.lower()
            score = sum(_term_score(t, low) for t in terms)
            if score > best_score:
                best, best_score = i, score
        if best < 0:
            continue
        start, end = max(0, best - WINDOW), min(len(lines) - 1, best + WINDOW)
        hits.append(
            SearchHit(
                path=rel,
                start_line=start + 1,
                end_line=end + 1,
                heading_path=heading_path_at(lines, best),
                snippet="\n".join(lines[start : end + 1])[:snippet_chars],
                score=best_score / len(terms),
                fresh=fresh,
                source="grep",
            )
        )
    hits.sort(key=lambda h: (-h.score, h.path))
    return hits[:k]
