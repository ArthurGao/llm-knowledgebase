"""What search returns (design §8), shared by the index path and the grep path."""

import re
from dataclasses import dataclass
from typing import Literal

ATX = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")


def heading(line: str) -> tuple[int, str] | None:
    """(level, text) when `line` is an ATX heading."""
    m = ATX.match(line)
    return (len(m.group(1)), m.group(2)) if m else None


def heading_path_at(lines: list[str], index: int) -> tuple[str, ...]:
    """The headings enclosing 0-based line `index` (that line included), outermost first."""
    stack: list[tuple[int, str]] = []
    for line in lines[: index + 1]:
        h = heading(line)
        if h is not None:
            while stack and stack[-1][0] >= h[0]:
                stack.pop()
            stack.append(h)
    return tuple(text for _, text in stack)


@dataclass(frozen=True)
class SearchHit:
    path: str
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]
    snippet: str
    score: float
    fresh: bool
    source: Literal["index", "grep"]
    similarity: float | None = None  # the vector path's cosine (hybrid only): the hook's signal


@dataclass(frozen=True)
class SearchResult:
    level: Literal["hybrid", "bm25", "grep"]
    hits: list[SearchHit]
