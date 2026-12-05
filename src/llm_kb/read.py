"""Reading a line range of a KB file (design §8 `kb_read`): always the file on disk."""

from dataclasses import dataclass
from pathlib import Path

from llm_kb.config import KbConfig
from llm_kb.enumerate import is_kb_file
from llm_kb.errors import LlmKbError, PathRefused
from llm_kb.hits import heading
from llm_kb.paths import classify, exact_names, resolve_inside, sha256_hex


@dataclass(frozen=True)
class ReadResult:
    path: str
    start_line: int
    end_line: int
    total_lines: int
    text: str
    sha256: str


def _section_end(lines: list[str], start: int) -> int:
    """0-based last line of the section that 0-based `start` opens or sits in."""
    level = None
    for i in range(start, -1, -1):
        h = heading(lines[i])
        if h is not None:
            level = h[0]
            break
    for j in range(start + 1, len(lines)):
        h = heading(lines[j])
        if h is not None and (level is None or h[0] <= level):
            end = j - 1
            while end > start and not lines[end].strip():
                end -= 1  # the blank lines before the next heading are not the section's
            return end
    return len(lines) - 1


def read_lines(
    root: Path,
    kb_cfg: KbConfig,
    rel: str,
    start_line: int | None = None,
    end_line: int | None = None,
    *,
    max_lines: int = 200,
    remote: bool = False,
) -> ReadResult:
    real = resolve_inside(root, rel)
    if real is None or not is_kb_file(root, kb_cfg, rel) or not exact_names(root, rel):
        raise PathRefused(f"{rel}: not a file of this knowledge base")
    if remote and not classify(rel, kb_cfg).remote_visible:
        raise PathRefused(f"{rel}: not readable remotely")
    try:
        data = real.read_bytes()
    except OSError as exc:
        raise LlmKbError(f"{rel}: cannot read: {exc.strerror or exc}") from exc
    lines = data.decode("utf-8", errors="replace").splitlines()
    total = len(lines)
    first = min(max(1, start_line or 1), max(total, 1))
    if end_line is not None:
        last = end_line
    elif start_line is None:
        last = total
    else:
        last = _section_end(lines, first - 1) + 1
    last = max(first, min(last, total, first + max_lines - 1))
    body = "\n".join(f"{n}\t{lines[n - 1]}" for n in range(first, last + 1)) if total else ""
    return ReadResult(rel, first, last, total, body, sha256_hex(data))
