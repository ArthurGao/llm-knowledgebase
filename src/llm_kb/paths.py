"""Path rules (design §6.1, §7.1, §7.2): glob patterns, the metadata a path gets, and the one way a
relative path becomes a file on disk."""

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath

from llm_kb.config import KbConfig


@lru_cache(maxsize=512)
def _compile(pattern: str) -> re.Pattern[str]:
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "{" and (end := pattern.find("}", i)) > i:
            out.append(f"(?P<{pattern[i + 1 : end]}>[^/]+)")
            i = end + 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def glob_match(pattern: str, rel: str) -> dict[str, str] | None:
    """`**` any depth (also none), `*` within one segment, `{name}` captures one segment."""
    m = _compile(pattern).fullmatch(rel)
    return None if m is None else m.groupdict()


def matches_any(patterns: list[str], rel: str) -> bool:
    return any(glob_match(p, rel) is not None for p in patterns)


@dataclass(frozen=True)
class DocMeta:
    scope: str
    project: str
    area: str
    remote_visible: bool


def classify(rel: str, cfg: KbConfig) -> DocMeta:
    """Metadata stored with a document; the first matching scope rule wins."""
    scope, project = "root", ""
    for rule in cfg.scopes:
        captured = glob_match(rule.pattern, rel)
        if captured is not None:
            scope, project = rule.scope, captured.get("project", "")
            break
    area = "/".join(PurePosixPath(rel).parent.parts[:2])
    return DocMeta(scope, project, area, not matches_any(cfg.remote.read_deny, rel))


def resolve_inside(root: Path, rel: str) -> Path | None:
    """The real file `rel` names, or None when it is absolute, climbs with `..`, or passes through a
    symlink anywhere on the way: a link inside the KB would otherwise serve another path's content
    under its own name, past that path's read_deny, exclude and gitignore rules."""
    pure = PurePosixPath(rel)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        return None
    real_root = root.resolve()
    target = (real_root / pure).resolve()
    return target if target == real_root / pure else None


def sha256_hex(data: bytes) -> str:
    """The file hash the state table, search and read compare (one definition, §7.3)."""
    return hashlib.sha256(data).hexdigest()


def _fold(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def case_twin(entries: list[str], name: str) -> str | None:
    """The entry `name` would land on when it differs only in case or Unicode form (macOS file
    systems treat those as one name), else None. Path policy compares names exactly, so such a
    name must never reach a file: "GLOBAL/machine/x.md" would pass a "global/machine/**" deny."""
    if name in entries:
        return None
    folded = _fold(name)
    return next((e for e in entries if _fold(e) == folded), None)


def exact_names(root: Path, rel: str) -> bool:
    """Every component of `rel` is spelled as on disk (see case_twin)."""
    here = root
    for part in PurePosixPath(rel).parts:
        try:
            if case_twin(os.listdir(here), part) is not None:
                return False
        except OSError:
            return False
        here = here / part
    return True
