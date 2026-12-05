"""Which files are KB content (design §7.1)."""

import os
import subprocess
from pathlib import Path, PurePosixPath

from llm_kb.config import KbConfig
from llm_kb.paths import matches_any, resolve_inside


def run_git(root: Path, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args], input=stdin, capture_output=True, text=True, check=False
    )


def _is_git_root(root: Path) -> bool:
    top = run_git(root, "rev-parse", "--show-toplevel")
    return top.returncode == 0 and Path(top.stdout.strip()).resolve() == root.resolve()


def _git_candidates(root: Path) -> list[str]:
    listed = run_git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listed.returncode != 0:
        raise OSError(f"git ls-files failed in {root}: {listed.stderr.strip()}")
    paths = [p for p in listed.stdout.split("\0") if p]
    # ls-files still lists a tracked file an ignore rule now matches; --no-index applies the rules
    # regardless of tracking (exit 1 = nothing ignored).
    ignored = run_git(root, "check-ignore", "-z", "--no-index", "--stdin", stdin="\0".join(paths))
    if ignored.returncode not in (0, 1):
        raise OSError(f"git check-ignore failed in {root}: {ignored.stderr.strip()}")
    drop = set(ignored.stdout.split("\0"))
    return [p for p in paths if p not in drop]


def _walk_candidates(root: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        base = Path(dirpath).relative_to(root)
        found.extend((base / name).as_posix() for name in filenames)
    return found


def passes_rules(root: Path, cfg: KbConfig, rel: str) -> bool:
    """Everything but the gitignore check: include/exclude rules, inside the root, a file."""
    if rel.startswith(".git/") or not matches_any(cfg.include, rel):
        return False
    if matches_any(cfg.exclude, rel):
        return False
    real = resolve_inside(root, rel)
    return real is not None and real.is_file()


def list_kb_files(root: Path, cfg: KbConfig) -> list[str]:
    """KB content as sorted POSIX paths relative to `root`: git-aware when `root` is a repository's
    top level, never gitignored files, never a path that leaves the root, only files on disk."""
    candidates = _git_candidates(root) if _is_git_root(root) else _walk_candidates(root)
    return sorted(rel for rel in candidates if passes_rules(root, cfg, rel))


def is_kb_file(root: Path, cfg: KbConfig, rel: str) -> bool:
    """`rel in list_kb_files(root, cfg)` for one path, without listing the whole KB."""
    if not rel or PurePosixPath(rel).as_posix() != rel or not passes_rules(root, cfg, rel):
        return False
    return not is_git_ignored(root, rel)


def is_git_ignored(root: Path, rel: str) -> bool:
    """Whether git's ignore rules match `rel` (tracked or not, existing or not); False when `root`
    is not a repository's top level."""
    if not _is_git_root(root):
        return False
    ignored = run_git(root, "check-ignore", "-q", "--no-index", "--", rel)
    if ignored.returncode not in (0, 1):
        raise OSError(f"git check-ignore failed in {root}: {ignored.stderr.strip()}")
    return ignored.returncode == 0
