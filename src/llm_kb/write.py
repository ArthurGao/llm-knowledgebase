"""The write tools (design §9): `kb_edit`, `kb_create`, `kb_note`, `kb_delete` (notes only).

Every write passes the path policy (§6.1; the remote rules only for the remote listener), the
content checks (size cap, text only, a secret scanner that refuses and never redacts), and is
written without following a symlink in any path component: each directory is opened with
O_NOFOLLOW relative to its parent; an edit writes a temp file in that directory and renames it
into place, a new page is created exclusively in place. An edit re-reads the file just before
replacing it, so a save from an editor in between is refused rather than overwritten. Each write
is journaled. Nothing is ever added, committed or pushed to git. A deleted note is first copied to
the trash beside the journal, so it can be brought back whether or not git has it.
"""

import contextlib
import errno
import json
import math
import os
import re
import secrets
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from llm_kb.config import KbConfig
from llm_kb.enumerate import is_git_ignored, is_kb_file, run_git
from llm_kb.errors import PathRefused, WriteRefused
from llm_kb.paths import case_twin, matches_any, sha256_hex

SECRET_HINT = "keep secrets out of the knowledge base (credentials belong in a gitignored file)"

# Known key shapes, most specific first (an Anthropic key also looks like an OpenAI one).
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Stripe secret key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("Stripe webhook secret", re.compile(r"\bwhsec_[A-Za-z0-9]{20,}")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("npm token", re.compile(r"\bnpm_[A-Za-z0-9]{36}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
]
TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{32,}")
ENTROPY_BITS = 4.5  # per character; hex digests (at most 4.0) and words stay below


def _entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def find_secret(text: str) -> str | None:
    """What kind of secret `text` holds, or None. A random-looking token counts when it mixes
    upper case, lower case and digits and its entropy is high; paths, digests and prose do not."""
    for kind, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return kind
    for token in TOKEN.findall(text):
        classes = sum(
            any(test(c) for c in token) for test in (str.islower, str.isupper, str.isdigit)
        )
        if classes == 3 and _entropy(token) >= ENTROPY_BITS:
            return "high-entropy token"
    return None


def _inbox(cfg: KbConfig) -> str:
    if not cfg.write.inbox:
        raise WriteRefused("this knowledge base has no inbox ([write] inbox)")
    return cfg.write.inbox.strip("/")


def _check_remote_writes(cfg: KbConfig) -> None:
    if not cfg.remote.writes:
        raise PathRefused("this knowledge base is read-only for remote clients")


def _before_replace() -> None:
    """Called between writing the temp file (or the trash copy) and re-checking the target (tests
    use it to land an editor's save in that window)."""


@dataclass(frozen=True)
class WriteResult:
    path: str
    sha256: str


@dataclass(frozen=True)
class DeleteResult:
    path: str
    sha256: str  # of the deleted text
    trash: str  # where it was kept


class Writer:
    def __init__(
        self,
        root: Path,
        kb_cfg: Callable[[], KbConfig],
        journal: Path,
        trash: Path,
        lock: Callable[[str], threading.Lock],
        after_write: Callable[[str], None],
    ) -> None:
        self.root = root.resolve()
        self.kb_cfg = kb_cfg  # read per call: `.llm-kb.toml` may be reloaded
        self.journal = journal
        self.trash = trash
        self.lock = lock
        self.after_write = after_write
        self._journal_lock = threading.Lock()

    # ------------------------------------------------------------ the tools

    def edit(
        self,
        rel: str,
        old_text: str,
        new_text: str,
        reason: str,
        *,
        client: str | None = None,
        expected_sha256: str | None = None,
        remote: bool = False,
    ) -> WriteResult:
        self._check_path(rel, remote)
        self._check_content(new_text)
        if not old_text:
            raise WriteRefused("old_text is empty")
        with self.lock(rel), self._dir(rel, create=False) as (dfd, name):
            before_bytes, mode = _read_at(dfd, name, rel)
            before = sha256_hex(before_bytes)
            if expected_sha256 is not None and expected_sha256 != before:
                raise WriteRefused(f"{rel} changed since it was read: read it again")
            text = before_bytes.decode("utf-8")
            count = text.count(old_text)
            if count != 1:
                raise WriteRefused(
                    f"old_text occurs {count} times in {rel}; it must occur exactly once"
                )
            data = text.replace(old_text, new_text, 1).encode("utf-8")
            _replace_at(dfd, name, data, mode, expect=before, rel=rel)
        return self._done("kb_edit", rel, reason, client, remote, before, data)

    def create(
        self,
        rel: str,
        content: str,
        reason: str,
        *,
        client: str | None = None,
        remote: bool = False,
    ) -> WriteResult:
        self._check_path(rel, remote, creating=True)
        self._check_content(content)
        data = content.encode("utf-8")
        try:
            with self.lock(rel), self._dir(rel, create=True) as (dfd, name):
                _create_new_at(dfd, name, data)
        except FileExistsError:
            raise WriteRefused(f"{rel} already exists: use kb_edit") from None
        return self._done("kb_create", rel, reason, client, remote, None, data)

    def note(
        self,
        title: str,
        content: str,
        *,
        suggested_target: str | None = None,
        client: str | None = None,
        remote: bool = False,
    ) -> WriteResult:
        cfg = self.kb_cfg()
        if remote:
            _check_remote_writes(cfg)
        inbox = _inbox(cfg)
        self._check_content(f"{title}\n{content}\n{suggested_target or ''}")
        stem = f"{datetime.now(UTC):%Y-%m-%d}-{_slug(title)}"
        front = [
            "---",
            "source: llm-kb",
            f"client: {_one_line(client or 'unknown')}",
            *([f"suggested_target: {_one_line(suggested_target)}"] if suggested_target else []),
            "---",
            "",
            f"# {_one_line(title)}",
            "",
            content.rstrip("\n"),
            "",
        ]
        data = "\n".join(front).encode("utf-8")
        for n in range(1, 100):
            rel = f"{inbox}/{stem}{'' if n == 1 else f'-{n}'}.md"
            self._check_shape(rel)
            try:
                with self.lock(rel), self._dir(rel, create=True) as (dfd, name):
                    _create_new_at(dfd, name, data)
            except FileExistsError:  # that name is taken: notes are never overwritten
                continue
            return self._done("kb_note", rel, title, client, remote, None, data)
        raise WriteRefused(f"too many notes named {stem} today")

    def delete(
        self, rel: str, reason: str, *, client: str | None = None, remote: bool = False
    ) -> DeleteResult:
        """Delete a note (a file directly in `[write] inbox`, not its README). Pages are never
        deleted by a tool: a client that is wrong can only write, and every write is undone."""
        inbox = _inbox(self.kb_cfg())
        parent, _, name = rel.rpartition("/")
        if parent != inbox or name == "README.md":  # a string check, before any git or disk call
            raise PathRefused(f"{rel}: kb_delete deletes only notes ({inbox}/)")
        self._check_path(rel, remote)
        with self.lock(rel), self._dir(rel, create=False) as (dfd, fname):
            data, _ = _read_at(dfd, fname, rel)
            before = sha256_hex(data)
            # the content hash in the name: a clash can only be the same text, already kept
            kept = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{before[:12]}-{rel.replace('/', '__')}"
            self.trash.mkdir(parents=True, exist_ok=True, mode=0o700)
            tfd = os.open(self.trash, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                with contextlib.suppress(FileExistsError):
                    _create_new_at(tfd, kept, data, mode=0o600)
            finally:
                os.close(tfd)
            _before_replace()
            if sha256_hex(_read_at(dfd, fname, rel)[0]) != before:  # an editor saved it meanwhile
                raise WriteRefused(f"{rel} changed while deleting (another editor saved it)")
            os.unlink(fname, dir_fd=dfd)  # only once the copy is safe
        self._journal("kb_delete", rel, reason, client, remote, before, None)
        return DeleteResult(rel, before, str(self.trash / kept))

    # ------------------------------------------------------------ checks

    def _check_shape(self, rel: str) -> PurePosixPath:
        pure = PurePosixPath(rel)
        if (
            not rel
            or pure.as_posix() != rel
            or pure.is_absolute()
            or any(p in ("..", ".", "") for p in rel.split("/"))
        ):
            raise PathRefused(f"{rel!r}: not a path inside the knowledge base")
        if ".git" in pure.parts:
            raise PathRefused(f"{rel}: .git is never written")
        if pure.suffix != ".md":
            raise PathRefused(f"{rel}: only Markdown (.md) files are written")
        return pure

    def _check_path(self, rel: str, remote: bool, *, creating: bool = False) -> None:
        self._check_shape(rel)
        cfg = self.kb_cfg()
        if not matches_any(cfg.include, rel) or matches_any(cfg.exclude, rel):
            raise PathRefused(f"{rel}: not a file of this knowledge base (include / exclude)")
        if remote:
            _check_remote_writes(cfg)
            if rel == cfg.write.guidelines:
                raise PathRefused(f"{rel}: the writing guide is never written remotely")
            if matches_any(cfg.remote.write_deny, rel):
                raise PathRefused(f"{rel}: denied to remote writes (remote.write_deny)")
            # before any look at the disk: an edit's "occurs 0 times" or a create's "already
            # exists" would let a remote client probe a page it may not read
            if matches_any(cfg.remote.read_deny, rel):
                raise PathRefused(f"{rel}: not readable remotely")
        if creating:
            try:
                ignored = is_git_ignored(self.root, rel)
            except OSError as exc:  # e.g. "beyond a symbolic link": refuse, never guess
                raise PathRefused(f"{rel}: cannot check the path: {exc}") from None
            if ignored:
                raise PathRefused(f"{rel}: the path is ignored by git (.gitignore)")
        elif not is_kb_file(self.root, cfg, rel):
            raise PathRefused(f"{rel}: not a file of this knowledge base")

    def _check_content(self, text: str) -> None:
        cap = self.kb_cfg().write.max_bytes
        if len(text.encode("utf-8")) > cap:
            raise WriteRefused(f"the text is over the {cap} bytes a write may carry")
        if "\x00" in text:
            raise WriteRefused("the text holds NUL characters: only Markdown text is written")
        kind = find_secret(text)
        if kind is not None:
            raise WriteRefused(f"the text looks like it holds a secret ({kind}): {SECRET_HINT}")

    # ------------------------------------------------------------ file system

    @contextmanager
    def _dir(self, rel: str, *, create: bool) -> Iterator[tuple[int, str]]:
        """The directory holding `rel`, opened component by component without following a
        symlink, and the file name within it."""
        *dirs, name = rel.split("/")
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in dirs:
                _refuse_case_twin(fd, part, rel)
                try:
                    nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise PathRefused(f"{rel}: not a file of this knowledge base") from None
                    with contextlib.suppress(FileExistsError):  # a concurrent create made it
                        os.mkdir(part, 0o755, dir_fd=fd)
                    nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise PathRefused(f"{rel}: the path passes through a symlink") from None
                    raise
                os.close(fd)
                fd = nxt
            _refuse_case_twin(fd, name, rel)
            yield fd, name
        finally:
            os.close(fd)

    def _done(
        self,
        tool: str,
        rel: str,
        reason: str,
        client: str | None,
        remote: bool,
        before: str | None,
        data: bytes,
    ) -> WriteResult:
        result = WriteResult(rel, sha256_hex(data))
        self._journal(tool, rel, reason, client, remote, before, result.sha256)
        return result

    def _journal(
        self,
        tool: str,
        rel: str,
        reason: str,
        client: str | None,
        remote: bool,
        before: str | None,
        after: str | None,  # None: the file was deleted
    ) -> None:
        entry = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "listener": "remote" if remote else "local",
            "client": client,
            "tool": tool,
            "path": rel,
            "reason": reason,
            "before": before,
            "after": after,
        }
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self._journal_lock:
            fd = os.open(self.journal, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.after_write(rel)  # searchable (or gone) now, not at the watcher's next pass


def _refuse_case_twin(dfd: int, part: str, rel: str) -> None:
    twin = case_twin(os.listdir(dfd), part)
    if twin is not None:
        raise PathRefused(
            f"{rel}: {part!r} differs only in case or Unicode form from {twin!r}: "
            "spell it as on disk"
        )


def _read_at(dfd: int, name: str, rel: str) -> tuple[bytes, int]:
    """The file's bytes and permission bits, never through a symlink."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
    except FileNotFoundError:
        raise PathRefused(f"{rel}: not a file of this knowledge base") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PathRefused(f"{rel}: the file is a symlink") from None
        raise
    with os.fdopen(fd, "rb") as f:
        return f.read(), os.fstat(f.fileno()).st_mode & 0o777


def _temp_at(dfd: int, name: str, data: bytes, mode: int) -> str:
    tmp = f".{name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dfd)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, mode, dir_fd=dfd, follow_symlinks=False)  # the umask may have narrowed it
    return tmp


def _replace_at(dfd: int, name: str, data: bytes, mode: int, *, expect: str, rel: str) -> None:
    tmp = _temp_at(dfd, name, data, mode)
    try:
        _before_replace()
        if sha256_hex(_read_at(dfd, name, rel)[0]) != expect:
            raise WriteRefused(
                f"{rel} changed while writing (another editor saved it): read it again"
            )
        os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
    except BaseException:
        os.unlink(tmp, dir_fd=dfd)
        raise


def _create_new_at(dfd: int, name: str, data: bytes, *, mode: int = 0o644) -> None:
    """Creates `name` only if nothing is there (O_EXCL, never through a symlink). Not a temp file
    hard-linked into place: macOS FSEvents then reports the page's later events under the temp
    name, so the watcher missed its deletion. Readers through llm-kb never see it half written:
    the sync of this path waits on the lock the write holds. FileExistsError when taken."""
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dfd)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        os.unlink(name, dir_fd=dfd)
        raise


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s[:60].rstrip("-") or "note"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def uncommitted_writes(root: Path, journal: Path) -> list[dict[str, object]]:
    """The latest journaled write of each path git still shows as changed, untracked or ignored
    (inbox notes): what the owner has yet to review and commit or revert (`llm-kb writes`)."""
    try:
        lines = journal.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    latest: dict[str, dict[str, object]] = {}
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue  # a torn last line from a crash: the rest still counts
        latest.pop(entry["path"], None)  # re-inserted: ordered by its latest write
        latest[entry["path"]] = entry
    if not latest:
        return []
    status = run_git(
        root,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignored=matching",
    )
    if status.returncode != 0:  # not a git repository: every journaled file still on disk
        return [e for rel, e in latest.items() if (root / rel).is_file()]
    shown = [item[3:] for item in status.stdout.split("\0") if len(item) > 3]
    # git names a wholly ignored directory ("inbox/") rather than each file in it
    return [
        e
        for rel, e in latest.items()
        if any(rel == s or (s.endswith("/") and rel.startswith(s)) for s in shown)
    ]
