"""Moving an index between machines (design §7.7). A snapshot is a tar.gz holding
`manifest.json` and `index/` (the lite-rag store and the state table). SQLite files are copied
with SQLite's backup API, never as raw bytes of a live database."""

import json
import pickle
import shutil
import sqlite3
import tarfile
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from llm_kb import LITE_RAG_COMMIT, __version__
from llm_kb.config import MachineConfig
from llm_kb.enumerate import run_git
from llm_kb.errors import LlmKbError
from llm_kb.state import StateDB, now_iso

SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
SKIP_SUFFIXES = ("-wal", "-shm", "-journal")
# What an index holds: SQLite databases, Chroma's HNSW files and its metadata pickle.
INDEX_SUFFIXES = (*SQLITE_SUFFIXES, ".bin", ".pickle")


class _DataOnlyUnpickler(pickle.Unpickler):
    """Chroma loads its HNSW metadata with pickle.load, so a crafted snapshot could run code when
    the index opens. That file holds only dicts, strings, numbers and None: refusing every class
    lookup lets those load and stops anything that would call a function."""

    def find_class(self, module: str, name: str) -> object:
        raise pickle.UnpicklingError(f"refers to {module}.{name}")


def _check_pickles(index_dir: Path) -> None:
    for path in index_dir.rglob("*.pickle"):
        try:
            with path.open("rb") as f:
                _DataOnlyUnpickler(f).load()
        except Exception as exc:  # any failure: the file is not plain data
            raise LlmKbError(
                f"refusing snapshot: {path.name} is not a plain-data pickle ({exc})"
            ) from exc


@dataclass(frozen=True)
class Manifest:
    format: Literal[1]
    llm_kb_version: str
    lite_rag_commit: str
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    kb_head: str | None
    files: int
    created_at: str


def _kb_head(root: Path) -> str | None:
    head = run_git(root, "rev-parse", "HEAD")
    return head.stdout.strip() if head.returncode == 0 else None


def _copy_index(src: Path, dst: Path) -> None:
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.name.endswith(SKIP_SUFFIXES):
            continue  # the backup API folds WAL content into the copy
        elif path.name.endswith(SQLITE_SUFFIXES):
            target.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(path) as source, sqlite3.connect(target) as copy:
                source.backup(copy)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def export_snapshot(cfg: MachineConfig, dest: Path) -> Manifest:
    dest = dest.expanduser().resolve()
    if dest.is_relative_to(cfg.kb_root):
        raise LlmKbError(f"{dest} is inside the knowledge base {cfg.kb_root}; write it elsewhere")
    if not (cfg.index_dir / "state.sqlite").is_file():
        raise LlmKbError(f"{cfg.index_dir} holds no index; run `llm-kb index` first")
    state = StateDB(cfg.index_dir / "state.sqlite")
    indexed = state.indexed_count()
    state.close()
    manifest = Manifest(
        format=1,
        llm_kb_version=__version__,
        lite_rag_commit=LITE_RAG_COMMIT,
        embedding_provider=cfg.embedding.provider,
        embedding_model=cfg.embedding.model,
        embedding_dimensions=cfg.embedding.dimensions,
        kb_head=_kb_head(cfg.kb_root),
        files=indexed,
        created_at=now_iso(),
    )
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        _copy_index(cfg.index_dir, staging / "index")
        (staging / "manifest.json").write_text(json.dumps(asdict(manifest), indent=2))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w:gz") as tar:
            tar.add(staging / "manifest.json", arcname="manifest.json")
            tar.add(staging / "index", arcname="index")
    return manifest


def _read_manifest(tar: tarfile.TarFile) -> Manifest:
    try:
        f = tar.extractfile("manifest.json")
        if f is None:
            raise KeyError("manifest.json")
        data = json.load(f)
        manifest = Manifest(**data)
    except (KeyError, TypeError, ValueError) as exc:
        raise LlmKbError(f"not an llm-kb snapshot: {exc}") from exc
    if manifest.format != 1:
        raise LlmKbError(f"snapshot format {manifest.format} is not supported")
    return manifest


def import_snapshot(cfg: MachineConfig, src: Path, *, force: bool = False) -> Manifest:
    """Unpack a snapshot into an empty `index_dir`; the caller then reconciles (§7.7)."""
    target = cfg.index_dir
    try:
        tar = tarfile.open(src.expanduser(), "r:gz")
    except (OSError, tarfile.TarError) as exc:
        raise LlmKbError(f"cannot open snapshot {src}: {exc}") from exc
    with tar:
        manifest = _read_manifest(tar)
        have = (cfg.embedding.provider, cfg.embedding.model, cfg.embedding.dimensions)
        got = (
            manifest.embedding_provider,
            manifest.embedding_model,
            manifest.embedding_dimensions,
        )
        if have != got:
            raise LlmKbError(
                f"snapshot was embedded with {got}, this machine is configured for {have};"
                " its vectors would be meaningless here"
            )
        for member in tar.getmembers():
            name = member.name
            expected = (
                (member.isfile() and name == "manifest.json")
                or (member.isdir() and (name == "index" or name.startswith("index/")))
                or (member.isfile() and name.startswith("index/") and name.endswith(INDEX_SUFFIXES))
            )
            if not expected:
                raise LlmKbError(f"unexpected snapshot member {name!r}")
        occupied = target.exists() and any(target.iterdir())
        if occupied and not force:
            raise LlmKbError(f"{target} is not empty; pass --force to move it aside")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Unpack and check first; the current index is moved aside only once the new one is whole.
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            try:
                tar.extractall(tmp, filter="data")
            except (tarfile.TarError, OSError) as exc:
                raise LlmKbError(f"cannot unpack snapshot {src}: {exc}") from exc
            unpacked = Path(tmp) / "index"
            if not (unpacked / "state.sqlite").is_file():
                raise LlmKbError(f"snapshot {src} holds no index (index/state.sqlite missing)")
            _check_pickles(unpacked)
            if occupied:
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
                target.rename(target.with_name(f"{target.name}.bak-{stamp}"))
            elif target.exists():
                target.rmdir()
            unpacked.rename(target)
    return manifest
