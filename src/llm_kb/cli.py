"""The `llm-kb` command (design §11): index, search, read, status. Exit codes: 0 ok, 1 verify
found differences, 2 bad input or configuration, 3 path refused."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from llm_kb import __version__
from llm_kb.config import MachineConfig, load_kb_config, load_machine_config
from llm_kb.errors import LlmKbError, PathRefused
from llm_kb.index import Index
from llm_kb.read import read_lines
from llm_kb.search import Searcher
from llm_kb.snapshot import export_snapshot, import_snapshot
from llm_kb.state import StateDB
from llm_kb.sync import Syncer, VerifyReport


def open_index(cfg: MachineConfig) -> Index:
    """The index for `cfg` (tests replace this to inject a fake embedder)."""
    return Index.open(cfg)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-kb", description="Markdown knowledge base over MCP")
    p.add_argument(
        "--config",
        type=Path,
        help="machine config (default: $LLM_KB_CONFIG or ~/.config/llm-kb/config.toml)",
    )
    p.add_argument("--version", action="version", version=f"llm-kb {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="bring the index up to date with the files")
    s = sub.add_parser("search", help="search the knowledge base")
    s.add_argument("query")
    s.add_argument("--k", type=int)
    s.add_argument("--project")
    s.add_argument("--scope")
    s.add_argument("--remote", action="store_true", help="apply the remote visibility rules")
    s.add_argument("--json", action="store_true")
    r = sub.add_parser("read", help="print lines of a KB file")
    r.add_argument("path")
    r.add_argument("--start", type=int)
    r.add_argument("--end", type=int)
    r.add_argument("--remote", action="store_true")
    st = sub.add_parser("status", help="index health")
    st.add_argument("--json", action="store_true")
    st.add_argument("--verify", action="store_true", help="compare files, state and index (§7.6)")
    st.add_argument(
        "--fix", action="store_true", help="with --verify: reconcile, then verify again"
    )
    snap = sub.add_parser("snapshot", help="move an index between machines (design §7.7)")
    snap.add_argument("action", choices=["export", "import"])
    snap.add_argument("file", type=Path)
    snap.add_argument("--force", action="store_true", help="import: move a non-empty index aside")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cfg = load_machine_config(args.config)
        kb_cfg = load_kb_config(cfg.kb_root)
        if args.cmd == "read":
            res = read_lines(
                cfg.kb_root, kb_cfg, args.path, args.start, args.end, remote=args.remote
            )
            print(res.text)
            return 0
        if args.cmd == "snapshot" and args.action == "export":
            m = export_snapshot(cfg, args.file)
            print(f"exported {m.files} files (kb {m.kb_head or 'not git'}) to {args.file}")
            return 0
        if args.cmd == "snapshot":
            m = import_snapshot(cfg, args.file, force=args.force)
            print(f"imported {m.files} files from {m.created_at} (kb {m.kb_head or 'not git'})")
        index = open_index(cfg)
        try:
            state = StateDB(cfg.index_dir / "state.sqlite")
            syncer = Syncer(cfg.kb_root, kb_cfg, state, index)
            if args.cmd in ("index", "snapshot"):  # after an import: re-embed what changed
                rep = syncer.reconcile()
                print(
                    f"upserted {rep.upserted}, deleted {rep.deleted}, skipped {rep.skipped},"
                    f" pending {len(rep.transient)}"
                )
                for path, error in rep.transient:
                    print(f"  pending {path}: {error}")
                return 0
            if args.cmd == "search":
                result = Searcher(cfg.kb_root, kb_cfg, cfg, state, index).search(
                    args.query, k=args.k, project=args.project, scope=args.scope, remote=args.remote
                )
                if args.json:
                    print(json.dumps(asdict(result), ensure_ascii=False))
                else:
                    for h in result.hits:
                        where = " > ".join(h.heading_path)
                        freshness = "fresh" if h.fresh else "not indexed"
                        span = f"{h.path}:{h.start_line}-{h.end_line}"
                        print(f"{span}  {where}  ({result.level}, {freshness})")
                        print("    " + h.snippet.replace("\n", "\n    "))
                return 0
            return _status(args, cfg, syncer, index)
        finally:
            index.close()
    except LlmKbError as exc:
        print(f"llm-kb: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, PathRefused) else 2
    except OSError as exc:  # a file the command was pointed at: missing, unreadable, ...
        print(f"llm-kb: {exc}", file=sys.stderr)
        return 2


def _status(args: argparse.Namespace, cfg: MachineConfig, syncer: Syncer, index: Index) -> int:
    pending = syncer.state.pending()
    info: dict[str, object] = {
        "kb_root": str(cfg.kb_root),
        "index_dir": str(cfg.index_dir),
        "indexed": syncer.state.indexed_count(),
        "pending": [{"path": s.path, "error": s.error} for s in pending],
        "embedder": "reachable" if index.embedder_reachable() else "unreachable",
    }
    report: VerifyReport | None = None
    if args.verify:
        if args.fix:
            syncer.reconcile()
            syncer.prune(index.doc_ids())
        report = syncer.verify(index.doc_ids())
        info["verify"] = asdict(report) | {"ok": report.ok}
    if args.json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        print(f"kb_root {info['kb_root']}\nindex_dir {info['index_dir']}")
        print(f"indexed {info['indexed']}, pending {len(pending)}")
        for s in pending:
            print(f"  pending {s.path}: {s.error}")
        print(f"embedder: {info['embedder']}")
        if report is not None:
            print(
                f"verify: {'ok' if report.ok else 'DIFFERENCES'} — in_sync {report.in_sync},"
                f" stale {report.stale}, missing {report.missing}, orphaned {report.orphaned}"
            )
    return 0 if report is None or report.ok else 1
