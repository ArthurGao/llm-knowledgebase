"""The `llm-kb` command (design §11): serve, index, search, read, status. Exit codes: 0 ok, 1 verify
found differences, 2 bad input or configuration, 3 path refused."""

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from shutil import which
from typing import Any

import anyio
from fastmcp.exceptions import ToolError

from llm_kb import __version__
from llm_kb.auth import local_url
from llm_kb.config import (
    MachineConfig,
    load_kb_config,
    load_machine_config,
    machine_config_path,
)
from llm_kb.errors import IndexBusy, LlmKbError, PathRefused, ServeUnavailable
from llm_kb.hook import main as hook_main
from llm_kb.index import Index, index_lock
from llm_kb.launchd import (
    AGENTS_DIR,
    LOG_DIR,
    install,
    install_tunnel,
    status,
    uninstall,
    uninstall_tunnel,
)
from llm_kb.mode import CLAUDE_SETTINGS, DESKTOP_CONFIG, default_exe, run_command, set_mode
from llm_kb.read import read_lines
from llm_kb.remote import remote_token
from llm_kb.serve import fetch_status, run_serve
from llm_kb.service import KbService, journal_path
from llm_kb.snapshot import export_snapshot, import_snapshot
from llm_kb.stdio_front import build_front, call_serve
from llm_kb.write import uncommitted_writes

CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
mode_runner = run_command  # tests replace the client CLIs here


def eval_counter(tokenizer: Path | None) -> Callable[[str], int]:
    """The fixed tokenizer `llm-kb eval` counts with (tests replace it: no model files in CI)."""
    from llm_kb.evaluate import counter_from, default_counter

    return default_counter() if tokenizer is None else counter_from(tokenizer)


SERVE_RUNNING = "llm-kb serve is running (it keeps the index current); stop it first"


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
    sub.add_parser("serve", help="hold the index and answer MCP clients on 127.0.0.1 (§5)")
    sv = sub.add_parser("service", help="start serve at login with launchd (macOS)")
    sv.add_argument("action", choices=["install", "uninstall", "status"])
    mo = sub.add_parser("mode", help="register (search) or remove (files) the kb MCP server (§15)")
    mo.add_argument("mode", choices=["search", "files"])
    m = sub.add_parser("mcp", help="the MCP server a client starts; forwards to serve (§5)")
    m.add_argument("--stdio", action="store_true", required=True, help="speak MCP on stdin/stdout")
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
    ev = sub.add_parser("eval", help="measure retrieval on a golden set (§14; the eval extra)")
    ev.add_argument("golden", type=Path, help="JSONL: id, question, file, evidence, kind, project")
    ev.add_argument("--modes", default="files,grep,bm25,hybrid")
    ev.add_argument("--negatives", type=Path, help="prompts the KB cannot answer, one per line")
    ev.add_argument("--runs", type=Path, help="lite-eval runs (default: eval/ beside the index)")
    ev.add_argument("--tokenizer", type=Path, help="tokenizer.json (default: bge-m3's, cached)")
    ev.add_argument("--out", type=Path, help="also write the report to this file")
    sub.add_parser("writes", help="tool writes not yet committed, for review (§9)")
    sub.add_parser(
        "hook", help="Claude Code UserPromptSubmit hook: KB passages for the prompt (§12; stdin)"
    )
    sub.add_parser(
        "remote-token", help="print the remote listener's bearer (for the connector's auth header)"
    )
    snap = sub.add_parser("snapshot", help="move an index between machines (design §7.7)")
    snap.add_argument("action", choices=["export", "import"])
    snap.add_argument("file", type=Path)
    snap.add_argument("--force", action="store_true", help="import: move a non-empty index aside")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd == "hook":  # `llm_kb.entry` normally gets here first, without this module
        return hook_main(args.config)
    try:
        cfg = load_machine_config(args.config)
        if args.cmd == "serve":
            return run_serve(cfg)
        if args.cmd == "service":
            print("\n".join(_service(args.action, cfg, machine_config_path(args.config))))
            return 0
        if args.cmd == "mode":
            exe = default_exe(which) if args.mode == "search" else "llm-kb"
            lines = set_mode(
                args.mode,
                cfg_path=machine_config_path(args.config),
                exe=exe,
                desktop_config=DESKTOP_CONFIG,
                run=mode_runner,
                claude_settings=CLAUDE_SETTINGS,
                hook=cfg.hook.enabled,
            )
            print("\n".join([*lines, f"mode {args.mode}"]))
            return 0
        if args.cmd == "mcp":
            build_front(cfg).run(transport="stdio", show_banner=False)
            return 0
        if args.cmd == "eval":
            return _eval(args, cfg)
        if args.cmd == "remote-token":
            print(remote_token(cfg))
            return 0
        if args.cmd == "writes":
            for e in uncommitted_writes(cfg.kb_root, journal_path(cfg)):
                who = f"{e['client'] or 'unknown'}, {e['listener']}"
                line = f"{e['time']}  {e['tool']}  {e['path']}  {e['reason']}  ({who})"
                print(_printable(line))
            return 0
        kb_cfg = load_kb_config(cfg.kb_root)
        if args.cmd == "read":
            res = read_lines(
                cfg.kb_root, kb_cfg, args.path, args.start, args.end, remote=args.remote
            )
            print(res.text)
            return 0
        if args.cmd == "search" and not args.remote:
            served = _from_serve(cfg, "kb_search", _search_args(args))
            if served is not None:
                _print_search(served, args.json)
                return 0
        if args.cmd == "status" and not args.fix:
            info = fetch_status(cfg, verify=args.verify)
            if info is not None:
                return _print_status(info | {"serve": local_url(cfg)}, args.json)
        if args.cmd == "snapshot" and args.action == "export":
            with index_lock(cfg.index_dir):
                m = export_snapshot(cfg, args.file)
            print(f"exported {m.files} files (kb {m.kb_head or 'not git'}) to {args.file}")
            return 0
        if args.cmd == "snapshot":
            with index_lock(cfg.index_dir):
                m = import_snapshot(cfg, args.file, force=args.force)
            print(f"imported {m.files} files from {m.created_at} (kb {m.kb_head or 'not git'})")
        service = _open_service(cfg)
        try:
            if args.cmd in ("index", "snapshot"):  # after an import: re-embed what changed
                rep = service.reconcile()
                print(
                    f"upserted {rep.upserted}, deleted {rep.deleted}, skipped {rep.skipped},"
                    f" pending {len(rep.transient)}"
                )
                for path, error in rep.transient:
                    print(f"  pending {path}: {error}")
                return 0
            if args.cmd == "search":
                result = service.search(
                    args.query, args.project, args.scope, args.k, os.getcwd(), remote=args.remote
                )
                _print_search(result, args.json)
                return 0
            if args.verify and args.fix:
                service.reconcile()
                service.syncer.prune(service.index.doc_ids())  # type: ignore[union-attr]
            return _print_status(service.status(verify=args.verify), args.json)
        finally:
            service.close()
    except IndexBusy as exc:
        print(f"{SERVE_RUNNING}\n  ({exc})", file=sys.stderr)
        return 2
    except LlmKbError as exc:
        print(f"llm-kb: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, PathRefused) else 2
    except OSError as exc:  # a file the command was pointed at: missing, unreadable, ...
        print(f"llm-kb: {exc}", file=sys.stderr)
        return 2


def _eval(args: argparse.Namespace, cfg: MachineConfig) -> int:
    """On an index of its own beside serve's (serve keeps that one locked), brought up to date
    first: the golden set is measured against the files as they are now."""
    try:
        from llm_kb.evaluate import evaluate, load_golden, report
    except ImportError as exc:
        raise LlmKbError(f"llm-kb eval needs the eval extra ({exc.name} is missing)") from exc
    count = eval_counter(args.tokenizer)
    eval_cfg = cfg.model_copy(update={"index_dir": cfg.index_dir.with_name("eval-index")})
    service = _open_service(eval_cfg)
    try:
        service.reconcile()
        questions = load_golden(args.golden, service.root, service.kb_cfg)
        negatives = (
            [line for line in args.negatives.read_text("utf-8").splitlines() if line.strip()]
            if args.negatives
            else []
        )
        runs = args.runs or cfg.index_dir.with_name("eval")
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        name = re.sub(r"[^a-z0-9._-]+", "-", args.golden.stem.lower()).strip("-.") or "golden"
        results = evaluate(service, questions, modes=modes, runs=runs, count=count, name=name)
        text = report(results, service, negatives)
    finally:
        service.close()
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


def _printable(text: str) -> str:
    """Client-supplied text with control characters escaped: a reason or client name must not
    drive the owner's terminal (escape sequences)."""
    return CONTROL.sub(lambda m: repr(m.group())[1:-1], text)


def _service(action: str, cfg: MachineConfig, cfg_path: Path) -> list[str]:
    """serve's agent, and the tunnel's when the remote listener is enabled with a tunnel."""
    tunnel = cfg.remote.tunnel if cfg.remote.enabled else []
    if action == "install":
        exe = default_exe(which)
        lines = [
            install(
                exe=exe,
                config_path=cfg_path.resolve(),
                agents_dir=AGENTS_DIR,
                log_dir=LOG_DIR,
                run=mode_runner,
            )
        ]
        if tunnel:
            lines.append(
                install_tunnel(
                    tunnel, agents_dir=AGENTS_DIR, log_dir=LOG_DIR, run=mode_runner, which=which
                )
            )
        return lines
    if action == "uninstall":
        return [
            uninstall(agents_dir=AGENTS_DIR, run=mode_runner),
            uninstall_tunnel(agents_dir=AGENTS_DIR, run=mode_runner),
        ]
    return status(cfg, agents_dir=AGENTS_DIR, run=mode_runner)


def _search_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "query": args.query,
        "k": args.k,
        "project": args.project,
        "scope": args.scope,
        "cwd": os.getcwd(),
    }


def _from_serve(cfg: MachineConfig, tool: str, tool_args: dict[str, Any]) -> dict[str, Any] | None:
    """`serve`'s answer, or None when it is not running (the command then runs in-process)."""
    try:
        return anyio.run(lambda: call_serve(cfg, tool, tool_args))
    except ToolError as exc:
        raise LlmKbError(str(exc)) from exc
    except ServeUnavailable:
        return None


def _open_service(cfg: MachineConfig) -> KbService:
    index = open_index(cfg)
    try:
        return KbService(cfg, index)
    except BaseException:
        index.close()
        raise


def _print_search(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False))
        return
    for h in result["hits"]:
        where = " > ".join(h["heading_path"])
        freshness = "fresh" if h["fresh"] else "not indexed"
        span = f"{h['path']}:{h['start_line']}-{h['end_line']}"
        print(f"{span}  {where}  ({result['level']}, {freshness})")
        print("    " + h["snippet"].replace("\n", "\n    "))


def _print_status(info: dict[str, Any], as_json: bool) -> int:
    """Prints a status (in-process or `serve`'s); exit 1 when a verify found differences."""
    report = info.get("verify")
    if as_json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        if "serve" in info:
            print(f"serve {info['serve']}")
        print(f"kb_root {info['kb_root']}\nindex_dir {info['index_dir']}")
        print(f"indexed {info['indexed']}, pending {len(info['pending'])}")
        for p in info["pending"]:
            print(f"  pending {p['path']}: {p['error']}")
        print(f"embedder: {info['embedder']}")
        if report is not None:
            print(
                f"verify: {'ok' if report['ok'] else 'DIFFERENCES'} — in_sync {report['in_sync']},"
                f" stale {report['stale']}, missing {report['missing']},"
                f" orphaned {report['orphaned']}"
            )
    return 0 if report is None or report["ok"] else 1
