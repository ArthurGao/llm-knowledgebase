"""Watches the KB folder while `serve` runs (design §7.3): a change reaches the index within about a
second; the periodic reconcile catches anything a watch event missed."""

import sys
import threading
from pathlib import Path

from watchfiles import Change, watch

from llm_kb.service import KbService

CONFIG_NAMES = {".llm-kb.toml", ".gitignore"}


def _not_git(change: Change, path: str) -> bool:
    return "/.git/" not in path and not path.endswith("/.git")


def handle_batch(service: KbService, paths: set[str]) -> None:
    """One debounced batch of changed absolute paths."""
    rels = []
    for raw in paths:
        try:
            rels.append(Path(raw).resolve().relative_to(service.root).as_posix())
        except ValueError:
            continue  # outside the KB (a symlinked folder's target): not ours
    if any(Path(rel).name in CONFIG_NAMES for rel in rels):
        service.reload_kb_config()  # the rules changed: every file may be in or out now
        service.reconcile()
        return
    service.sync_changed(sorted(rels))


def watch_kb(
    service: KbService, *, debounce_ms: int = 500, stop: threading.Event | None = None
) -> None:
    for changes in watch(
        service.root,
        watch_filter=_not_git,
        debounce=debounce_ms,
        stop_event=stop,
        rust_timeout=1000,
        yield_on_timeout=False,
    ):
        try:
            handle_batch(service, {path for _, path in changes})
        except Exception as exc:  # one bad batch must not stop the watcher (the index goes stale)
            print(f"watch: {type(exc).__name__}: {exc}", file=sys.stderr)
