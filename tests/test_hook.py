"""The optional auto-retrieval hook (design §12, K7): Claude Code's UserPromptSubmit runs `llm-kb
hook`; passages go into the prompt's context only when the vector similarity says the KB knows."""

import io
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import DownEmbedder, MakeKb, running

from llm_kb import entry, hook
from llm_kb.auth import ensure_token
from llm_kb.config import HookSettings, MachineConfig
from llm_kb.hook import (
    CLAUDE_HOOK_TIMEOUT_S,
    SEARCH_S,
    TOKEN_CHECK_S,
    hook_output,
    search_serve,
    select,
    top_similarity,
)
from llm_kb.index import Index
from llm_kb.serve import build_app
from llm_kb.service import KbService

MachineCfg = Callable[..., MachineConfig]


def _hit(path: str, similarity: float | None, line: int = 3) -> dict[str, Any]:
    return {
        "path": path,
        "start_line": line,
        "end_line": line + 4,
        "heading_path": ["Ports", "Allocated"],
        "snippet": "8770 is the llm-kb local listener.",
        "score": 0.03,
        "fresh": True,
        "source": "index",
        "similarity": similarity,
    }


class FakeServe:
    def __init__(self, hits: list[dict[str, Any]] | Exception) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(args)
        if isinstance(self.hits, Exception):
            raise self.hits
        return {"level": "hybrid", "hits": self.hits}


SETTINGS = HookSettings(enabled=True, threshold=0.63, k=3)
PROMPT = {"hook_event_name": "UserPromptSubmit", "prompt": "which port does llm-kb serve use?"}


def test_passages_above_the_threshold_are_injected() -> None:
    serve = FakeServe([_hit("global/machine/ports.md", 0.71), _hit("projects/x/README.md", 0.40)])
    out = hook_output(PROMPT | {"cwd": "/repo"}, SETTINGS, serve)
    assert out is not None
    data = json.loads(out)
    assert data["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    context = data["hookSpecificOutput"]["additionalContext"]
    assert "global/machine/ports.md:3-7" in context and "8770 is the llm-kb" in context
    assert "projects/x/README.md" not in context  # below the threshold: left out
    assert serve.calls == [{"query": PROMPT["prompt"], "k": 3, "cwd": "/repo"}]


def test_nothing_when_the_best_passage_is_below_the_threshold() -> None:
    assert hook_output(PROMPT, SETTINGS, FakeServe([_hit("a.md", 0.62)])) is None


def test_nothing_from_grep_hits_which_have_no_similarity() -> None:
    assert hook_output(PROMPT, SETTINGS, FakeServe([_hit("a.md", None)])) is None


@pytest.mark.parametrize("prompt", ["/clear", "ok", "   ", "/review the diff please"])
def test_commands_and_tiny_prompts_never_search(prompt: str) -> None:
    serve = FakeServe([_hit("a.md", 0.99)])
    assert hook_output({"prompt": prompt}, SETTINGS, serve) is None
    assert serve.calls == []


def test_a_serve_failure_injects_nothing() -> None:
    assert hook_output(PROMPT, SETTINGS, FakeServe(TimeoutError("slow"))) is None


def test_disabled_hook_never_searches() -> None:
    serve = FakeServe([_hit("a.md", 0.99)])
    assert hook_output(PROMPT, SETTINGS.model_copy(update={"enabled": False}), serve) is None
    assert serve.calls == []


@pytest.mark.parametrize("stdin", [json.dumps(PROMPT), "not json"])
def test_hook_command_prints_nothing_and_succeeds_on_any_problem(
    stdin: str,
    machine_config: MachineCfg,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = machine_config(tmp_path).model_copy(update={"hook": SETTINGS})
    monkeypatch.setattr(hook, "load_machine_config", lambda path=None: cfg)
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    assert entry.main(["hook"]) == 0  # nothing listens on cfg's local port
    assert capsys.readouterr().out == ""


def test_a_prompt_not_worth_a_search_never_reads_the_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reads: list[Path | None] = []  # main swallows every exception: record, do not raise
    monkeypatch.setattr(hook, "load_machine_config", reads.append)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"prompt": "/clear"})))
    assert entry.main(["--config", "/nowhere.toml", "hook"]) == 0
    assert reads == []
    assert capsys.readouterr().out == ""


def test_the_hook_entry_imports_neither_the_cli_nor_fastmcp() -> None:
    # about half a second of imports on every prompt (measured 2026-12-06)
    code = (
        "import io, sys; sys.stdin = io.StringIO('{}'); from llm_kb import entry; "
        "entry.main(['hook']); "
        "print(sorted(m for m in ('llm_kb.cli', 'fastmcp', 'lite_rag') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_hook_end_to_end_through_a_running_serve(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"global/ports.md": "# Ports\n\n## Ports\n\n8770 is the llm-kb listener.\n"})
    cfg = machine_config(root)
    service = KbService(cfg, Index.open(cfg, embedder=embedder))
    service.reconcile()
    with running(build_app(service, token=ensure_token(cfg))) as url:
        port = int(url.rsplit(":", 1)[1])
        live = cfg.model_copy(update={"local": cfg.local.model_copy(update={"port": port})})
        settings = SETTINGS.model_copy(update={"threshold": -1.0})  # any similarity fires
        out = hook_output(PROMPT, settings, lambda args: search_serve(live, args))
    assert out is not None
    assert "global/ports.md:" in json.loads(out)["hookSpecificOutput"]["additionalContext"]


def test_select_keeps_only_hits_at_or_above_the_threshold() -> None:
    hits = [_hit("a.md", 0.7), _hit("b.md", 0.63), _hit("c.md", 0.62), _hit("d.md", None)]
    assert [h["path"] for h in select(hits, 0.63)] == ["a.md", "b.md"]
    assert top_similarity([None, 0.4, 0.6]) == 0.6
    assert top_similarity([None]) is None


def test_claude_code_waits_longer_than_the_hook_itself() -> None:
    assert CLAUDE_HOOK_TIMEOUT_S > TOKEN_CHECK_S + SEARCH_S
