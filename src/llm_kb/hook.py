"""The optional auto-retrieval hook (design §12, K7): Claude Code runs `llm-kb hook` on every prompt
(UserPromptSubmit). It asks `serve` for the top passages and hands the model those whose vector
similarity reaches the threshold: the evaluation found that signal separates KB questions from other
prompts, where the fused hybrid score does not. A hook may never get in the way: no answer, a slow
serve, a command or a tiny prompt all mean it prints nothing.

It runs once per prompt, so this module stays light: no MCP client, no index; `llm_kb.entry` routes
`llm-kb hook` here before the rest of the CLI is imported."""

import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

from llm_kb.auth import local_url, verified_token
from llm_kb.config import HookSettings, MachineConfig, load_machine_config

MIN_PROMPT_CHARS = 12  # "ok", "go on", "yes do it": nothing to look up
TOKEN_CHECK_S, SEARCH_S = 1.0, 2.0  # the hook's own budget: it gives up after about 3 s
CLAUDE_HOOK_TIMEOUT_S = 5  # written into Claude Code's settings; above the hook's own budget

Serve = Callable[[dict[str, Any]], dict[str, Any]]


def prompt_to_search(payload: object) -> str | None:
    """The prompt worth a search, or None for a command, a tiny prompt or a payload without one."""
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if not isinstance(prompt, str):
        return None
    prompt = prompt.strip()
    return None if len(prompt) < MIN_PROMPT_CHARS or prompt.startswith("/") else prompt


def select(hits: Iterable[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    """The hits the hook injects: those whose vector similarity reaches the threshold (bm25 and grep
    hits have none). The evaluation measures this same rule (`llm_kb.evaluate`)."""
    return [
        h for h in hits if isinstance(h.get("similarity"), float) and h["similarity"] >= threshold
    ]


def top_similarity(similarities: Iterable[float | None]) -> float | None:
    """The best vector similarity, or None when no hit has one."""
    return max((s for s in similarities if s is not None), default=None)


def hook_output(payload: dict[str, Any], settings: HookSettings, serve: Serve) -> str | None:
    """The hook's JSON answer for Claude Code, or None to add nothing. `serve` runs a search."""
    prompt = prompt_to_search(payload)
    if not settings.enabled or prompt is None:
        return None
    args: dict[str, Any] = {"query": prompt, "k": settings.k}
    if isinstance(payload.get("cwd"), str):
        args["cwd"] = payload["cwd"]  # the project boost, as for kb_search itself
    try:
        chosen = select(serve(args)["hits"], settings.threshold)
    except Exception:  # serve down, slow or refusing: the prompt goes on without passages
        return None
    if not chosen:
        return None
    lines = [
        "From the owner's knowledge base (llm-kb, auto-retrieved; read the lines with kb_read "
        "before relying on them):"
    ]
    for h in chosen:
        heading = " > ".join(h.get("heading_path") or [])
        where = f"{h['path']}:{h['start_line']}-{h['end_line']}"
        lines.append(f"- {where}{f' ({heading})' if heading else ''}")
        lines.append("  " + " ".join(str(h.get("snippet", "")).split()))
    output = {"hookEventName": "UserPromptSubmit", "additionalContext": "\n".join(lines)}
    return json.dumps({"hookSpecificOutput": output}, ensure_ascii=False)


def search_serve(cfg: MachineConfig, args: dict[str, Any]) -> dict[str, Any]:
    """One search on the running serve over its plain `/search` route (no MCP session to set up)."""
    token = verified_token(cfg, timeout_s=TOKEN_CHECK_S)
    resp = httpx.post(
        f"{local_url(cfg)}/search",
        json=args,
        headers={"Authorization": f"Bearer {token}"},
        timeout=SEARCH_S,
    )
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    return data


def main(config: Path | None = None) -> int:
    """`llm-kb hook`. Always exits 0 and prints nothing on any problem: exit 2 would block the
    owner's prompt. A prompt not worth a search returns before the config is even read."""
    try:
        payload = json.loads(sys.stdin.read())
        if prompt_to_search(payload) is None:
            return 0
        cfg = load_machine_config(config)
        out = hook_output(payload, cfg.hook, lambda args: search_serve(cfg, args))
    except Exception:
        return 0
    if out is not None:
        print(out)
    return 0
