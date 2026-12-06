"""The `llm-kb` console script. `llm-kb [--config FILE] hook` runs on every Claude Code prompt,
so it goes straight to `llm_kb.hook` without importing the rest of the CLI (FastMCP, the index,
launchd): about half a second less per prompt. Everything else is `llm_kb.cli`."""

import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["hook"] or (len(args) == 3 and args[0] == "--config" and args[2] == "hook"):
        from llm_kb.hook import main as hook_main

        return hook_main(Path(args[1]) if len(args) == 3 else None)
    from llm_kb.cli import main as cli_main

    return cli_main(args)
