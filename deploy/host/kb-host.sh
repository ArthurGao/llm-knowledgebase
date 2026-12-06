#!/usr/bin/env bash
# kb-host.sh up | down | status — host the knowledge base on this Mac (design §11).
# up:     launchd agents for `llm-kb serve` (local + remote listener) and, when the machine config
#         enables the remote listener with `remote.tunnel`, the tunnel; both start at every login.
# down:   stop and remove both agents (the index and the KB are left alone).
# status: both agents, both listeners, the index and the embedder (Ollama).
set -euo pipefail

llm_kb() { command -v llm-kb >/dev/null || { echo "llm-kb is not on PATH (uv tool install …)" >&2; exit 2; }; llm-kb "$@"; }

case "${1:-}" in
  up)
    llm_kb service install
    ;;
  down)
    llm_kb service uninstall
    ;;
  status)
    llm_kb service status
    llm_kb status | sed -n '1,6p'
    if curl -sf -m 3 http://127.0.0.1:11434/api/version >/dev/null; then
      echo "ollama: up"
    else
      echo "ollama: not answering on 127.0.0.1:11434 (search falls back to bm25)"
    fi
    ;;
  *)
    echo "usage: $0 up | down | status" >&2
    exit 2
    ;;
esac
