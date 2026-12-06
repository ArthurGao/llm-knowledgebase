#!/usr/bin/env bash
# check-wheel.sh <wheel> — K7's release check (design §16): install the wheel as a uv tool for a
# brand-new user (empty HOME, own tool dir, own port) and run what a first-time user runs: index a
# small KB, start serve, search through it, and list the tools over MCP stdio. Touches nothing of the
# real user's: no launchd agent, no client registration, a port of its own, everything in a temp dir.
# Needs uv and jq; Ollama with bge-m3 for the hybrid level (without it the check expects bm25).
set -euo pipefail

wheel="$(cd "$(dirname "${1:?usage: $0 <wheel>}")" && pwd)/$(basename "$1")"
port="${CHECK_PORT:-18770}"
work="$(mktemp -d "${TMPDIR:-/tmp}/llm-kb-wheel.XXXXXX")"
serve_pid=""
cleanup() {
  [[ -n "$serve_pid" ]] && kill "$serve_pid" 2>/dev/null && wait "$serve_pid" 2>/dev/null || true
  rm -rf "$work"
}
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; [[ -f "$work/serve.log" ]] && tail -20 "$work/serve.log" >&2; exit 1; }

uv_bin="$(command -v uv)" || { echo "uv is not on PATH" >&2; exit 2; }  # before PATH changes
cache="$(uv cache dir)" pydir="$(uv python dir)"  # reuse downloads; all installs go under $work
export HOME="$work/home" UV_TOOL_DIR="$work/tools" UV_TOOL_BIN_DIR="$work/bin" UV_CACHE_DIR="$cache" UV_PYTHON_INSTALL_DIR="$pydir"
export PATH="$UV_TOOL_BIN_DIR:/usr/bin:/bin" LLM_KB_CONFIG="$work/home/.config/llm-kb/config.toml"
mkdir -p "$HOME/.config/llm-kb" "$work/kb/notes"

echo "== install $(basename "$wheel") into an empty HOME"
"$uv_bin" tool install --quiet --python 3.12 "$wheel" || fail "uv tool install"
[[ "$(command -v llm-kb)" == "$UV_TOOL_BIN_DIR/llm-kb" ]] || fail "llm-kb not on the new PATH"
llm-kb --version

cat > "$work/kb/README.md" <<'MD'
# Team notes

Start here. Pages: [deploy](deploy.md).
MD
cat > "$work/kb/deploy.md" <<'MD'
# Deploy

## Staging

The staging database listens on port 6543 and is reset every Monday at 06:00.
MD
cat > "$LLM_KB_CONFIG" <<TOML
kb_root = "$work/kb"
index_dir = "$work/home/.local/share/llm-kb/index"

[local]
port = $port

[embedding]
tokenizer = ""  # no download: estimate chunk sizes from characters
TOML

echo "== index"
llm-kb index || fail "index"
echo "== serve on 127.0.0.1:$port"
llm-kb serve > "$work/serve.log" 2>&1 &
serve_pid=$!
for _ in $(seq 1 60); do
  curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
  kill -0 "$serve_pid" 2>/dev/null || fail "serve exited"
  sleep 0.5
done
curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null || fail "serve never answered /health"

echo "== search through serve"
out="$(llm-kb search "which port does the staging database use" --json)" || fail "search"
read -r level top < <(printf '%s' "$out" | jq -r '"\(.level) \(.hits[0].path):\(.hits[0].start_line)"')
echo "level $level, top hit $top"
[[ "$top" == deploy.md:* ]] || fail "top hit is not deploy.md: $top"
if curl -sf -m 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  [[ "$level" == "hybrid" ]] || fail "Ollama is up but the level is $level"
else
  [[ "$level" == "bm25" ]] || fail "no Ollama: expected bm25, got $level"
fi

echo "== Claude Code hook (threshold 0 here: any passage of the two-page KB fires)"
printf '\n[hook]\nenabled = true\nthreshold = 0.0\n' >> "$LLM_KB_CONFIG"
event='{"hook_event_name":"UserPromptSubmit","prompt":"which port does the staging database use"}'
injected="$(printf '%s' "$event" | llm-kb hook | jq -r '.hookSpecificOutput.additionalContext')"
if [[ "$level" == "hybrid" ]]; then
  [[ "$injected" == *"deploy.md:"* ]] || fail "the hook injected nothing for a KB question"
  echo "$injected" | head -2
else
  echo "(no Ollama: no similarity, the hook adds nothing; skipped)"
fi

echo "== MCP stdio: the tools a client sees"
tools="$(python3 - "$UV_TOOL_BIN_DIR/llm-kb" <<'PY'
import json, subprocess, sys
p = subprocess.Popen([sys.argv[1], "mcp", "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     text=True)
def send(msg):
    p.stdin.write(json.dumps(msg) + "\n"); p.stdin.flush()
def reply():
    while True:
        line = json.loads(p.stdout.readline())
        if "id" in line:
            return line
send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18",
      "capabilities": {}, "clientInfo": {"name": "check-wheel", "version": "0"}}})
reply()
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
print(" ".join(sorted(t["name"] for t in reply()["result"]["tools"])))
p.stdin.close(); p.wait(timeout=10)
PY
)" || fail "MCP stdio"
echo "$tools"
for t in kb_search kb_read kb_guidelines kb_note; do
  [[ " $tools " == *" $t "* ]] || fail "MCP tool $t missing"
done

echo "OK: the wheel installs and works on a clean user path"
