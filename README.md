# llm-knowledgebase

Any folder of Markdown files as a knowledge base that every AI client can search, read and write over
MCP. The files stay the only source of truth; `llm-kb` keeps a derived, rebuildable index (hybrid
semantic + BM25 retrieval through [lite-rag](https://github.com/ArthurGao/lite-rag)) and returns
sections — path, line range, heading path — instead of whole files. Local agents (Claude Code, Codex,
Claude Desktop) connect over stdio; hosted clients (claude.ai web and mobile) over HTTPS through a
tunnel. The server never calls an LLM: the client's own model answers.

Status: **0.1.0**, the first release. Built and used daily on one Mac; the design and every decision
behind it are in [`docs/llm-knowledgebase-design.md`](docs/llm-knowledgebase-design.md).

## What you need

- [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12) and git.
- [Ollama](https://ollama.com) with `ollama pull bge-m3:567m`: indexing embeds every section. While
  it is down, search keeps answering — BM25 over what is indexed, grep over files not yet indexed
  (`llm-kb status` lists them as pending) — and the index catches up when it is back.
- macOS for the login service (`llm-kb service`) and the Claude Desktop registration; elsewhere run
  `llm-kb serve` under your own supervisor.

## Install

```sh
uv tool install https://github.com/ArthurGao/llm-knowledgebase/releases/download/v0.1.0/llm_knowledgebase-0.1.0-py3-none-any.whl
llm-kb --version
```

## Set up

1. **Describe the machine** in `~/.config/llm-kb/config.toml` (or `$LLM_KB_CONFIG`):

   ```toml
   kb_root = "~/notes"                         # the folder of Markdown
   index_dir = "~/.local/share/llm-kb/index"   # derived; delete it any time and re-index

   # Optional: repositories of a project. An agent working inside one gets that project's pages first.
   [[projects]]
   name = "shop"                               # pages under projects/shop/ in the KB
   paths = ["~/code/shop"]
   ```

   Everything else has a default (local port 8770, Ollama on its default URL, k = 5).

2. **Describe the KB** (optional) in `.llm-kb.toml` at its root, committed with it: which files
   count, how paths map to scopes, where `kb_note` writes, what hosted clients may not read or write.
   Without one, every `*.md` is content and nothing is denied. The full schema is in the design, §6.1.

3. **Index, start, register:**

   ```sh
   llm-kb index                # first build; serve keeps it fresh afterwards (file watcher)
   llm-kb service install      # macOS: serve now and at every login (log ~/Library/Logs/llm-kb/)
   llm-kb mode search          # register the `kb` MCP server with Claude Code, Codex, Claude Desktop
   ```

   Restart Claude Desktop afterwards. A client now has `kb_search`, `kb_read`, `kb_list`,
   `kb_guidelines` and the write tools (`kb_note`, `kb_edit`, `kb_create`, `kb_delete` for notes).
   Tell your agents to use it, e.g. one line in `~/.claude/CLAUDE.md`: *"If `kb_search` is available,
   search the knowledge base with it first."*

4. **Check:** `llm-kb status` (index, pending files, embedder) and `llm-kb search "a question"`.

## Every day

- Edit the Markdown as you always did; the index follows within seconds. Git stays yours: `llm-kb`
  never commits.
- Writes by agents are journaled: `llm-kb writes` lists the ones not yet committed, for review.
  `kb_delete` keeps a copy in `trash/` beside the index.
- `llm-kb mode files` unregisters the server everywhere: agents go back to reading the files.
  `llm-kb service uninstall` stops serve; `rm -rf ~/.local/share/llm-kb` removes everything else.

## Optional: auto-retrieval in Claude Code

A `UserPromptSubmit` hook puts the best-matching passages into the prompt's context before Claude
answers, so it need not decide to search. Off by default. It injects only the passages whose vector
similarity reaches `threshold`: on the author's KB (35 questions, 15 unrelated prompts, bge-m3),
0.63 injected nothing for any unrelated prompt and put the answer in front of Claude for 29% of
the KB questions (Claude still has `kb_search` for the rest). It adds about 0.2 s to a prompt and
never blocks one: when serve is slow or down it adds nothing.

```toml
[hook]
enabled = true
threshold = 0.63   # tune for your KB with `llm-kb eval` (from a clone: uv run llm-kb eval ...)
k = 3
```

Then `llm-kb mode search` again: it adds `llm-kb hook` to `~/.claude/settings.json` beside any hooks
you have (a backup is kept); `enabled = false` or `mode files` removes it.

## Optional: claude.ai on the web and phone

Hosted clients reach the KB through a second listener and a tunnel you run (ngrok's free static
domain or a Cloudflare named tunnel). They are bound by `.llm-kb.toml`'s `[remote]` deny lists.

```toml
[remote]
enabled = true
public_url = "https://<your-domain>"
tunnel = ["ngrok", "http", "--log=stdout", "--url=<your-domain>", "8771"]   # kept running at login
```

`llm-kb service install` again starts the listener and the tunnel. In claude.ai, add a custom
connector with the URL `https://<your-domain>/mcp`, sign-in method **API key**, and paste what
`llm-kb remote-token` prints (run it yourself; never paste the token into a chat). For clients that
need OAuth, `remote.auth = "oauth"` signs in through a GitHub OAuth app and admits only the GitHub
account ids in `remote.oauth.allowed_github_ids` (design §10).

## Commands

| Command | Does |
| --- | --- |
| `llm-kb index` | bring the index up to date with the files |
| `llm-kb serve` | hold the index and answer clients on 127.0.0.1 (what the service runs) |
| `llm-kb service install \| uninstall \| status` | serve (and the tunnel) at login, macOS |
| `llm-kb mode search \| files` | register or remove the MCP server (and the hook) in the clients |
| `llm-kb search` / `read` / `status` | the same answers from a terminal |
| `llm-kb writes` | agent writes not yet committed |
| `llm-kb snapshot export \| import` | move an index to another machine |
| `llm-kb remote-token` | the hosted clients' bearer |
| `llm-kb hook` | the Claude Code hook (reads the hook event on stdin) |

## Develop

```sh
uv sync && uv run ruff check && uv run mypy && uv run pytest
uv build && deploy/release/check-wheel.sh dist/llm_knowledgebase-*.whl   # install check, clean HOME
```

Licence: Apache-2.0.
