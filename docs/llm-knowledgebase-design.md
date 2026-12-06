# llm-knowledgebase — Design

Status: approved for planning, 2026-12-05; builder review and Codex review applied. Package
`llm_kb`, CLI `llm-kb`. Repo `~/Code/AI/lite-ai/llm-knowledgebase` (GitHub
`ArthurGao/llm-knowledgebase`, public, Apache-2.0 — confirmed by the owner 2026-12-05). Owner-specific
material (eval set, hostname, adoption details) lives in the owner's KB, never in this repo.

## 1. Intent

A knowledge base kept as Markdown files is good for people and git, and expensive for AI clients: an
agent finds things by reading index pages and whole files (4–6k tokens each), and keyword search misses
synonyms and mixed Chinese / English wording. Clients that cannot read the files at all (Claude on the
web and phone, ChatGPT) cannot use the KB.

llm-knowledgebase is a **generic** tool that turns any folder of Markdown files into a knowledge base
every AI client can search, read and (with limits) write, over MCP:

- **The files stay the only source of truth.** The tool keeps a derived index (deletable, rebuildable)
  and never changes how the KB is organised.
- **Search returns sections, not files**: path, line range, heading path, a short snippet. The client
  then reads just that range.
- **One server, every client**: local agents (Claude Code, Codex, Claude Desktop, Gemini CLI) over
  stdio; hosted clients (claude.ai web, Claude mobile, ChatGPT web, later others) over HTTPS.
- **Nothing about one owner's KB is built in.** A KB describes itself in `.llm-kb.toml` at its root;
  a machine describes its deployment in `~/.config/llm-kb/config.toml`.

The first user is the owner's KB (`~/Docs/Knowledgebase`, git, ~470 Markdown files, ~4.8 MB); §15
records how it adopts the tool.

## 2. Goals, non-goals, anti-goals

Goals
1. Local Claude Code, Codex and Claude Desktop search the KB through one MCP server; Claude web / mobile
   reach the same server through a tunnel; ChatGPT can, where its plan allows (§3).
2. Section-level hybrid retrieval (semantic + BM25), cross-language (zh / en), over global and per-project
   material in one index with filters.
3. Hosted clients can write: edit a page, create a page, drop a note into an inbox. Writes land in the
   working tree uncommitted; committing stays a human decision.
4. Switchable and reversible: a local "files" mode that is exactly today's behaviour, one command away.
5. Generic: any user, any folder of Markdown, git optional; embedding backend and auth are configuration.
6. Server-enforced visibility: some areas are local-only, some are never indexed.

Non-goals
- Answer generation. The server retrieves; the client's own model answers. No LLM calls server-side.
- A Markdown editor or KB browser UI (§13).
- Multiple KBs per server instance (run one instance per KB).
- Automatic `git commit`, `git push` or `git pull`.
- Non-Markdown sources (PDF, Office) in v1.

Anti-goals (a failure even if everything "works")
- Damaging or reorganising the existing KB, or making it depend on the tool to be usable.
- A stale index answering with content the files no longer hold, without saying so.
- A hosted client reading local-only material, or any client reading a gitignored secrets file.
- A prompt-injected hosted client silently rewriting the KB (agent instruction files above all).

## 3. Constraints (verified 2026-12-05 against vendor docs)

| Client | How it connects | Auth it accepts | Limits |
| --- | --- | --- | --- |
| Claude Code / Codex / Claude Desktop / Gemini CLI | local stdio (or local HTTP) | none needed | — |
| claude.ai web, Claude Desktop (connector), Claude iOS / Android | from Anthropic's cloud to a public HTTPS URL, **port 443 only** | OAuth (DCR, CIMD), static header (`Authorization` bearer), or none | Custom connectors on Free (1) / Pro / Max / Ultra / Team / Enterprise; added on web or desktop, used on every client of the account. Callback `https://claude.ai/api/mcp/auth_callback`, PKCE S256. Anthropic's own MCP tunnels are Enterprise-only, so a tunnel of our own is needed |
| ChatGPT | from OpenAI's servers to a public HTTPS URL; SSE or streamable HTTP | **OAuth or none only** (no API key / bearer); PKCE S256 required; protected-resource metadata; CIMD or DCR | **Web only — not the mobile app.** Full MCP (write tools) only on Business / Enterprise / Edu; Pro read/fetch only; Plus not listed. Tools without `readOnlyHint` count as writes and need confirmation |

Consequences: the owner (ChatGPT Plus) gets Claude everywhere and no ChatGPT for now; OAuth is built
(for ChatGPT on other plans, and future clients) but off by default; a public hostname on 443 is
required for every hosted client. Sources: support.claude.com/en/articles/11175166,
claude.com/docs/connectors/building/authentication, help.openai.com/en/articles/12584461,
developers.openai.com/api/docs/guides/developer-mode, developers.openai.com/apps-sdk/build/auth.

Other constraints
- Retrieval uses **lite-rag**, pinned by commit (Chroma + SQLite embedded backend, extra `chroma`).
  Verified in lite-rag `1b11598`: `MarkdownChunker` never crosses a heading and records `heading_path`;
  `Hit` carries exact `start` / `end` character offsets; `upsert_text(kb, doc_id, …)` skips unchanged
  content by hash; `delete(kb, doc_id)`.
- `upsert_text` embeds before writing: if the embedder is down, the document is not written at all
  (BM25 included). The tool must cover that gap itself (§7.3); changing lite-rag is out of scope.
- The Chroma embedded store must be opened by one process only. Exactly one long-running process owns
  the index (§5).
- Default embedder: Ollama `bge-m3` (measured in lite-rag: cross-language hit@1 1.00 on its 24-question
  set). Ollama keeps a model loaded ~5 minutes after use, then unloads it.

## 4. Approaches

| | Approach | Trade-off | |
| --- | --- | --- | --- |
| A | New thin repo: sync + lite-rag + MCP (stdio and HTTP) + write checks + pluggable auth | One more repo; single purpose, files-are-truth model fits exactly | **chosen** |
| B | Reuse llm-steward (has MCP over HTTP + stdio, auth, lite-rag provider) | Built for governed team knowledge: PostgreSQL, worker, review queue; content lives in engines, not files; API-key auth that ChatGPT refuses | rejected |
| C | Add `literag mcp` to lite-rag | Puts git, line numbers, tunnels and OAuth into a learning library meant to stay generic RAG | rejected |

## 5. Architecture

```
KB folder (Markdown, optionally git)        ← source of truth, untouched except by explicit writes
   │ watch + reconcile
   ▼
llm-kb serve   — the only long-running process; the only one that opens the index
   ├─ sync      file enumeration → hash compare → lite-rag upsert/delete; pending list (§7.3)
   ├─ search    lite-rag hybrid / bm25, project boost, pending-file grep merge, visibility filter
   ├─ write     kb_edit / kb_create / kb_note: checks, atomic write, journal, immediate re-sync
   ├─ local listener   127.0.0.1:<local_port>  — local token, full visibility, local policy
   └─ remote listener  127.0.0.1:<remote_port> — auth required, remote policy; the tunnel points here
   │
   ├── llm-kb mcp --stdio   (spawned per session by local clients; forwards to the local listener;
   │                         if serve is down, answers from the files with grep — never fails)
   ├── llm-kb search|read   (CLI, same forwarding and fallback; used by hooks and scripts)
   └── tunnel (cloudflared or any reverse proxy, not part of the tool) → https://<host>/mcp
```

Why two listeners: a tunnel daemon connects from 127.0.0.1 too, so a request's source address cannot
tell local from remote. Policy is chosen by the listener a request arrived on, never by headers or
addresses.

Local listener hardening: bind 127.0.0.1 only; reject requests whose `Host` is not a loopback name and
any request carrying an `Origin` header (blocks DNS-rebinding and browser pages). Added 2026-12-05
(owner, after a security review: any local user can reach 127.0.0.1, and anything can take the port
first): `serve` creates a random token in `serve.token` beside the index (mode 0600) and refuses
`/mcp` and `/status` without `Authorization: Bearer <token>`; `/health` and `/auth` stay open. A client
first asks `/auth?nonce=<random>` and sends the token only when the answer is
`HMAC-SHA256(token, nonce)`, so a process squatting on the port never receives it; the stdio front then
answers from the files. Accepted residual risk (2026-12-05): the proof and the MCP connection
are separate connections, so a process that binds the port in the moment between them (serve must
exit in that window) would receive the token; closing it needs a Unix socket or a per-request
challenge, not worth it on a single-user Mac. Rotate by deleting `serve.token` and restarting serve.

MCP framework: FastMCP (Python), because its OAuth proxy (`GitHubProvider` / `OAuthProxy`) provides DCR,
PKCE, metadata endpoints, JWT issuing and encrypted client storage (designer's call; verify the current
API with context7 when planning).

## 6. Configuration

Two files with different owners. Nothing else is configuration; nothing is hard-coded about a KB.

### 6.1 `.llm-kb.toml` — in the KB root, committed (describes the KB)

```toml
version = 1
include = ["**/*.md"]                 # files that are KB content
exclude = []                          # on top of .gitignore (always honoured when git is present)

[[scopes]]                            # first match wins; {project} captures a path segment
pattern = "projects/{project}/**"
scope = "project"
[[scopes]]
pattern = "global/**"
scope = "global"
[[scopes]]
pattern = "**"
scope = "root"

[remote]                              # applies to the remote listener only
read_deny  = ["global/machine/**", "global/accounts/**", "inbox/**"]
write_deny = ["global/machine/**", "global/accounts/**", "**/CLAUDE.md", "**/AGENTS.md",
              "WRITING-GUIDE.md"]
writes = true                         # false = hosted clients are read-only

[write]
guidelines = "WRITING-GUIDE.md"       # returned by kb_guidelines
inbox = "inbox/"                      # where kb_note writes
max_bytes = 20000                     # per write
```

Built-in, not configurable off: remote writes never touch `.llm-kb.toml` or the file
`[write].guidelines` names (it is served to agents as their writing rules, so a write there would
persist an instruction; added 2026-12-05 after a security review, enforced from K4); gitignored files are never indexed or served; files outside the KB root
(symlinks included) are never served; `.git/` is never touched.

### 6.2 `~/.config/llm-kb/config.toml` — per machine (describes the deployment)

```toml
kb_root = "~/Docs/Knowledgebase"
index_dir = "~/.local/share/llm-kb/index"

[local]
mode = "search"                       # search | files   (see §12)
port = 8770

[remote]
enabled = false
port = 8771
public_url = "https://kb.example.com"
auth = "bearer"                       # bearer | oauth   (remote never runs without auth)
bearer_token_env = "LLM_KB_BEARER"
[remote.oauth]                        # used when auth = "oauth" (K6)
provider = "github"                   # only github is built
client_id = "Ov23li..."               # the GitHub OAuth app's; not a secret
client_secret_env = "LLM_KB_OAUTH_CLIENT_SECRET"  # unset: oauth-client.secret beside the index, 0600
jwt_signing_key_env = "LLM_KB_JWT_KEY"            # unset: oauth-jwt.key beside the index, made once
allowed_github_ids = [12345678]       # required; numeric (gh api user --jq .id), not logins

[search]
backend = "hybrid"                    # hybrid | bm25 | grep
default_k = 5
snippet_chars = 300

[embedding]                            # passed to lite-rag's embedding config
provider = "ollama"
model = "bge-m3"
```

Secrets are read from environment variables named here, never stored in either file. Startup refuses
an enabled remote listener without a working auth configuration.

## 7. Index and the link between index and files

### 7.1 Enumeration
- git present: `git ls-files --cached --others --exclude-standard` filtered by `include` / `exclude`
  (tracked plus new-but-not-ignored files, so a page created by `kb_create` is indexed before it is
  committed). That list still contains a **tracked** file that an ignore rule now matches, so the result
  is filtered again with `git check-ignore --no-index` (rules applied regardless of tracking); a test
  pins a tracked-then-ignored file staying out. It also contains tracked files deleted from disk (§7.3).
- no git: walk the root, apply `include` / `exclude`.
- Every path is resolved (`realpath`) and must stay under the resolved root; a path that leaves it
  through any symlink, file or parent directory, is skipped and reported.

### 7.2 Mapping
- One lite-rag kb per instance; `doc_id` = path relative to the KB root (POSIX separators).
- Title = first H1, else the file name. Chunker = lite-rag `markdown`.
- Metadata per document (scalar, so lite-rag can filter by equality): `scope`, `project` (or empty),
  `area` (first two path segments), `remote_visible` (bool, from `remote.read_deny`).
- A policy change in `.llm-kb.toml` changes metadata, so affected documents re-upsert; lite-rag's
  embedding cache keeps that cheap.
- Line numbers are computed from the hit's character offsets against the file text whose hash matches
  the indexed hash.

### 7.3 Freshness
- Triggers: filesystem watch (debounced), a reconcile pass at startup and every few minutes, and an
  immediate re-sync after every write through the tool.
- A file whose current hash differs from the indexed hash, or that failed to index (embedder down),
  goes on the **pending list** with the reason. The list is retried when the embedder returns.
- Search **excludes indexed hits of pending documents** (their chunks describe text no longer on disk)
  and instead merges a grep over the pending files, marked `fresh: false, source: "grep"`, so new
  content is findable and old content is never served while the embedder is down.
- Sync outcome per path, decided from the file system, not from a read error: `upsert` (exists, hash
  differs), `delete` (confirmed absent: `lstat` says no such file; also for paths that left the
  enumeration), `skip` (hash equal), `transient` (read or index error — stays pending with the error,
  retried with backoff). Failed deletes are pending too. `llm-kb status` lists pending paths with
  outcome and last error.
- Ordering: one lock per path serialises sync and tool writes for that path. Sync reads the file and
  its hash, indexes, then re-checks the hash before recording success; if the file changed meanwhile
  it schedules another pass instead (so an older watcher pass can never finish after a newer write and
  win).
- `kb_read` reads the file on disk, never the index. If the file changed since its hit was produced,
  the read still returns current text and says the line range may have moved.

### 7.4 Fallback ladder (never an error for "index unavailable")
hybrid → bm25 (embedder unreachable) → grep over files (index missing or corrupt, or
`backend = "grep"`). Every response says which level answered.

lite-rag's bm25 mode embeds no query, but every search first checks the kb against its configuration,
and that check asks the embedder for its vector size (lite-rag `1b11598`, `embedding.py` dimension probe,
called from `engine.py` `kb_info`). The tool therefore always sets `embedding.dimensions` explicitly
(1024 for bge-m3) so bm25 works with the embedder down; a test starts serve with the embedder
unreachable and asserts bm25 results.

### 7.5 The index is never committed with the KB (owner question, 2026-12-05)

The owner asked whether the index should be committed next to the Markdown to stay in sync. It is not:
the index matches the files only at the moment of a commit while the working tree keeps changing
(edits, tool writes); SQLite / Chroma files are binary, so git cannot merge two machines' versions; a
rebuild rewrites tens of MB into history for good; replacing the files under a running server can
corrupt SQLite; and vectors are tied to the embedding model and lite-rag version of the machine that
built them. Consistency comes from per-file hashes instead (§7.3), checked on demand by `verify` (§7.6);
moving an index between machines uses a snapshot (§7.7). `index_dir` inside `kb_root` stays refused.

### 7.6 Verify

`llm-kb status --verify` compares, file by file: every listed file's current sha256 with the state
table; every state row with the listed files; and the state table's indexed paths with the documents
lite-rag actually holds. It reports `in_sync`, `pending` (with errors), `stale` (hash differs, not yet
pending), `missing` (listed, not indexed), `orphaned` (indexed, no longer listed) and exits 0 only when
all but `in_sync` are empty. `--fix` runs a reconcile and deletes orphans, then verifies again.

### 7.7 Snapshots (moving an index to another machine)

- `llm-kb snapshot export FILE` writes a `tar.gz` of the lite-rag store directory and `state.sqlite`,
  plus `manifest.json`: format version, llm-kb version, lite-rag commit, embedding provider / model /
  dimensions, the KB's git HEAD (or null), file count, created_at. It runs only while no server holds
  the index (K2 onwards: `serve` must be stopped, or export goes through it with the index locked);
  SQLite files are copied with SQLite's backup API, never by a plain file copy of a live database.
- `llm-kb snapshot import FILE` refuses when `index_dir` is not empty (unless `--force`, which moves the
  old one aside) or when the manifest's embedding identity differs from this machine's config (vectors
  would be meaningless). After unpacking it runs a reconcile: state rows hold paths relative to the KB
  root and file hashes, so only files that changed since the snapshot are re-embedded.
- A snapshot contains the KB's text and vectors of it: it is as private as the KB. The tool writes it to
  a path the user chooses and uploads nothing.
- Import trusts a snapshot only as far as it can check it (added 2026-12-05 after a security review):
  members must be regular files of the index's own kinds (`.sqlite`, `.sqlite3`, `.db`, `.bin`,
  `.pickle`) under `index/`, and every pickle must load as plain data — Chroma reads its HNSW metadata
  with `pickle.load`, so a crafted pickle would otherwise run code when the index opens. What import
  cannot check is the text and vectors themselves: a crafted snapshot could make search return
  misleading snippets for files whose hashes it knows. Import only snapshots you made; signing them is
  left out on purpose (one owner, snapshots moved between the owner's machines).

## 8. MCP tools

All results are compact JSON; sizes are bounded so a call costs hundreds of tokens, not thousands.

| Tool | Hint | Input | Output |
| --- | --- | --- | --- |
| `kb_search` | read-only | `query`, `project?`, `scope?`, `k?` (≤ 20) | hits: `path`, `start_line`, `end_line`, `heading_path`, `snippet`, `score`, `fresh`, `source`; `level` (hybrid / bm25 / grep) |
| `kb_read` | read-only | `path`, `start_line?`, `end_line?` (default: whole section around start, capped) | text with line numbers, `total_lines`, `hash` |
| `kb_list` | read-only | `path_prefix?` | files and headings outline (for browsing a project) |
| `kb_guidelines` | read-only | — | the KB's writing guide file |
| `kb_edit` | write | `path`, `old_text`, `new_text`, `reason`, `client?` | ok + new hash, or a precise refusal |
| `kb_create` | write | `path`, `content`, `reason` | ok, or refusal if it exists |
| `kb_note` | write | `title`, `content`, `suggested_target?` | path of the new inbox note |

- Project boost: local stdio clients pass the client's working directory; the server maps it to a
  project (an optional `[[projects]]` table in machine config: project name → repo paths) and ranks
  that project's hits first. Hosted clients pass `project` explicitly or get no boost. Settled
  2026-12-05 (K2 follow-up): the boost multiplies the score of own-project hits by 1.2 inside each
  result list, so it wins near-ties and never jumps a clearly better global hit (measured: from a
  lite-rag cwd the Ollama start-up answer had dropped from first to third behind weaker own-project hits).
  Other projects' material stays searchable by default (decided by the owner 2026-12-05: lessons
  travel between projects); a `[[projects]]` entry may set `search_scope = "own"` to limit that
  project's default searches to `global` + itself (an explicit `project=` still reaches any project).
  This is about result noise, not access: the files are on disk either way.
- Remote listener: every tool filters by `remote_visible`; `kb_read`, `kb_list`, `kb_guidelines` and
  the write tools also check the path against `read_deny` / the write policy themselves (defence in
  depth). Startup refuses a guidelines file that the remote read policy denies. Tests pin each tool.
- ChatGPT compatibility for read-only plans (tool names / shapes expected for read/fetch) is checked
  when that stage is planned; not needed for the owner.

## 9. Writes

- `kb_edit`: `old_text` must occur exactly once in the current file, else refused. The check and the
  write happen under the path's lock (§7.3) and the file's hash is re-read just before replacing it,
  so two tool calls cannot both pass and overwrite each other, and a local editor's save in between is
  detected and refused. No deletes of whole files; no renames.
- Path safety: the target is resolved relative to the root with no symlink followed in any component
  (open each directory with `O_NOFOLLOW` / `openat`-style calls; the temp file is created in the same
  directory handle), so a symlink placed or swapped after validation cannot redirect a write.
- `kb_create`: path must be under the root, end in `.md`, not exist, not be denied.
- `kb_note`: writes `inbox/<date>-<slug>.md` with front matter (`source`, `client`, `suggested_target`).
- Checks on every write: path policy, size cap, Markdown only, a secret scanner (high-entropy tokens and
  known key prefixes) that refuses rather than redacts.
- Atomic write (temp file + rename), then immediate re-sync of that file.
- Journal: `~/.local/share/llm-kb/writes.log` (JSON lines: time, listener, client, tool, path, reason,
  before/after hash). `llm-kb writes` lists uncommitted tool writes for review.
- Never `git add`, `commit` or `push`. Uncommitted changes show in `git status`; the owner reviews and
  commits (with Claude Code: "commit remote writes") or reverts with git.
- Write tools carry no `readOnlyHint`, so Claude and ChatGPT ask the user to confirm each call.
  `kb_create` and `kb_delete` carry `idempotentHint` (a repeat is refused or finds nothing);
  `kb_note` (each call adds a note) and `kb_edit` (`new_text` may contain `old_text`) do not.

As built (K4, 2026-12-06; `llm_kb.write`), the builder's calls:
- `kb_edit` takes an optional `expected_sha256` (the `sha256` of the client's `kb_read`): a page
  changed since the client read it is refused, on top of the re-read just before the rename.
- `max_bytes` caps the text a call carries (`new_text`, `content`), not the resulting page: a
  small edit to a long page stays possible.
- The secret scanner refuses known key shapes (private keys; Anthropic, OpenAI, GitHub, GitLab,
  AWS, Stripe secret and webhook, Slack, Google, Hugging Face, npm keys; JWTs) and tokens of 32+
  characters mixing upper case, lower case and digits with entropy ≥ 4.5 bits per character
  (hex digests and paths stay below). Only the text a call adds is scanned; the refusal names the
  kind, never the value.
- A new page is created in place with `O_CREAT | O_EXCL | O_NOFOLLOW`, not as a temp file
  hard-linked into place: macOS FSEvents then reports the page's later events under the temp
  name, and a page `kb_create` made and the owner deleted stayed in the index until the next
  reconcile (found live 2026-12-06; `test_watch` pins it). The path lock the write holds keeps the
  sync from reading it half written. Edits still write a temp file and rename it. Any other
  program that creates pages by hard link has the same effect on the watcher; the 300 s
  reconcile is what catches those. `kb_read` takes the same path lock, so it never returns a
  page half written; another program reading the file in that moment can (a create is not
  atomic for outside readers).
- `write_deny`, the guidelines rule and `writes = false` apply to the remote listener only
  (§6.1); a local client may edit any KB page, as it could with its own file tools.
- `kb_note` names notes `<inbox>/<date>-<slug>.md` and never overwrites (`-2`, `-3` …); the
  owner's inbox is gitignored, so notes are not indexed (they are for filing, §15).
- Path policy compares names exactly, and macOS file systems do not: `GLOBAL/machine/ports.md`
  reaches `global/machine/ports.md` without matching `global/machine/**`. A write or `kb_read`
  whose path differs from the names on disk only in case or Unicode form is refused (each
  component is checked against its directory's listing; security review, 2026-12-06).
- `client` is what the caller says it is (optional); `listener` comes from the listener.
  `llm-kb writes` escapes control characters in what it prints, so a client's `reason` cannot
  send escape sequences to the owner's terminal.
- The stdio front forwards writes to serve; when serve cannot be reached it writes the files
  itself (journaled; serve's watcher indexes them later). When serve took the call and then
  failed to answer, the write is **not** repeated: the client gets an error telling it to check
  with `kb_read` (a read is still retried against the files).
- `llm-kb writes` lists the latest journaled write of each path git still shows as changed,
  untracked or ignored.

## 10. Auth

| Mode | Where | Behaviour |
| --- | --- | --- |
| local token | local listener only | loopback-only, Host/Origin checks, `serve.token` bearer with proof-of-possession (§5) |
| bearer | remote | constant-time compare of `Authorization: Bearer <token>`; enough for Claude connectors (static header) |
| oauth | remote | FastMCP OAuth proxy in front of an upstream IdP (GitHub first): DCR, PKCE S256, protected-resource and AS metadata, JWT access tokens, encrypted file storage for clients and tokens; then an `allowed_github_ids` check on the upstream identity (ours, tested) |

OAuth ships in v1 but the owner runs `bearer` until a client needs OAuth. Automated tests assert the
metadata ChatGPT and Claude require (S256 advertised, `resource`, `authorization_servers`,
`registration_endpoint`); the owner can exercise it live with a Claude connector. Live ChatGPT
verification needs a Business+ account and is recorded as not done.

As built (K6, 2026-12-06; `llm_kb.oauth`, FastMCP 4.2.7), the builder's calls:
- `AllowlistGitHubProvider` subclasses FastMCP's `GitHubProvider` (DCR, CIMD, PKCE S256, both
  metadata documents, FastMCP JWTs over the GitHub token, its own Fernet-encrypted file store that
  culls expired entries). Ours: an account whose GitHub id (`sub`) is not in `allowed_github_ids`
  is refused when
  the sign-in's code is exchanged, so no token is issued or stored for it (`invalid_grant`, the
  code spent); every request's token is checked against the list again.
- The GitHub grant asks `read:user`, not FastMCP's default `user` (which may write the profile).
  GitHub's answer to "who is this token" is cached 300 s, else every MCP request calls GitHub
  twice; revoking the grant on GitHub therefore takes up to 5 minutes to bite.
- Modes are exclusive: with `auth = "oauth"` the static remote bearer opens nothing. The owner
  keeps `bearer`; OAuth is for clients without a header field (ChatGPT) and is off by default.
- The allowlist holds numeric ids, not logins (security review of `58f512f`): a login can be
  renamed and then registered by someone else, an id never changes.
- Startup refuses: no `allowed_github_ids`, no `client_id`, a `public_url` that is not `https://`
  (Codex review), a client secret neither in `$LLM_KB_OAUTH_CLIENT_SECRET` nor in a 0600
  `oauth-client.secret` beside the index. The JWT key is `$LLM_KB_JWT_KEY` or `oauth-jwt.key`,
  made once; the storage key is derived from it by FastMCP. The GitHub OAuth app's callback is
  `<public_url>/auth/callback`.
- Tests never call GitHub: the check is replaced at `GitHubTokenVerifier.verify_token` (sign-in)
  or `GitHubProvider.load_access_token` (requests).

## 11. Deployment (owner's Mac; the same recipe documents generic installs)

| Piece | How | Start |
| --- | --- | --- |
| `llm-kb serve` | `uv tool install` from the GitHub Release wheel; launchd agent | at login |
| tunnel | cloudflared named tunnel `kb.<owner domain>` → `127.0.0.1:8771`; credentials in `~/.cloudflared/` | at login |
| Ollama | `brew services run ollama` (changes the owner's "stopped by default" rule; reason recorded in the KB) | at login |

- `deploy/host/kb-host.sh up | down | status` (pattern from banyan): installs/removes the launchd plists
  in `~/.local/share/llm-kb/launchd/`, prints listener, index, pending-list, Ollama and tunnel health.
- Logs: `~/Library/Logs/llm-kb/`. Index: `~/.local/share/llm-kb/index/`. Ports 8770 (local) and 8771
  (remote) — free on 2026-12-05; register them in the owner's `global/machine/ports.md`.
- Hosted clients work only while the Mac is awake and online; this is accepted.

As built (K5, 2026-12-06; `llm_kb.remote`), the builder's and the owner's calls:
- **Tunnel: ngrok, not cloudflared, on the owner's Mac (owner, 2026-12-06).** The owner's
  Cloudflare account has no custom domain, and a named tunnel needs one; ngrok is installed and a
  free account gets one static domain (`*.ngrok-free.app` or `*.ngrok-free.dev`). The tunnel is a command in machine
  config, not code: `[remote] tunnel = ["ngrok", "http", "--log=stdout", "--url=<domain>", "8771"]` (or
  `["cloudflared", "tunnel", "run", "<name>"]`); `llm-kb service install` (and `kb-host.sh up`)
  adds a second launchd agent, `io.github.llm-kb.tunnel`, that keeps it running (`KeepAlive`
  always, log `tunnel.log`), resolving a bare command name at install time.
- `serve` runs both listeners in one process and one event loop; when either stops, both stop
  (launchd restarts serve). Startup refuses `auth = "oauth"` (K6), a remote port equal to the
  local one, and a bearer shorter than 32 characters.
- The bearer comes from `$LLM_KB_BEARER` when set, else from `remote.token` beside the index,
  made on first use (mode 0600), so no secret sits in a plist. `llm-kb remote-token` prints it for
  the connector's auth header.
- Remote listener: every path but `/health` needs the bearer; `/health` answers `{"ok": true}`
  and nothing else; `/status` and `/auth` (the local listener's) do not exist there. With
  `public_url` set, FastMCP's Host check accepts only that host name. A hosted client's `cwd`
  is ignored (it names a path on another machine).
- Remote visibility: `kb_search` (index filter and grep fallback), `kb_list`, `kb_read` and
  `kb_guidelines` drop or refuse `read_deny` paths (the guide was missed until the Codex review);
  writes follow §6.1's remote rules (K4). A remote `kb_edit` or `kb_create` of a `read_deny`
  path is refused before the disk is looked at ("not readable remotely"), so an edit's
  "occurs 0 times" or a create's "already exists" cannot probe a page the client may not read
  (security review of `0964406`). `kb_note` still writes to the inbox, which is read-denied:
  the only thing it reveals is whether a note of the same date and title exists (its `-2` name).
- Live check, 2026-12-06, through a temporary ngrok URL with a plain MCP client: no bearer 401;
  `/status` 404; 7 tools; `kb_search` hybrid in 1.7 s with no machine, accounts or inbox hit;
  `kb_list global/` without denied pages; `kb_read` of machine, accounts and a case variant
  refused; a remote `kb_edit` of a machine page refused. The temporary URL was closed after.
  Rerun the same day through the static domain (`*.ngrok-free.dev`, the tunnel agent under
  launchd): the same 10 checks pass, `kb_search` hybrid in 1.6 s.
- Installing over a running serve failed every time with `bootstrap ... 5: Input/output error`:
  `launchctl bootout` returns before the old process has drained (up to 10 s), so the install now
  retries the bootstrap every 0.5 s for up to 12.5 s (seen live; 1.9 s on the rerun).
- First start of ngrok under launchd hung in `_dyld_start` (no log line, nothing listening) until
  the owner approved ngrok as a background item in macOS (Login Items & Extensions); run by hand
  from a terminal it worked. `kb-host.sh status` showing the tunnel agent "running" is therefore
  not proof: check `https://<domain>/health` answers 200. The tunnel command takes `--log=stdout`
  so `tunnel.log` holds ngrok's log.
- **Notes are searchable everywhere (owner, 2026-12-06).** The phone test showed a `kb_note` was
  invisible to every client, the Mac included: the inbox is gitignored, so not a KB file. The
  owner chose a tracked `notes/` folder: the KB's `[write] inbox = "notes/"`, its rules in
  `notes/README.md` (no keys, IPs or customer material: notes are committed and served remotely;
  the pre-commit secret scan covers them). `inbox/` stays as Claude Desktop's gitignored staging.
- **`kb_delete`, notes only (owner, 2026-12-06).** An eighth tool, destructive-hinted, local and
  remote (remote write rules apply). It deletes only a file directly in the notes folder, never
  its README and never a page; the path check is a string check made before any git or disk call.
  The note is first copied to `trash/` beside the journal (mode 0600, named
  `<time>-<sha12>-<path>`), re-read, and unlinked only if an editor did not save it meanwhile
  (Codex review). Journaled as `kb_delete` with `after: null`. `llm-kb writes` lists the
  deletion of a committed note (git shows it); a note deleted before it was committed leaves git
  nothing to show, so it is found in `trash/` only.
- **Done 2026-12-06.** From the owner's phone (claude.ai custom connector, sign-in method "API key"
  holding the remote token): `kb_note`, `kb_search` and `kb_delete` through the tunnel, journaled
  as `remote`. With the 10 live checks above, the stage's done-criterion holds.

Client setup (documented in the repo README)
- Claude Code: `claude mcp add --scope user kb -- llm-kb mcp --stdio` (done by `llm-kb mode search`).
- Codex: `[mcp_servers.kb]` in `~/.codex/config.toml` (done by `llm-kb mode search`).
- Claude Desktop (local): `kb-local` entry in `claude_desktop_config.json`.
- Claude web / Desktop / mobile (remote): custom connector `https://<host>/mcp`, auth header or OAuth;
  added once on web, available on all clients of the account.
- ChatGPT web (eligible plans): chatgpt.com/plugins → Add custom MCP server → OAuth.
- Gemini CLI: `mcpServers` entry in `settings.json` (stdio or URL).
- Each hosted client's instructions get one line: consult `kb_search` for questions about the owner's
  projects, practices and machines; read `kb_guidelines` before writing.

## 12. Modes and rollback

- `llm-kb mode search`: register the stdio server in Claude Code and Codex; enable the optional
  `UserPromptSubmit` hook if configured. `llm-kb mode files`: unregister both; the KB is used exactly as
  before. The mode is also written to machine config.
- Agent instructions are written conditionally ("if `kb_search` is available, use it first; otherwise
  README + rg"), so switching modes never edits instruction text.
- Full removal: `kb-host.sh down`, remove connectors, `rm -rf ~/.local/share/llm-kb`. The KB repo needs
  nothing reverted except the adoption commit (§15), which is one commit.
- Auto-retrieval hook (Claude Code only, optional, off by default): on each prompt, run `llm-kb search`
  and inject the top hits only above a score threshold set from the evaluation (§14).

As built (K7, 2026-12-06; `llm_kb.hook`), the builder's calls:
- **The signal is the vector similarity, not the hybrid score.** K3 found the fused RRF scores
  (0.016–0.033) do not separate KB questions from other prompts. Each hybrid hit now carries
  `similarity` (lite-rag's vector-path cosine; None for bm25 and grep hits) in `kb_search`'s result.
- **One rule, measured as it runs.** The hook asks for `k` hits and injects those whose similarity
  reaches `threshold` (`hook.select`). `llm-kb eval` tables exactly that on a hybrid run: a question
  fires when its best similarity reaches the threshold and is answered when a hit holding the
  answer does. On the owner's KB (35 questions, 15 prompts the KB cannot answer; bge-m3, k = 3) the
  highest unrelated prompt scored 0.602; default `threshold = 0.63`: 0 false fires, 40% of KB
  questions fire, 29% get their answer injected — as many as at 0.606, so the margin costs nothing.
- `[hook] enabled / threshold / k` in machine config. `llm-kb mode search` with `enabled = true`
  adds one `UserPromptSubmit` command hook (`<exe> hook`, timeout 5 s) to `~/.claude/settings.json`,
  next to the user's own hooks, after a backup; `enabled = false` or `mode files` removes only ours.
- `llm-kb hook` reads the event on stdin and prints `hookSpecificOutput.additionalContext` with
  path:lines, heading and snippet of each selected hit. Slash commands and prompts under 12
  characters return before the config is read. It never blocks a prompt: any failure (serve down or
  still warming up after a restart, a 1 s token check plus 2 s search budget exceeded, bad input)
  exits 0 with no output.
- **Kept light, since it runs on every prompt.** The console script is `llm_kb.entry`, which sends
  `llm-kb [--config F] hook` to `llm_kb.hook` without importing the CLI, FastMCP or the index, and
  the hook asks serve's plain `POST /search` (the same `service.search` as `kb_search`, behind the
  same token) instead of opening an MCP session. Measured: 0.8 s → 0.22 s per searched prompt,
  0.15 s for one that is not searched.
- Off on the owner's machine until the owner turns it on (§12: optional, off by default).

## 13. Frontend

None in v1. Browsing and editing Markdown is better served by tools people already have (GitHub's web
view also works on a phone, Obsidian, an editor). Operational state is `llm-kb status` (index size,
pending list, embedder, listeners, tunnel reachability) and `llm-kb writes` (uncommitted tool writes).
A small read-only page for search and write review is a candidate later if those CLIs prove awkward.

## 14. Evaluation

A golden set of 20 real questions, each with the file and line range that answers it, including
identifier questions (ports, key names), synonym and zh/en questions, and project-scoped ones. The
builder mines candidates from past sessions (episodic memory) and the owner approves the set. It lives
in the owner's KB (`projects/llm-knowledgebase/eval/`), never in this public repo; the repo ships the
harness and a small synthetic KB with its own set for CI.

Measured per mode, with no LLM in the loop (no subscription or paid calls):
- files mode, scripted replay of what agents do today: read the KB README and the project README,
  `rg` the query's keywords, Read the top matching files whole. Hit = the answer's file was read;
  tokens = tokens of everything read (counted with a fixed tokenizer).
- grep, bm25, hybrid: hit@1, hit@5 on the answer's line range; tokens = the search response plus one
  `kb_read` of the top hit's section.

Through lite-eval like the other lite modules. Gate for recommending search mode as default: hit@5 not
lower than files mode, tokens clearly lower. The hook threshold (§12) comes from the same run. An
agent-loop measurement (a real model choosing its own reads) is optional, owner-run only.

As built (K3, 2026-12-06; `llm_kb.evaluate`, `llm-kb eval`), the builder's calls:
- A question names its file and a verbatim **evidence quote** from one line, not a line range: the
  label survives edits to the page (the lite-rag convention, and lite-eval's evidence mode). A hit
  answers when its lines (search) or its file (files mode) hold the quote. `load_golden` refuses a
  quote that is not in its file.
- The real set is the questions the owner asked in past sessions (mined from the Claude Code session
  logs: the episodic-memory index did not load) — 21 of them; 14 more written from KB content to fill
  gaps are a second set (`golden-derived.jsonl`), reported apart. Both sets and the prompts the KB
  cannot answer (`negatives.txt`, for the hook) live in `projects/llm-knowledgebase/eval/`.
- Files mode reads README.md, the project's README for a project question, then the 3 pages
  matching most of the question's keywords (question words dropped), whole, with line numbers as a
  Read tool shows them. Search modes ask for the default k (5), as a client does.
- Tokens: bge-m3's tokenizer (already on the machine; one fixed tokenizer for every mode).
- The run uses an index of its own (`eval-index` beside serve's), brought up to date first; serve's
  stays locked and untouched.
- Hook threshold: per candidate top score, the share of KB questions whose answer is in the top 3
  injected hits, against the share of non-KB prompts that would inject anything.

## 15. Adoption by the owner's KB

In the KB repo (one commit, additive):
- `.llm-kb.toml` with the rules in §6.1.
- `WRITING-GUIDE.md`: the writing rules extracted from the `kb-maintain` skill (placement, format,
  never customer material or keys); the skill then points to it, so there is one copy.
- `projects/llm-knowledgebase/` project KB (README, TAXONOMY, per the KB's conventions).
- `README.md` "How to use": one line on `kb_search`.
- `global/machine/ports.md`: 8770, 8771 (and the missing lite-aicli 8760 / 8761 rows found while
  checking); `global/machine/local-services.md`: llm-kb serve, cloudflared, Ollama at login and why;
  `global/accounts/cloudflare/README.md`: the tunnel and hostname (no credentials).

Outside the repo: `~/.claude/CLAUDE.md` and `~/.codex/AGENTS.md` (conditional instruction only);
`kb-maintain` and other KB-pointing skills (reference `WRITING-GUIDE.md`, mention `kb_search`);
machine config, index, launchd plists, `~/.cloudflared/`. Per-project CLAUDE.md / AGENTS.md files
that name KB paths (22 found) stay as they are: the paths remain valid in both modes.

No existing page is moved, renamed or rewritten.

## 16. Stages

Each stage closes with tests green, /simplify and a Codex review, as in the other lite repos.

| Stage | Delivers | Done when |
| --- | --- | --- |
| K0 | Repo skeleton (uv, ruff, mypy, pytest, CI), this design, project KB page | CI green |
| K1 | Config loading (both files), enumeration, sync into lite-rag with per-path outcomes and locks, pending list, fallback ladder, `llm-kb index / search / read / status` CLI (in-process) | search on the owner's KB returns path + lines; embedder-down test shows grep-merged fresh content and no stale hit; deleted and tracked-then-ignored files leave the index; `status --verify` exits 0 on the owner's KB; a snapshot exported on one index and imported into an empty one gives identical search results |
| K2 | `llm-kb serve` local listener, MCP read tools, stdio proxy with grep fallback, `llm-kb mode`, launchd agent for the local `serve` (moved from K5 by the owner 2026-12-05), adoption commit (§15) | Claude Code, Codex, Claude Desktop use `kb_search`; files mode restores today's behaviour |
| K3 | Evaluation (§14) | numbers recorded in the KB; default mode decided |
| K4 | Write tools, checks, journal, `llm-kb writes` | refusal cases pinned by tests; a write is searchable within seconds |
| K5 | Remote listener, bearer auth, visibility enforcement, `kb-host.sh` (remote listener + tunnel at login), cloudflared recipe | Claude web and phone search and write through the tunnel; denied areas unreachable remotely (tests + a live check) |
| K6 | OAuth (FastMCP proxy, GitHub, allowlist), metadata tests; off by default | tests green; one live Claude connector login |
| K7 | Optional auto-retrieval hook; generic-user docs; first release wheel | install from the wheel on a clean user path works |

K7 done 2026-12-06: the hook above; README rewritten for a new user (install, both config files,
service, modes, hook, hosted clients, commands); release 0.1.0. `deploy/release/check-wheel.sh
<wheel>` is the done-when check: it installs the wheel as a uv tool into an empty HOME (own tool
dir, port 18770), indexes a two-page KB, starts serve, searches through it (hybrid with Ollama up,
top hit the right page and line), runs the hook against it (it must inject that page) and lists the
tools over MCP stdio; it touches no launchd agent,
client registration or file of the user's. Passed on the 0.1.0 wheel.

## 17. Left to the builder
- Debounce intervals, reconcile period, snippet and read caps.
- Secret-scanner patterns (start from a known list; refuse, never redact).
- Exact `kb_list` output shape.

## 18. Open items
- Decided 2026-12-05 (owner): hosted clients may write everywhere except `write_deny` as in §6.1
  (machine, accounts, CLAUDE.md, AGENTS.md). Guide pages, project entry pages and the writing guide stay
  writable: the owner is the only user and accepts the injection risk, covered by per-call
  confirmation, no auto-commit, the journal and git revert. A deployment wanting less sets a narrower
  `write_deny` (the mechanism is the same).
- Confirmed 2026-12-05: public repo under Apache-2.0; no frontend in v1; Ollama at login.
- Verify when planning: FastMCP's current OAuth proxy API and its CIMD support; ChatGPT read-only tool
  shape (only matters for Pro users).
