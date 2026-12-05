# llm-knowledgebase

Any folder of Markdown files as a knowledge base that every AI client can search, read and write over
MCP. The files stay the only source of truth; `llm-kb` keeps a derived, rebuildable index (hybrid
semantic + BM25 retrieval through [lite-rag](https://github.com/ArthurGao/lite-rag)) and returns
sections — path, line range, heading path — instead of whole files. Local agents (Claude Code, Codex,
Claude Desktop, Gemini CLI) connect over stdio; hosted clients (claude.ai web and mobile, ChatGPT web)
over HTTPS through a tunnel. The server never calls an LLM: the client's own model answers.

Status: **K0** — repository skeleton. Nothing usable yet. The design is
[`docs/llm-knowledgebase-design.md`](docs/llm-knowledgebase-design.md); §16 lists the stages.

Licence: Apache-2.0.
