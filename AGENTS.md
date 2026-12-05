# llm-knowledgebase — Agent Guide

llm-knowledgebase turns any folder of Markdown into a knowledge base every AI client can search, read
and write over MCP. The files are the only source of truth; the index is derived and rebuildable. It is
generic: nothing in this repository names anyone's knowledge base.

This file is the shared guide for every coding agent. `CLAUDE.md` imports it.

Naming: repo `llm-knowledgebase`, Python package `llm_kb`, CLI `llm-kb`, env prefix `LLM_KB_`.

## Sources of truth (highest first)

1. `docs/llm-knowledgebase-design.md` — the design. §3 client constraints, §6 configuration, §7 index
   and freshness, §8 tools, §9 writes, §10 auth, §16 stages, §18 open items.
2. Project KB (owner's machine only): `projects/llm-knowledgebase/` in the owner's knowledge base — owner decisions,
   the owner's own deployment, measured results, lessons. Write with the `kb-maintain` skill.
   Owner-specific material (eval set, hostnames) goes there, never into this public repository.

If a change must contradict the design, update the design in the same change and say why in the commit.

## Current stage

K0 in progress (2026-12-05): repository skeleton and CI. Plan:
`docs/superpowers/plans/2026-12-05-k0-k1-core.md`.

## Rules

1. Tests never touch the network or a model: inject `lite_rag.testing.FakeEmbedder`.
2. Only `src/llm_kb/index.py` imports lite-rag; it builds lite-rag `Settings` with `_env_file=None`.
3. The index never lives inside the KB folder; the tool never commits, pushes or pulls the KB.
4. No server-side LLM calls.
5. Checks before any commit: `uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest`.
6. Commits and pushes only with the owner's go-ahead for that commit.
