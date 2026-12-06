from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import DownEmbedder, MakeKb

from llm_kb.config import KbConfig, MachineConfig, ProjectSettings, RemotePolicy, ScopeRule
from llm_kb.errors import InvalidQuery
from llm_kb.grep import grep_files
from llm_kb.hits import SearchHit
from llm_kb.index import EmbedderDown, Index, IndexUnavailable
from llm_kb.search import Searcher, boost_ranked, offsets_to_lines
from llm_kb.state import StateDB
from llm_kb.sync import Syncer

MachineCfg = Callable[..., MachineConfig]

RULES = KbConfig(
    scopes=[
        ScopeRule(pattern="projects/{project}/**", scope="project"),
        ScopeRule(pattern="global/**", scope="global"),
    ],
    remote=RemotePolicy(read_deny=["global/machine/**"]),
)
FILES = {
    "global/machine/ports.md": "# Machine\n\nIntro.\n\n## Ports\n\nThe local listener uses 8770.\n",
    "global/guide.md": "# Guide\n\n## Deploy\n\nHow to deploy static pages.\n",
    "projects/alpha/README.md": "# Alpha\n\n## Notes\n\nalpha deploy notes here.\n",
    "projects/beta/README.md": "# Beta\n\n## Notes\n\nbeta deploy notes here.\n",
    "plain.md": "no headings at all\njust a line about zebras\n",
}


class Env:
    def __init__(self, root: Path, cfg: MachineConfig, emb: DownEmbedder) -> None:
        self.root = root
        self.cfg = cfg
        self.emb = emb
        self.index = Index.open(cfg, embedder=emb)
        self.state = StateDB(cfg.index_dir / "state.sqlite")
        self.syncer = Syncer(root, RULES, self.state, self.index)
        self.searcher = Searcher(root, RULES, cfg, self.state, self.index)

    def search(self, query: str, **kw: Any) -> Any:
        return self.searcher.search(query, **kw)


@pytest.fixture
def env(make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder) -> Env:
    root = make_kb(dict(FILES))
    e = Env(root, machine_config(root), embedder)
    e.syncer.reconcile()
    return e


def test_offsets_to_lines_basic() -> None:
    assert offsets_to_lines("a\nb\nc\n", 2, 3) == (2, 2)
    assert offsets_to_lines("a\nb\nc\n", 0, 6) == (1, 3)


def test_search_returns_path_lines_heading(env: Env) -> None:
    result = env.search("listener 8770")
    assert result.level == "hybrid"
    top = result.hits[0]
    assert top.path == "global/machine/ports.md"
    assert top.start_line <= 7 <= top.end_line
    assert top.heading_path[-1] == "Ports"
    assert (top.fresh, top.source) == (True, "index")


def test_search_falls_back_to_bm25_when_embedder_down(env: Env) -> None:
    env.emb.down = True
    result = env.search("8770")
    assert result.level == "bm25"
    assert result.hits[0].path == "global/machine/ports.md"


def test_search_hides_stale_hit_and_greps_pending(env: Env) -> None:
    (env.root / "global/guide.md").write_text("# Guide\n\n## Deploy\n\nUse wrangler now.\n")
    env.emb.down = True
    env.syncer.reconcile()
    assert [h.path for h in env.search("static pages").hits if h.path == "global/guide.md"] == []
    fresh = [h for h in env.search("wrangler").hits if h.path == "global/guide.md"]
    assert len(fresh) == 1
    assert (fresh[0].fresh, fresh[0].source, fresh[0].start_line) == (False, "grep", 3)


def test_search_remote_hides_denied_area(env: Env) -> None:
    assert all(h.path != "global/machine/ports.md" for h in env.search("8770", remote=True).hits)
    (env.root / "global/machine/ports.md").write_text("# Machine\n\n## Ports\n\n8770 moved\n")
    env.emb.down = True
    env.syncer.reconcile()  # pending now: reachable only through the pending-file grep
    assert all(h.path != "global/machine/ports.md" for h in env.search("8770", remote=True).hits)
    assert any(h.path == "global/machine/ports.md" for h in env.search("8770").hits)


def test_search_project_filter(env: Env) -> None:
    hits = env.search("deploy notes", project="alpha").hits
    assert hits and {h.path for h in hits} == {"projects/alpha/README.md"}


def test_search_grep_backend_without_index(
    make_kb: MakeKb, machine_config: MachineCfg, tmp_path: Path
) -> None:
    root = make_kb(dict(FILES))

    class Exploding:
        def search(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError("index must not be used")

    cfg = machine_config(root, backend="grep")
    searcher = Searcher(root, RULES, cfg, StateDB(tmp_path / "s.sqlite"), Exploding())
    result = searcher.search("zebras")
    assert result.level == "grep"
    assert [h.path for h in result.hits] == ["plain.md"]


def test_search_falls_back_to_grep_when_index_broken(
    make_kb: MakeKb, machine_config: MachineCfg, tmp_path: Path
) -> None:
    root = make_kb(dict(FILES))

    class Broken:
        def search(self, *a: Any, **kw: Any) -> Any:
            raise OSError("index file corrupt")

    searcher = Searcher(root, RULES, machine_config(root), StateDB(tmp_path / "s.sqlite"), Broken())
    result = searcher.search("zebras")
    assert (result.level, [h.path for h in result.hits]) == ("grep", ["plain.md"])


def test_search_empty_query_refused(env: Env) -> None:
    with pytest.raises(InvalidQuery):
        env.search("   ")


def test_search_k_is_capped(env: Env) -> None:
    assert len(env.search("deploy", k=500).hits) <= 20


def test_search_file_without_headings_maps_lines(env: Env) -> None:
    hit = next(h for h in env.search("zebras").hits if h.path == "plain.md")
    assert hit.start_line >= 1
    assert hit.heading_path == ()


def test_search_cjk_with_embedder_down(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    root = make_kb({"zh.md": "# 机器\n\n## 端口\n\n本机端口配置在这里。\n"})
    e = Env(root, machine_config(root), embedder)
    e.syncer.reconcile()
    embedder.down = True
    result = e.search("端口")
    assert result.level == "bm25"
    assert [h.path for h in result.hits] == ["zh.md"]


def test_grep_files_heading_path_and_window(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\n## B\n\nx\ny\nneedle here\nz\n")
    hits = grep_files(tmp_path, ["a.md"], "needle", k=5, snippet_chars=300, fresh=True)
    assert [(h.path, h.heading_path, h.start_line, h.end_line) for h in hits] == [
        ("a.md", ("A", "B"), 5, 8)
    ]


def test_search_falls_back_to_grep_when_index_unavailable(
    make_kb: MakeKb, machine_config: MachineCfg, tmp_path: Path
) -> None:
    root = make_kb(dict(FILES))

    class Unavailable:
        def search(self, *a: Any, **kw: Any) -> Any:
            raise IndexUnavailable("database disk image is malformed")

    cfg = machine_config(root)
    searcher = Searcher(root, RULES, cfg, StateDB(tmp_path / "s.sqlite"), Unavailable())
    assert searcher.search("zebras").level == "grep"


def test_search_skips_hybrid_while_embedder_known_down(
    make_kb: MakeKb, machine_config: MachineCfg, tmp_path: Path
) -> None:
    root = make_kb(dict(FILES))

    class CountingIndex:
        def __init__(self) -> None:
            self.modes: list[str] = []

        def search(self, query: str, *, k: int, mode: str, where: Any) -> list[Any]:
            self.modes.append(mode)
            if mode == "hybrid":
                raise EmbedderDown("connection refused")
            return []

    index = CountingIndex()
    searcher = Searcher(root, RULES, machine_config(root), StateDB(tmp_path / "s.sqlite"), index)
    assert searcher.search("zebras").level == "bm25"
    assert searcher.search("zebras").level == "bm25"
    assert index.modes == ["hybrid", "bm25", "bm25"]  # the second query does not probe again


def test_search_remote_never_serves_denied_file_through_internal_symlink(env: Env) -> None:
    (env.root / "global/alias.md").symlink_to(env.root / "global/machine/ports.md")
    env.syncer.reconcile()
    assert all(h.path != "global/alias.md" for h in env.search("8770", remote=True).hits)
    assert all("8770" not in h.snippet for h in env.search("8770", remote=True).hits)


def test_search_rechecks_index_hits_against_current_policy(env: Env) -> None:
    hits = env.search("deploy notes", remote=True).hits
    assert any(h.path == "projects/alpha/README.md" for h in hits)
    env.searcher.kb_cfg = RULES.model_copy(
        update={"remote": RemotePolicy(read_deny=["global/machine/**", "projects/alpha/**"])}
    )  # .llm-kb.toml changed; no reconcile yet
    hits = env.search("deploy notes", remote=True).hits
    assert all(h.path != "projects/alpha/README.md" for h in hits)


def test_search_greps_file_changed_but_not_yet_synced(env: Env) -> None:
    (env.root / "global/guide.md").write_text("# Guide\n\n## Deploy\n\nNow via giraffe pages.\n")
    hits = [h for h in env.search("giraffe pages").hits if h.path == "global/guide.md"]
    assert [(h.source, h.fresh, h.start_line) for h in hits] == [("grep", False, 3)]


def test_grep_splits_chinese_query_into_words(tmp_path: Path) -> None:
    (tmp_path / "zh.md").write_text("# 机器\n\n端口的配置写在这里\n")
    hits = grep_files(tmp_path, ["zh.md"], "端口配置", k=5, snippet_chars=300, fresh=True)
    assert [(h.path, h.start_line) for h in hits] == [("zh.md", 1)]


def test_search_boost_ranks_own_project_first(env: Env) -> None:
    beta = ProjectSettings(name="beta", paths=[])
    paths = [h.path for h in env.search("deploy notes", boost=beta).hits]
    assert paths[0] == "projects/beta/README.md"
    assert "projects/alpha/README.md" in paths


def test_search_own_scope_keeps_global_and_own(env: Env) -> None:
    beta = ProjectSettings(name="beta", paths=[], search_scope="own")
    paths = {h.path for h in env.search("deploy notes here static pages", boost=beta).hits}
    assert "projects/beta/README.md" in paths
    assert paths <= {"projects/beta/README.md", "global/guide.md", "global/machine/ports.md"}


def test_search_explicit_project_overrides_own_scope(env: Env) -> None:
    beta = ProjectSettings(name="beta", paths=[], search_scope="own")
    paths = {h.path for h in env.search("deploy notes", project="alpha", boost=beta).hits}
    assert paths == {"projects/alpha/README.md"}


def _hit(path: str, score: float) -> SearchHit:
    return SearchHit(path, 1, 2, (), "", score, True, "index")


def test_boost_weights_scores_instead_of_jumping_the_queue() -> None:
    cfg = KbConfig(scopes=[ScopeRule(pattern="projects/{project}/**", scope="project")])
    hits = [
        _hit("global/machine/local-services.md", 0.0318),  # the real answer
        _hit("global/ragflow/README.md", 0.0299),
        _hit("global/llm-evals/providers/ollama.md", 0.0273),
        _hit("projects/lite-rag/eval-results.md", 0.0229),  # the caller's project, weaker
        _hit("projects/lite-rag/README.md", 0.0270),
    ]
    ranked = [h.path for h in boost_ranked(hits, "lite-rag", cfg)]
    assert ranked == [
        "projects/lite-rag/README.md",  # 0.0270 x 1.2 = 0.0324: close enough to win
        "global/machine/local-services.md",
        "global/ragflow/README.md",
        "projects/lite-rag/eval-results.md",  # 0.0229 x 1.2 = 0.0275
        "global/llm-evals/providers/ollama.md",
    ]


def test_hybrid_hits_carry_the_vector_similarity(env: Env) -> None:
    # the hook's signal (§12, K7): RRF scores do not separate KB questions from other prompts
    result = env.search("listener 8770")
    assert result.level == "hybrid"
    sims = [h.similarity for h in result.hits]
    assert sims and all(isinstance(s, float) and -1.0 <= s <= 1.0 for s in sims)
