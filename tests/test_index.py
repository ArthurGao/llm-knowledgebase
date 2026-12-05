from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import DownEmbedder
from lite_rag.embedding import build_embedder

from llm_kb.config import MachineConfig
from llm_kb.index import EmbedderDown, Index, literag_settings
from llm_kb.paths import DocMeta

MachineCfg = Callable[..., MachineConfig]
VISIBLE = DocMeta("global", "", "global", True)
HIDDEN = DocMeta("global", "", "global/machine", False)
PORTS = "# Machine\n\n## Ports\n\nport 8770 here for the local listener\n"


def _index(tmp_path: Path, machine_config: MachineCfg, emb: DownEmbedder) -> Index:
    kb = tmp_path / "kb"
    kb.mkdir(exist_ok=True)
    return Index.open(machine_config(kb), embedder=emb)


def test_index_upsert_then_search_returns_offsets(
    tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    ix = _index(tmp_path, machine_config, embedder)
    ix.upsert("a.md", "Machine", PORTS, VISIBLE)
    hits = ix.search("port 8770", k=5, mode="hybrid", where=None)
    assert hits[0].doc_id == "a.md"
    assert hits[0].heading_path[-1] == "Ports"
    assert "8770" in PORTS[hits[0].start : hits[0].end]


def test_index_bm25_works_with_embedder_down(
    tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    ix = _index(tmp_path, machine_config, embedder)
    ix.upsert("a.md", "Machine", PORTS, VISIBLE)
    embedder.down = True
    assert [h.doc_id for h in ix.search("8770", k=5, mode="bm25", where=None)] == ["a.md"]
    with pytest.raises(EmbedderDown):
        ix.search("8770", k=5, mode="hybrid", where=None)


def test_index_bm25_works_with_embedder_down_after_restart(
    tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    _index(tmp_path, machine_config, embedder).upsert("a.md", "Machine", PORTS, VISIBLE)
    down = DownEmbedder()
    down.down = True
    ix = _index(tmp_path, machine_config, down)  # a fresh process: nothing cached
    assert [h.doc_id for h in ix.search("8770", k=5, mode="bm25", where=None)] == ["a.md"]


def test_index_upsert_embedder_down_raises(
    tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    ix = _index(tmp_path, machine_config, embedder)
    ix.upsert("a.md", "Machine", PORTS, VISIBLE)
    embedder.down = True
    with pytest.raises(EmbedderDown):
        ix.upsert("b.md", "B", "# B\n\nunique zebra words\n", VISIBLE)
    assert ix.search("zebra", k=5, mode="bm25", where=None) == []


def test_index_search_before_any_document_is_empty(
    tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    assert (
        _index(tmp_path, machine_config, embedder).search("x", k=5, mode="bm25", where=None) == []
    )


def test_index_where_filters_remote_visible(
    tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder
) -> None:
    ix = _index(tmp_path, machine_config, embedder)
    ix.upsert("pub.md", "P", "# P\n\nport notes\n", VISIBLE)
    ix.upsert("priv.md", "Q", "# Q\n\nport notes\n", HIDDEN)
    hits = ix.search("port notes", k=5, mode="bm25", where={"remote_visible": True})
    assert [h.doc_id for h in hits] == ["pub.md"]


def test_index_delete(tmp_path: Path, machine_config: MachineCfg, embedder: DownEmbedder) -> None:
    ix = _index(tmp_path, machine_config, embedder)
    ix.upsert("a.md", "Machine", PORTS, VISIBLE)
    ix.delete("a.md")
    assert ix.search("8770", k=5, mode="bm25", where=None) == []


def test_index_ignores_literag_env(
    tmp_path: Path,
    machine_config: MachineCfg,
    embedder: DownEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITERAG_STORE__BACKEND", "postgres")
    ix = _index(tmp_path, machine_config, embedder)
    ix.upsert("a.md", "Machine", PORTS, VISIBLE)
    assert (tmp_path / "index" / "lite_rag").is_dir()


def test_real_embedder_knows_its_dimension_without_network(
    tmp_path: Path, machine_config: MachineCfg
) -> None:
    # lite-rag asks the embedder for its size before every search, bm25 included (design §7.4).
    # With `dimensions` set it must answer without calling the (here unreachable) service.
    cfg = machine_config(tmp_path)
    cfg = cfg.model_copy(
        update={"embedding": cfg.embedding.model_copy(update={"base_url": "http://127.0.0.1:9"})}
    )
    assert build_embedder(literag_settings(cfg).embedding).dim == 1024
