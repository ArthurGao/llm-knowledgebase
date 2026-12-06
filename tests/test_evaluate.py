import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from conftest import DownEmbedder, MakeKb
from lite_eval.store import load_run

from llm_kb.config import KbConfig, MachineConfig, ProjectSettings
from llm_kb.errors import ConfigError
from llm_kb.evaluate import (
    Question,
    Threshold,
    evaluate,
    files_replay,
    kb_texts,
    keywords,
    load_golden,
    report,
    search_tokens,
    table,
    thresholds,
)
from llm_kb.index import Index
from llm_kb.service import KbService

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "eval-golden.jsonl"
KB_TOML = """
[[scopes]]
pattern = "projects/{project}/**"
scope = "project"
[[scopes]]
pattern = "global/**"
scope = "global"
"""
MachineCfg = Callable[..., MachineConfig]


def words(text: str) -> int:
    """A stand-in tokenizer: whitespace-separated words."""
    return len(text.split())


@pytest.fixture
def kb(make_kb: MakeKb) -> Path:
    files = {
        str(p.relative_to(FIXTURES / "eval-kb")): p.read_text(encoding="utf-8")
        for p in (FIXTURES / "eval-kb").rglob("*.md")
    }
    return make_kb(files, kb_toml=KB_TOML)


@pytest.fixture
def service(kb: Path, machine_config: MachineCfg, embedder: DownEmbedder) -> Iterator[KbService]:
    cfg = machine_config(kb).model_copy(
        update={"projects": [ProjectSettings(name="alpha", paths=[kb / "nowhere"])]}
    )
    svc = KbService(cfg, Index.open(cfg, embedder=embedder))
    svc.reconcile()
    yield svc
    svc.close()


def _q(**kw: str) -> Question:
    base = {"id": "x", "question": "q", "file": "README.md", "evidence": "synthetic KB"}
    return Question(**(base | kw))


def test_load_golden_reads_each_question(kb: Path) -> None:
    questions = load_golden(GOLDEN, kb, KbConfig())
    assert [q.id for q in questions] == ["port", "native", "alpha-http"]
    assert questions[2].project == "alpha"
    assert questions[0].kind == "identifier"


def test_load_golden_refuses_a_quote_not_in_its_file(kb: Path, tmp_path: Path) -> None:
    bad = tmp_path / "golden.jsonl"
    row = {"id": "a", "question": "q", "file": "global/machine/ports.md", "evidence": "9999 |"}
    bad.write_text(json.dumps(row) + "\n")
    with pytest.raises(ConfigError, match=r"evidence is not in global/machine/ports\.md"):
        load_golden(bad, kb, KbConfig())


def test_load_golden_refuses_a_file_outside_the_kb(kb: Path, tmp_path: Path) -> None:
    bad = tmp_path / "golden.jsonl"
    row = {"id": "a", "question": "q", "file": "../secret.md", "evidence": "x"}
    bad.write_text(json.dumps(row) + "\n")
    with pytest.raises(ConfigError, match="not a file of this knowledge base"):
        load_golden(bad, kb, KbConfig())


def test_keywords_drop_question_words() -> None:
    assert keywords("Which port does the knowledge base listener use?") == [
        "port",
        "knowledge",
        "base",
        "listener",
    ]


def test_files_replay_reads_the_index_then_the_best_keyword_files(kb: Path) -> None:
    q = _q(question="Which port does the knowledge base listener use?")
    read = files_replay(kb_texts(kb, KbConfig()), q)
    assert read[0] == "README.md"
    assert read[1] == "global/machine/ports.md"  # matches the most keywords
    assert len(read) == len(set(read)) <= 4


def test_files_replay_reads_the_project_readme_second(kb: Path) -> None:
    q = _q(question="Which port does the listener use?", project="alpha")
    assert files_replay(kb_texts(kb, KbConfig()), q)[:3] == [
        "README.md",
        "projects/alpha/README.md",
        "global/machine/ports.md",
    ]


def test_search_tokens_are_the_response_plus_one_section_read(service: KbService) -> None:
    result = service.search("knowledge base listener port")
    top = result["hits"][0]
    section = service.read(top["path"], top["start_line"])
    expected = words(json.dumps(result, ensure_ascii=False)) + words(
        json.dumps(section, ensure_ascii=False)
    )
    assert search_tokens(service, result, words) == expected
    assert search_tokens(service, {"level": "grep", "hits": []}, words) == words(
        json.dumps({"level": "grep", "hits": []})
    )


def test_evaluate_measures_every_mode_on_the_synthetic_kb(
    service: KbService, tmp_path: Path
) -> None:
    questions = load_golden(GOLDEN, service.root, service.kb_cfg)
    results = evaluate(
        service, questions, modes=["files", "grep", "bm25"], runs=tmp_path / "runs", count=words
    )
    by_mode = {str(r.record.target.config["mode"]): r for r in results}
    assert list(by_mode) == ["files", "grep", "bm25"]
    for mode in ("files", "bm25"):
        assert by_mode[mode].record.summary.metrics["hit@5"].value == 1.0, mode
    # files mode reads whole pages; search reads a response and one section
    files_tokens = by_mode["files"].record.cost.input_tokens
    assert by_mode["bm25"].record.cost.input_tokens < files_tokens
    spans = {o.case_id: o.trace.spans[0] for o in load_run(by_mode["bm25"].directory).outputs}
    assert spans["port"].attrs["level"] == "bm25"
    assert isinstance(spans["port"].attrs["top_score"], float)
    assert spans["port"].attrs["top_similarity"] is None  # bm25: no vector path
    rendered = table(results)
    assert rendered.splitlines()[0].startswith("| mode | hit@1 | hit@3 | hit@5 |")
    assert "| files |" in rendered and "| bm25 |" in rendered


def test_evaluate_refuses_an_unknown_mode(service: KbService, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown mode"):
        evaluate(service, [_q()], modes=["vector"], runs=tmp_path, count=words)


def test_thresholds_trade_answered_questions_against_false_fires() -> None:
    # (best similarity, best similarity of a hit with the answer)
    positives = [(0.9, 0.9), (0.5, 0.5), (0.4, None)]
    rows = {t.threshold: t for t in thresholds(positives, [0.45, 0.1])}
    assert rows[0.5] == Threshold(threshold=0.5, answered=2 / 3, fired=2 / 3, false_fires=0.0)
    assert rows[0.45] == Threshold(threshold=0.45, answered=2 / 3, fired=2 / 3, false_fires=0.5)
    assert rows[0.1] == Threshold(threshold=0.1, answered=2 / 3, fired=1.0, false_fires=1.0)


def test_report_adds_the_hook_thresholds_of_the_last_search_mode(
    service: KbService, tmp_path: Path
) -> None:
    questions = load_golden(GOLDEN, service.root, service.kb_cfg)
    results = evaluate(
        service, questions, modes=["files", "hybrid", "bm25"], runs=tmp_path / "runs", count=words
    )
    negatives = (FIXTURES / "eval-negatives.txt").read_text().splitlines()
    text = report(results, service, negatives)
    assert text.startswith("| mode |")
    assert "3 questions, 2 prompts the KB cannot answer" in text
    # the hook's signal is the vector similarity (K7): only a hybrid run has it, even if not last
    section = text.split("## Hook threshold (hybrid, vector similarity)")[1]
    rows = [r for r in section.splitlines() if r.startswith("| ") and "threshold" not in r]
    assert rows, section
    # every KB question's top score is a candidate: at the lowest, all three fire
    assert rows[-1].split("|")[3].strip() == "1.00"


def test_a_search_without_hits_never_fires() -> None:
    rows = thresholds([(0.5, 0.5), (None, None)], [None, 0.2])
    assert [t.threshold for t in rows] == [0.5, 0.2]
    assert rows[-1] == Threshold(threshold=0.2, answered=0.5, fired=0.5, false_fires=0.5)


def test_evaluate_refuses_to_replace_a_dataset_it_did_not_write(
    service: KbService, tmp_path: Path
) -> None:
    theirs = tmp_path / "runs" / "datasets" / "eval-golden"
    theirs.mkdir(parents=True)
    (theirs / "dataset.yaml").write_text("name: eval-golden\nversion: '1'\n")
    questions = load_golden(GOLDEN, service.root, service.kb_cfg)
    with pytest.raises(ConfigError, match="not written by llm-kb eval"):
        evaluate(
            service,
            questions,
            modes=["grep"],
            runs=tmp_path / "runs",
            count=words,
            name="eval-golden",
        )
    assert (theirs / "dataset.yaml").is_file()


def test_report_says_the_hook_needs_a_hybrid_run(service: KbService, tmp_path: Path) -> None:
    questions = load_golden(GOLDEN, service.root, service.kb_cfg)
    results = evaluate(service, questions, modes=["bm25"], runs=tmp_path / "runs", count=words)
    text = report(results, service, ["what is the capital of France"])
    assert "## Hook threshold" not in text
    assert "hook threshold needs a hybrid run" in text


def test_an_answer_below_the_threshold_is_not_injected() -> None:
    # the hook injects only the hits at or above the threshold (llm_kb.hook.select): a question
    # whose answer is a weaker hit than its best one fires without being answered
    rows = {t.threshold: t for t in thresholds([(0.7, 0.5)], [])}
    assert rows[0.7] == Threshold(threshold=0.7, answered=0.0, fired=1.0, false_fires=0.0)
    assert rows[0.5] == Threshold(threshold=0.5, answered=1.0, fired=1.0, false_fires=0.0)


def test_hybrid_spans_carry_the_hooks_similarities(service: KbService, tmp_path: Path) -> None:
    questions = load_golden(GOLDEN, service.root, service.kb_cfg)
    [result] = evaluate(service, questions, modes=["hybrid"], runs=tmp_path / "runs", count=words)
    spans = {o.case_id: o.trace.spans[0].attrs for o in load_run(result.directory).outputs}
    port = spans["port"]
    assert isinstance(port["top_similarity"], float)
    assert isinstance(port["answer_similarity"], float)
    assert port["answer_similarity"] <= port["top_similarity"]
