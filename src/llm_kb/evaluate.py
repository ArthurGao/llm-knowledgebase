"""Retrieval evaluation (design §14) on lite-eval's retrieval pack; needs the `eval` extra.

A golden set is a JSONL file of questions, each naming the KB file that answers it and a short
verbatim `evidence` quote from one of its lines. Labelling by quote, not by line numbers, keeps the
set valid while the KB is edited (the lite-rag convention). Each mode is one lite-eval run:

- `files`: a scripted replay of what agents do without the server: read the KB index (README.md),
  the project's README when the question is about one project, then the FILES_READ files that
  match most of the question's keywords, whole. A hit is a file read; its text is the whole file.
- `grep`, `bm25`, `hybrid`: `kb_search` as a client gets it (default k), each hit's text the
  lines it points to. A hit answers when its lines hold the quote.

Tokens (the run's `input_tokens`) are what the agent would put in its context, counted with one
fixed tokenizer: every file read, with line numbers as a Read tool shows them; or the search
response plus one `kb_read` of the top hit's section. No model is called.
"""

import asyncio
import json
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from lite_eval.contracts import Case, Output, Span, Trace, Usage
from lite_eval.datasets.local import load_dataset
from lite_eval.runner import RunOptions, RunResult, execute
from lite_eval.scorers.ranking import normalise
from lite_eval.store import load_run
from lite_eval.suite import load_suite

from llm_kb import __version__
from llm_kb.config import HookSettings, KbConfig, ProjectSettings
from llm_kb.enumerate import is_kb_file, list_kb_files
from llm_kb.errors import ConfigError
from llm_kb.hook import top_similarity
from llm_kb.index import query_terms
from llm_kb.search import Searcher
from llm_kb.service import KbService

Mode = Literal["files", "grep", "bm25", "hybrid"]
MODES: tuple[str, ...] = get_args(Mode)
FILES_READ = 3  # files mode: how many keyword-matching pages an agent reads whole
SCORERS = ["hit@1", "hit@3", "hit@5", "doc_hit@5"]
Counter = Callable[[str], int]

# Words of a question an agent would not grep for.
STOPWORDS = frozenset(
    """a an and are can could did do does for from has have how i in is it its my of on or our
    should that the their this to was what when where which who why will with would use used uses
    using run runs there these those than then be been into about any all not no""".split()
    + "什么 哪个 哪些 怎么 怎样 为什么 是否 可以 我们 这个 那个 一个 如何".split()
    + "的 了 吗 呢 是 在 和".split()
)
CJK = re.compile(r"[㐀-鿿]")


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    file: str  # KB-relative path of the page that answers it
    evidence: str  # a verbatim quote from one line of that page
    kind: str = "keyword"  # free label; reports group by it
    project: str = ""  # the question is asked from inside this project's repository
    source: str = ""  # where the question came from (a session date, "derived")


def load_golden(path: Path, root: Path, kb_cfg: KbConfig) -> list[Question]:
    """The questions, each checked against the KB: a set that does not match it measures nothing."""
    questions: list[Question] = []
    texts: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            q = Question(**json.loads(line))
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"{path}:{n}: not a golden question: {exc}") from exc
        if not is_kb_file(root, kb_cfg, q.file):
            raise ConfigError(f"{path}:{n}: {q.id}: {q.file} is not a file of this knowledge base")
        if q.file not in texts:
            texts[q.file] = normalise((root / q.file).read_text(encoding="utf-8"))
        if normalise(q.evidence) not in texts[q.file]:
            raise ConfigError(f"{path}:{n}: {q.id}: evidence is not in {q.file}: {q.evidence!r}")
        questions.append(q)
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: question ids repeat")
    if not questions:
        raise ConfigError(f"{path}: no questions")
    return questions


def keywords(question: str) -> list[str]:
    """What an agent would grep for: the question's words (jieba for Chinese), lowercased, without
    question words and fragments, in order, once each."""
    out: list[str] = []
    for term in query_terms(question):
        word = term.lower()
        short = len(word) < (2 if CJK.search(word) else 3)
        if word in STOPWORDS or short or not any(c.isalnum() for c in word) or word in out:
            continue
        out.append(word)
    return out


def kb_texts(root: Path, kb_cfg: KbConfig) -> dict[str, str]:
    """Every KB file's text, read once for a whole files-mode run."""
    texts = {}
    for rel in list_kb_files(root, kb_cfg):
        try:
            texts[rel] = (root / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return texts


def files_replay(
    texts: Mapping[str, str], q: Question, *, read_files: int = FILES_READ
) -> list[str]:
    """The pages an agent without the server reads, in order (see the module docstring); `texts`
    is every KB file (`kb_texts`)."""
    read = ["README.md"] if "README.md" in texts else []
    project_readme = f"projects/{q.project}/README.md"
    if q.project and project_readme in texts:
        read.append(project_readme)
    words = keywords(q.question)
    ranked: list[tuple[int, int, str]] = []
    for rel, text in texts.items():
        if rel in read:
            continue
        counts = [text.lower().count(w) for w in words]
        matched = sum(1 for c in counts if c)
        if matched:
            ranked.append((-matched, -sum(counts), rel))  # most keywords, then most matches
    return read + [rel for _, _, rel in sorted(ranked)[:read_files]]


def numbered(text: str) -> str:
    """A file as a Read tool shows it: each line after its number."""
    return "\n".join(f"{n}\t{line}" for n, line in enumerate(text.splitlines(), start=1))


def search_tokens(service: KbService, result: dict[str, Any], count: Counter) -> int:
    """The search response, plus one `kb_read` of the top hit's section, as a client receives them
    (structured content, JSON)."""
    tokens = count(json.dumps(result, ensure_ascii=False))
    if result["hits"]:
        top = result["hits"][0]
        section = service.read(top["path"], top["start_line"])
        tokens += count(json.dumps(section, ensure_ascii=False))
    return tokens


class KbTarget:
    """lite-eval target: one mode over one KB. The index is the caller's (`service`), opened once
    for every mode: two opens of one index would refuse each other."""

    name = "llm-kb"

    def __init__(
        self, mode: Mode, service: KbService, questions: dict[str, Question], count: Counter
    ):
        self.mode = mode
        self.service = service
        self.questions = questions
        self.count = count
        self.searcher = None if mode == "files" else service.searcher_for(mode)
        self.texts: dict[str, str] = {}  # files mode: every KB file; search: files hits point into

    def config(self) -> dict[str, Any]:
        return {"mode": self.mode, "k": self.service.cfg.search.default_k}

    def versions(self) -> dict[str, str]:
        return {"llm-kb": __version__}

    def info(self) -> dict[str, str]:
        return {"kb_root": str(self.service.root)}

    def billing(self) -> Literal["free"]:
        return "free"

    def setup_identity(self) -> dict[str, Any]:
        return {"mode": self.mode}

    async def setup(self, dataset: Any) -> None:
        if self.mode == "files":
            self.texts = kb_texts(self.service.root, self.service.kb_cfg)

    async def teardown(self) -> None:
        return None

    async def run(self, case: Case) -> Output:
        q = self.questions[case.id]
        hits, attrs = await asyncio.to_thread(
            self._files if self.searcher is None else self._search, q
        )
        # The value is the hit list the retrieval scorers read; how it was found rides in a span.
        span = Span(kind="retrieval", name=self.mode, attrs=attrs)
        trace = Trace(spans=[span], usage=Usage(input_tokens=attrs["tokens"]))
        return Output(case_id=case.id, value=hits, trace=trace)  # type: ignore[arg-type]

    def _files(self, q: Question) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        read = files_replay(self.texts, q)
        hits = [{"doc": rel, "text": self.texts[rel]} for rel in read]
        tokens = sum(self.count(numbered(self.texts[rel])) for rel in read)
        return hits, {"level": "files", "top_score": None, "tokens": tokens}

    def _search(self, q: Question) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        assert self.searcher is not None
        boost = None
        if q.project:  # asked from inside the project's repository: the cwd boost applies
            known = [p for p in self.service.cfg.projects if p.name == q.project]
            boost = known[0] if known else ProjectSettings(name=q.project, paths=[])
        result = asdict(self.searcher.search(q.question, boost=boost))
        hits = [
            {"doc": h["path"], "text": self._lines(h["path"], h["start_line"], h["end_line"])}
            for h in result["hits"]
        ]
        top = result["hits"][0]["score"] if result["hits"] else None
        tokens = search_tokens(self.service, result, self.count)
        # the hook (§12): what fires it, and the best similarity of an injected hit with the answer
        injected = result["hits"][:HOOK_K]
        evidence = normalise(q.evidence)
        answer = [
            h["similarity"]
            for h, x in zip(injected, hits, strict=False)
            if h["path"] == q.file and evidence in normalise(x["text"])
        ]
        return hits, {
            "level": result["level"],
            "top_score": top,
            "tokens": tokens,
            "top_similarity": top_similarity(h["similarity"] for h in injected),
            "answer_similarity": top_similarity(answer),
        }

    def _lines(self, rel: str, start: int, end: int) -> str:
        """Lines `start`..`end` of a hit's file, as it is on disk (read once per file)."""
        if rel not in self.texts:
            self.texts[rel] = (self.service.root / rel).read_text(encoding="utf-8")
        return "\n".join(self.texts[rel].splitlines()[start - 1 : end])


GENERATED = "llm-kb golden set (generated by llm-kb eval)"


def _write_dataset(runs: Path, name: str, questions: Sequence[Question]) -> Path:
    """The golden set as a lite-eval dataset, rewritten whole; a directory this command did not
    write is never replaced."""
    directory = runs / "datasets" / name
    meta_file = directory / "dataset.yaml"
    if directory.exists():
        try:
            ours = json.loads(meta_file.read_text("utf-8")).get("description") == GENERATED
        except (OSError, ValueError, AttributeError):
            ours = False
        if not ours:
            raise ConfigError(f"{directory} exists and was not written by llm-kb eval; use --runs")
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    meta = {"name": name, "version": "1", "pack": "retrieval", "description": GENERATED}
    (directory / "dataset.yaml").write_text(json.dumps(meta), "utf-8")  # JSON is YAML
    cases = [
        {
            "id": q.id,
            "input": {"query": q.question, **({"project": q.project} if q.project else {})},
            "expected": {"doc": q.file, "evidence": q.evidence},
            "tags": {"kind": q.kind},
        }
        for q in questions
    ]
    lines = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    (directory / "cases.jsonl").write_text(lines, "utf-8")
    return directory


def built_in_code(**config: Any) -> KbTarget:
    """The `python:` entry of the suite `llm-kb eval` writes: its targets share one open index, so
    the suite records the run but cannot rerun it."""
    raise ConfigError("this suite was generated by `llm-kb eval`; run that command instead")


def evaluate(
    service: KbService,
    questions: Sequence[Question],
    *,
    modes: Sequence[str],
    runs: Path,
    count: Counter,
    name: str = "golden",
) -> list[RunResult]:
    """One lite-eval run per mode, in the order given, under `runs/`."""
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ConfigError(f"unknown mode {unknown}; modes: {list(MODES)}")
    _write_dataset(runs, name, questions)
    suite = {
        "schema_version": 1,
        "name": f"llm-kb-{name}",
        "pack": "retrieval",
        "dataset": f"../datasets/{name}",
        "targets": [
            {
                "python": "llm_kb.evaluate:built_in_code",
                "configs": [{"name": m, "mode": m} for m in modes],
            }
        ],
        "scorers": SCORERS,
        "concurrency": 1,
        "cache": "off",  # the KB changes between runs: never reuse an older run's outputs
    }
    suite_path = runs / "suites" / f"{name}.yaml"
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    suite_path.write_text(json.dumps(suite, indent=2), "utf-8")
    loaded = load_suite(suite_path, runs)
    dataset = load_dataset(loaded.dataset_path)
    by_id = {q.id: q for q in questions}
    targets = [(m, KbTarget(m, service, by_id, count)) for m in modes]  # type: ignore[arg-type]
    results = asyncio.run(execute(loaded, dataset, targets, RunOptions(ci=False)))
    order = {m: i for i, m in enumerate(modes)}
    return sorted(results, key=lambda r: order[str(r.record.target.config["name"])])


def table(results: Sequence[RunResult]) -> str:
    """A Markdown table, one row per mode, then hit@5 per question kind."""
    kinds = sorted({k for r in results for k in r.record.summary.groups.get("kind", {})})
    head = ["mode", *SCORERS, "tokens / question", *(f"hit@5 {k}" for k in kinds)]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        s = r.record.summary
        cells = [str(r.record.target.config["mode"])]
        cells += [f"{s.metrics[m].value:.2f}" for m in SCORERS]
        cells.append(f"{r.record.cost.input_tokens / max(s.n_cases, 1):.0f}")
        by_kind = s.groups.get("kind", {})
        cells += [f"{by_kind[k]['hit@5']:.2f}" if k in by_kind else "—" for k in kinds]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


@dataclass(frozen=True)
class Threshold:
    threshold: float
    answered: float  # share of KB questions whose hits fire and hold the answer
    fired: float  # share of KB questions whose hits fire at all
    false_fires: float  # share of non-KB prompts whose hits fire


def thresholds(
    positives: Sequence[tuple[float | None, float | None]], negatives: Sequence[float | None]
) -> list[Threshold]:
    """For the auto-retrieval hook (§12), which injects the hits whose similarity reaches the
    threshold (`llm_kb.hook.select`): at each candidate threshold, what that would bring.
    `positives`: per KB question, (best similarity of its hits, best similarity of a hit holding
    the answer); `negatives`: best similarity per prompt the KB cannot answer. None: no such
    hit, so it never fires (or is never answered)."""

    def fires(score: float | None, t: float) -> bool:
        return score is not None and score >= t

    scores = [s for pair in positives for s in pair] + list(negatives)
    candidates = sorted({s for s in scores if s is not None}, reverse=True)
    n_pos, n_neg = max(len(positives), 1), max(len(negatives), 1)
    return [
        Threshold(
            threshold=t,
            answered=sum(1 for _, a in positives if fires(a, t)) / n_pos,
            fired=sum(1 for s, _ in positives if fires(s, t)) / n_pos,
            false_fires=sum(1 for s in negatives if fires(s, t)) / n_neg,
        )
        for t in candidates
    ]


HOOK_K = HookSettings().k  # hits the auto-retrieval hook asks for


def _float(value: object) -> float | None:
    return value if isinstance(value, float) else None  # spans come back as JSON


def _hook_rows(result: RunResult, searcher: Searcher, negatives: Sequence[str]) -> list[Threshold]:
    """The hook's trade-off on one search mode's run: its KB questions against `negatives`."""
    spans = [o.trace.spans[0].attrs for o in load_run(result.directory).outputs]
    positives = [
        (_float(a.get("top_similarity")), _float(a.get("answer_similarity"))) for a in spans
    ]
    neg_scores: list[float | None] = []
    for prompt in negatives:
        hits = searcher.search(prompt, k=HOOK_K).hits
        neg_scores.append(top_similarity(h.similarity for h in hits))
    return thresholds(positives, neg_scores)


def report(results: Sequence[RunResult], service: KbService, negatives: Sequence[str]) -> str:
    """The table, then the hook thresholds (§12) of the last search mode run."""
    n = results[0].record.summary.n_cases if results else 0
    out = [
        table(results),
        "",
        f"{n} questions, {len(negatives)} prompts the KB cannot answer. A hit answers when its "
        "lines (search) or its file (files mode) hold the evidence quote; tokens are counted with "
        "one fixed tokenizer (module docstring of llm_kb.evaluate).",
    ]
    hybrid = [r for r in results if r.record.target.config["mode"] == "hybrid"]
    if negatives and not hybrid:
        out += ["", "(The hook threshold needs a hybrid run: its signal is the vector similarity.)"]
    if hybrid and negatives:
        last = hybrid[-1]
        searcher = service.searcher_for("hybrid")
        out += [
            "",
            "## Hook threshold (hybrid, vector similarity)",
            "",
            f"Inject the top {HOOK_K} hits whose vector similarity is at least the threshold. "
            "answered: KB questions whose answer is injected; fired: KB questions that inject "
            "anything; false fires: other prompts that inject anything.",
            "",
            "| threshold | answered | fired | false fires |",
            "|---|---|---|---|",
        ]
        out += [
            f"| {t.threshold:.4f} | {t.answered:.2f} | {t.fired:.2f} | {t.false_fires:.2f} |"
            for t in _hook_rows(last, searcher, negatives)
        ]
    return "\n".join(out)


def default_counter() -> Counter:
    """The fixed tokenizer: bge-m3's (the embedding model's, already on this machine), read from
    the Hugging Face cache without the network."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache("BAAI/bge-m3", "tokenizer.json")
    if not isinstance(path, str):
        raise ConfigError(
            "bge-m3's tokenizer.json is not in the Hugging Face cache; pass --tokenizer"
        )
    return counter_from(Path(path))


def counter_from(path: Path) -> Counter:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)
