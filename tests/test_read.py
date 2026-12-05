from pathlib import Path

import pytest
from conftest import MakeKb

from llm_kb.config import KbConfig, RemotePolicy
from llm_kb.errors import LlmKbError, PathRefused
from llm_kb.read import read_lines

DOC = "# T\n\nintro\n\n## A\n\na1\na2\n\n## B\n\nb1\n\n### B.1\n\nb11\n\n## C\n\nc1\n"
CFG = KbConfig(remote=RemotePolicy(read_deny=["global/machine/**"]))


def test_read_default_range_is_section(make_kb: MakeKb) -> None:
    root = make_kb({"doc.md": DOC})
    r = read_lines(root, CFG, "doc.md", start_line=10)  # "## B"
    assert (r.start_line, r.end_line, r.total_lines) == (10, 16, 20)
    assert r.text.splitlines()[0] == "10\t## B"
    assert "## C" not in r.text and "### B.1" in r.text


def test_read_explicit_range_and_cap(make_kb: MakeKb) -> None:
    root = make_kb({"doc.md": DOC})
    r = read_lines(root, CFG, "doc.md", start_line=2, end_line=4)
    assert r.text == "2\t\n3\tintro\n4\t"
    capped = read_lines(root, CFG, "doc.md", start_line=1, end_line=20, max_lines=5)
    assert (capped.start_line, capped.end_line) == (1, 5)


def test_read_whole_file_by_default(make_kb: MakeKb) -> None:
    root = make_kb({"doc.md": DOC})
    r = read_lines(root, CFG, "doc.md")
    assert (r.start_line, r.end_line) == (1, 20)


def test_read_refuses_escape_and_remote_denied(make_kb: MakeKb, tmp_path: Path) -> None:
    root = make_kb({"doc.md": DOC, "global/machine/ports.md": "# P\n\n8770\n"})
    (tmp_path / "outside.md").write_text("secret")
    with pytest.raises(PathRefused):
        read_lines(root, CFG, "../outside.md")
    with pytest.raises(PathRefused):
        read_lines(root, CFG, "global/machine/ports.md", remote=True)
    assert "8770" in read_lines(root, CFG, "global/machine/ports.md").text


def test_read_refuses_gitignored_and_non_kb_files(make_kb: MakeKb) -> None:
    root = make_kb({"doc.md": DOC, ".gitignore": "*.local.md\n", "notes.txt": "x"})
    (root / "secret.local.md").write_text("key=1")
    with pytest.raises(PathRefused):
        read_lines(root, CFG, "secret.local.md")
    with pytest.raises(PathRefused):
        read_lines(root, CFG, "notes.txt")


def test_read_refuses_internal_symlink_to_denied_file(make_kb: MakeKb) -> None:
    root = make_kb({"doc.md": DOC, "global/machine/ports.md": "# P\n\n8770\n"})
    (root / "alias.md").symlink_to(root / "global/machine/ports.md")
    with pytest.raises(PathRefused):
        read_lines(root, CFG, "alias.md", remote=True)
    with pytest.raises(PathRefused):
        read_lines(root, CFG, "alias.md")


def test_read_unreadable_file_is_llmkb_error(make_kb: MakeKb) -> None:
    root = make_kb({"doc.md": DOC})
    (root / "doc.md").chmod(0)
    try:
        with pytest.raises(LlmKbError, match=r"doc\.md: cannot read"):
            read_lines(root, CFG, "doc.md")
    finally:
        (root / "doc.md").chmod(0o644)
