from pathlib import Path

import pytest
from conftest import MakeKb, git

from llm_kb.config import KbConfig
from llm_kb.enumerate import is_kb_file, list_kb_files

CFG = KbConfig()


def test_list_includes_untracked_not_ignored(make_kb: MakeKb) -> None:
    root = make_kb({"a.md": "a"})
    (root / "new.md").write_text("new")
    assert list_kb_files(root, CFG) == ["a.md", "new.md"]


def test_list_excludes_gitignored_untracked(make_kb: MakeKb) -> None:
    root = make_kb({"a.md": "a", ".gitignore": "*.local.md\n"})
    (root / "secret.local.md").write_text("key")
    assert list_kb_files(root, CFG) == ["a.md"]


def test_list_excludes_tracked_then_ignored(make_kb: MakeKb) -> None:
    root = make_kb({"a.md": "a", "old.local.md": "key"})
    (root / ".gitignore").write_text("*.local.md\n")
    assert "old.local.md" not in list_kb_files(root, CFG)
    assert list_kb_files(root, CFG) == ["a.md"]


def test_list_skips_symlink_escaping_root(make_kb: MakeKb, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.md").write_text("secret")
    root = make_kb({"a.md": "a"})
    (root / "link.md").symlink_to(outside / "x.md")
    (root / "dirlink").symlink_to(outside)
    assert list_kb_files(root, CFG) == ["a.md"]


def test_list_without_git_walks_folder(make_kb: MakeKb) -> None:
    root = make_kb(
        {"a.md": "a", "sub/b.md": "b", "c.txt": "c", "skip/d.md": "d"},
        use_git=False,
        kb_toml='exclude = ["skip/**"]\n',
    )
    cfg = KbConfig(exclude=["skip/**"])
    assert list_kb_files(root, cfg) == ["a.md", "sub/b.md"]


def test_list_drops_paths_deleted_on_disk(make_kb: MakeKb) -> None:
    root = make_kb({"a.md": "a", "b.md": "b"})
    (root / "b.md").unlink()
    assert list_kb_files(root, CFG) == ["a.md"]


def test_list_never_reads_git_dir(make_kb: MakeKb) -> None:
    root = make_kb({"a.md": "a"}, use_git=False)
    git(root, "init", "-q")
    (root / ".git" / "x.md").write_text("internal")
    assert list_kb_files(root, CFG) == ["a.md"]


@pytest.mark.parametrize("use_git", [True, False])
def test_is_kb_file_agrees_with_listing(make_kb: MakeKb, tmp_path: Path, use_git: bool) -> None:
    root = make_kb(
        {
            "a.md": "a",
            "sub/b.md": "b",
            "tracked.local.md": "t",
            "notes.txt": "x",
            ".gitignore": "*.local.md\nbuild/\n",
        },
        use_git=use_git,
    )
    (root / "untracked.local.md").write_text("u")
    (root / "build").mkdir()
    (root / "build/out.md").write_text("o")
    (root / "new.md").write_text("n")
    (tmp_path / "outside.md").write_text("o")
    (root / "link.md").symlink_to(tmp_path / "outside.md")
    listed = set(list_kb_files(root, KbConfig()))
    probes = [
        "a.md",
        "sub/b.md",
        "tracked.local.md",
        "untracked.local.md",
        "notes.txt",
        "build/out.md",
        "new.md",
        "link.md",
        "missing.md",
        ".git/HEAD",
        "sub",
    ]
    assert {p for p in probes if is_kb_file(root, KbConfig(), p)} == listed & set(probes)


def test_is_kb_file_refuses_non_canonical_paths(make_kb: MakeKb) -> None:
    root = make_kb({"sub/b.md": "b"})
    for rel in ["./sub/b.md", "sub//b.md", "sub/./b.md", "/sub/b.md", "sub/../sub/b.md", ""]:
        assert not is_kb_file(root, KbConfig(), rel), rel
    assert is_kb_file(root, KbConfig(), "sub/b.md")
