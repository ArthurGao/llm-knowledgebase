from pathlib import Path

from llm_kb.config import KbConfig, RemotePolicy, ScopeRule
from llm_kb.paths import classify, glob_match, resolve_inside

OWNER_RULES = KbConfig(
    scopes=[
        ScopeRule(pattern="projects/{project}/**", scope="project"),
        ScopeRule(pattern="global/**", scope="global"),
    ],
    remote=RemotePolicy(read_deny=["global/machine/**", "global/accounts/**", "inbox/**"]),
)


def test_glob_match_captures_project() -> None:
    assert glob_match("projects/{project}/**", "projects/alpha/a/b.md") == {"project": "alpha"}


def test_glob_match_star_is_one_segment() -> None:
    assert glob_match("global/*", "global/a/b.md") is None
    assert glob_match("global/*", "global/a.md") == {}


def test_glob_match_double_star_matches_any_depth_including_none() -> None:
    assert glob_match("**/*.md", "a.md") == {}
    assert glob_match("**/*.md", "x/y/z.md") == {}
    assert glob_match("**/CLAUDE.md", "projects/a/CLAUDE.md") == {}
    assert glob_match("**/*.md", "a.txt") is None


def test_classify_first_rule_wins_and_remote_visibility() -> None:
    m = classify("global/machine/ports.md", OWNER_RULES)
    assert (m.scope, m.project, m.area, m.remote_visible) == (
        "global",
        "",
        "global/machine",
        False,
    )
    p = classify("projects/alpha/README.md", OWNER_RULES)
    assert (p.scope, p.project, p.area, p.remote_visible) == (
        "project",
        "alpha",
        "projects/alpha",
        True,
    )


def test_classify_unmatched_is_root() -> None:
    m = classify("README.md", OWNER_RULES)
    assert (m.scope, m.project, m.area, m.remote_visible) == ("root", "", "", True)


def test_resolve_inside_refuses_escape(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.md").write_text("x")
    assert resolve_inside(root, "a.md") == (root / "a.md").resolve()
    assert resolve_inside(root, "../x.md") is None
    assert resolve_inside(root, "/etc/passwd") is None
    (tmp_path / "outside.md").write_text("secret")
    (root / "link.md").symlink_to(tmp_path / "outside.md")
    assert resolve_inside(root, "link.md") is None
