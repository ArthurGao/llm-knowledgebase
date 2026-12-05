from pathlib import Path

import pytest

from llm_kb.config import (
    MachineConfig,
    ProjectSettings,
    load_kb_config,
    load_machine_config,
    project_for_cwd,
)
from llm_kb.errors import ConfigError

KB_TOML = """
version = 1
include = ["**/*.md"]

[[scopes]]
pattern = "projects/{project}/**"
scope = "project"
[[scopes]]
pattern = "global/**"
scope = "global"

[remote]
read_deny = ["global/machine/**", "global/accounts/**", "inbox/**"]
write_deny = ["global/machine/**"]

[write]
guidelines = "WRITING-GUIDE.md"
inbox = "inbox/"
"""


def test_kb_config_defaults_when_file_missing(tmp_path: Path) -> None:
    cfg = load_kb_config(tmp_path)
    assert cfg.include == ["**/*.md"]
    assert cfg.scopes == []
    assert cfg.remote.read_deny == []


def test_kb_config_parses_scopes_and_remote(tmp_path: Path) -> None:
    (tmp_path / ".llm-kb.toml").write_text(KB_TOML)
    cfg = load_kb_config(tmp_path)
    assert cfg.scopes[0].pattern == "projects/{project}/**"
    assert cfg.scopes[0].scope == "project"
    assert "inbox/**" in cfg.remote.read_deny
    assert cfg.write.guidelines == "WRITING-GUIDE.md"
    assert cfg.write.max_bytes == 20000


def test_kb_config_unknown_version_refused(tmp_path: Path) -> None:
    (tmp_path / ".llm-kb.toml").write_text("version = 2\n")
    with pytest.raises(ConfigError, match=r"\.llm-kb\.toml"):
        load_kb_config(tmp_path)


def _write_machine(path: Path, kb_root: str, index_dir: str) -> Path:
    path.write_text(f'kb_root = "{kb_root}"\nindex_dir = "{index_dir}"\n')
    return path


def test_machine_config_expands_home_and_resolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "kb").mkdir()
    cfg_file = _write_machine(tmp_path / "config.toml", "~/kb", "~/index")
    cfg = load_machine_config(cfg_file)
    assert cfg.kb_root == (tmp_path / "kb").resolve()
    assert cfg.index_dir == (tmp_path / "index").resolve()
    assert cfg.search.backend == "hybrid"
    assert cfg.embedding.dimensions == 1024


def test_machine_config_refuses_index_inside_kb(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg_file = _write_machine(tmp_path / "config.toml", str(kb), str(kb / ".index"))
    with pytest.raises(ConfigError) as err:
        load_machine_config(cfg_file)
    assert str(kb.resolve()) in str(err.value)
    assert str((kb / ".index").resolve()) in str(err.value)


def test_machine_config_refuses_missing_kb_root(tmp_path: Path) -> None:
    cfg_file = _write_machine(tmp_path / "config.toml", str(tmp_path / "nope"), str(tmp_path / "i"))
    with pytest.raises(ConfigError, match="kb_root"):
        load_machine_config(cfg_file)


def test_machine_config_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg_file = _write_machine(tmp_path / "elsewhere.toml", str(kb), str(tmp_path / "idx"))
    monkeypatch.setenv("LLM_KB_CONFIG", str(cfg_file))
    assert load_machine_config().kb_root == kb.resolve()


def test_projects_config_loads_and_expands(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg_file = tmp_path / "c.toml"
    cfg_file.write_text(
        f'kb_root = "{kb}"\nindex_dir = "{tmp_path / "ix"}"\n'
        '[[projects]]\nname = "alpha"\npaths = ["~/code/alpha"]\nsearch_scope = "own"\n'
    )
    cfg = load_machine_config(cfg_file)
    assert [(p.name, p.search_scope) for p in cfg.projects] == [("alpha", "own")]
    assert cfg.projects[0].paths == [(Path.home() / "code/alpha").resolve()]


def test_project_for_cwd_longest_prefix(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    x = tmp_path / "code/x"
    cfg = MachineConfig(
        kb_root=kb,
        index_dir=tmp_path / "ix",
        projects=[
            ProjectSettings(name="a", paths=[x]),
            ProjectSettings(name="b", paths=[x / "sub"]),
        ],
    )
    found = project_for_cwd(cfg, x / "sub/deep")
    assert found is not None and found.name == "b"
    found = project_for_cwd(cfg, x / "y")
    assert found is not None and found.name == "a"
    assert project_for_cwd(cfg, tmp_path / "elsewhere") is None
    assert project_for_cwd(cfg, tmp_path / "code/xy") is None  # a prefix of the name, not a parent
