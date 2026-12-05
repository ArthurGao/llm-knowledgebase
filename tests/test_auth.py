import os
import stat
from collections.abc import Callable
from pathlib import Path

from llm_kb.auth import ensure_token, proof, read_token, token_path
from llm_kb.config import MachineConfig

MachineCfg = Callable[..., MachineConfig]


def test_ensure_token_creates_a_private_file_once(
    tmp_path: Path, machine_config: MachineCfg
) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = machine_config(kb)
    assert read_token(cfg) is None
    token = ensure_token(cfg)
    assert len(token) >= 32
    assert stat.S_IMODE(token_path(cfg).stat().st_mode) == 0o600
    assert ensure_token(cfg) == token == read_token(cfg)
    assert token_path(cfg).parent == cfg.index_dir.parent  # beside the index, outside the KB


def test_proof_depends_on_token_and_nonce() -> None:
    assert proof("t1", "n1") == proof("t1", "n1")
    assert proof("t1", "n1") != proof("t2", "n1")
    assert proof("t1", "n1") != proof("t1", "n2")


def test_ensure_token_survives_a_leftover_temp_file(
    tmp_path: Path, machine_config: MachineCfg
) -> None:
    """A crashed start (or a second thread) left a temp file behind: the token is still created."""
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = machine_config(kb)
    path = token_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(f"{path.name}.{os.getpid()}.tmp").write_text("")
    assert len(ensure_token(cfg)) == 64 and read_token(cfg) is not None
