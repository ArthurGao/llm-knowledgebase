import tomllib
from pathlib import Path

import llm_kb


def test_version_is_set() -> None:
    assert llm_kb.__version__ == "0.1.0"


def test_version_matches_the_package_metadata() -> None:
    # the release wheel's version (pyproject) and `llm-kb --version` must not drift apart
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as f:
        assert tomllib.load(f)["project"]["version"] == llm_kb.__version__
