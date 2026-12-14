"""The release version must agree across pyproject.toml, featlens and CITATION.cff."""

import re
from pathlib import Path

import featlens

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_version():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
        assert match, "no version field in pyproject.toml"
        return match.group(1)
    with open(ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]["version"]


def _citation_version():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\S+)\s*$", text, re.MULTILINE)
    assert match, "no version field in CITATION.cff"
    return match.group(1).strip("\"'")


def test_version_matches_across_metadata_files():
    versions = {
        "pyproject.toml": _pyproject_version(),
        "featlens.__version__": featlens.__version__,
        "CITATION.cff": _citation_version(),
    }
    assert len(set(versions.values())) == 1, f"version mismatch: {versions}"


def test_changelog_has_heading_for_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(featlens.__version__)}\]", text, re.MULTILINE), (
        f"CHANGELOG.md has no '## [{featlens.__version__}]' heading"
    )
