"""The release version is one value in four places: VERSION (padded), the manifest and the source fallback
(semver, no zero padding) and a CHANGELOG section (padded)."""
from __future__ import annotations

import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]


def _padded() -> str:
    value = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"\d+\.\d{2}\.\d{3}", value), f"VERSION {value!r} is not X.XX.XXX"
    return value


def _semver(padded: str) -> str:
    return ".".join(str(int(part)) for part in padded.split("."))


def test_the_manifest_holds_the_semver_form_of_version() -> None:
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert manifest["project"]["version"] == _semver(_padded())


def test_the_source_fallback_matches_the_manifest() -> None:
    source = (ROOT / "teselado" / "__init__.py").read_text(encoding="utf-8")
    fallbacks = set(re.findall(r'__version__ = "([^"]+)"', source))
    assert fallbacks == {_semver(_padded())}


def test_the_changelog_has_a_section_for_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(_padded())}\] - \d{{4}}-\d{{2}}-\d{{2}}$", changelog, re.MULTILINE)
