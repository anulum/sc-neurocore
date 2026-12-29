# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public pages and engine manifests state the package version

"""Hold the public pages, the changelog and the engine manifests to the version of the package."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = str(
    tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
)


def test_public_pages_name_the_project_version() -> None:
    """The front page of the repository and the one of the documentation name the version."""
    for page in ("README.md", "docs/index.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert VERSION in text, f"{page} does not mention package version {VERSION}"


def test_the_changelog_covers_the_project_version() -> None:
    """The version has its section, or the fragments of its section wait for the release."""
    changelog = (ROOT / "docs" / "CHANGELOG.md").read_text(encoding="utf-8")
    waiting = sorted((ROOT / "changelog.d").glob("+*.md"))
    assert f"\n## [{VERSION}]" in changelog or waiting, (
        f"docs/CHANGELOG.md has no section {VERSION} and changelog.d holds no fragment"
    )


def test_engine_release_metadata_uses_project_version() -> None:
    """The crate and the wheel of the engine have the version of the package."""
    crate = tomllib.loads((ROOT / "engine" / "Cargo.toml").read_text(encoding="utf-8"))
    wheel = tomllib.loads((ROOT / "bridge" / "pyproject.toml").read_text(encoding="utf-8"))
    assert crate["package"]["version"] == VERSION
    assert wheel["project"]["version"] == VERSION


def test_docs_index_does_not_advertise_previous_release_version() -> None:
    """The front page of the documentation does not present the former minor release as this one."""
    major, minor, patch = (int(part) for part in VERSION.split("."))
    if minor == 0:
        return
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert f"Version {major}.{minor - 1}.{patch}" not in index
