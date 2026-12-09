# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The threat model cites only controls the repository has

"""The threat model covers every STRIDE class and cites only files the repository tracks.

``docs/development/threat_model.md`` lists, per trust boundary, the threats and the control that
stands against each. A control is a file of this repository; every repository path the page cites
is held to the tracked tree here, so the page cannot keep naming a control after it is removed.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/development/threat_model.md"
#: A backticked repository path: a known top-level directory or root file, then a path.
CITED = re.compile(
    r"`((?:src|engine|crates|tools|tests|docs|benchmarks|requirements|\.github|fuzz)/[^`\s]+|pyproject\.toml|SECURITY\.md)`"
)


def _tracked() -> set[str]:
    """Return the tracked repository paths.

    Returns
    -------
    set of str
        Every path ``git ls-files`` lists.
    """
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
    return set(listed.stdout.decode("utf-8").split("\0"))


def test_every_cited_control_is_a_tracked_file() -> None:
    """Each cited path names a tracked file, or a tracked directory for a trailing slash."""
    text = PAGE.read_text(encoding="utf-8")
    cited = sorted(set(CITED.findall(text)))
    assert len(cited) >= 20, cited
    tracked = _tracked()
    for path in cited:
        if path.endswith("/"):
            assert any(item.startswith(path) for item in tracked), path
        elif "*" in path:
            assert any(fnmatchcase(item, path) for item in tracked), path
        else:
            assert path in tracked, path


def test_every_stride_class_and_boundary_is_covered() -> None:
    """The page names the six STRIDE classes and has a control table for each of its five boundaries."""
    text = PAGE.read_text(encoding="utf-8").replace("**", "")
    for word in (
        "Spoofing",
        "Tampering",
        "Repudiation",
        "Information",
        "Denial of service",
        "Elevation of privilege",
    ):
        assert word in text, word
    boundaries = re.findall(r"^### \d\. ", text, flags=re.M)
    assert len(boundaries) == 5
    assert text.count("| Threat | Control |") == 5
    assert text.count("Residual risk:") >= 4


def test_the_policy_and_the_navigation_link_the_page() -> None:
    """SECURITY.md points to the threat model and the documentation navigation lists it."""
    assert "(docs/development/threat_model.md)" in (ROOT / "SECURITY.md").read_text(
        encoding="utf-8"
    )
    assert "Threat Model: development/threat_model.md" in (ROOT / "mkdocs.yml").read_text(
        encoding="utf-8"
    )
