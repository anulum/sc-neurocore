# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Source version of the federation manifest

"""The federation manifest stamps the version constant of its own source tree and nothing else.

A child interpreter imports a package tree that differs from this one in ``_version.py`` alone.
Another version of the package may be installed beside it; the manifest must not take that one.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("scpn_studio_platform")

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "sc_neurocore"
CHILD = """
from sc_neurocore.federation import build_manifest
print("stamped", build_manifest().studio_version)
"""


def manifest_of_a_tree_with_version(root: Path, version: str) -> subprocess.CompletedProcess[str]:
    """Build the manifest from a tree whose version constant is *version*."""
    tree = root / "src" / "sc_neurocore"
    tree.mkdir(parents=True)
    for entry in PACKAGE.iterdir():
        if entry.name not in {"_version.py", "__pycache__"}:
            (tree / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (tree / "_version.py").write_text(f"VERSION = {version!r}\n", encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-P", "-c", CHILD],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        cwd=root,
        check=False,
    )


def test_the_manifest_stamps_the_constant_of_its_own_tree(tmp_path: Path) -> None:
    """A tree with another version constant stamps that version."""
    done = manifest_of_a_tree_with_version(tmp_path, "0.0.7")

    assert done.returncode == 0, done.stderr
    assert "stamped 0.0.7" in done.stdout.splitlines()


def test_an_empty_version_is_refused_and_not_replaced(tmp_path: Path) -> None:
    """A damaged tree with an empty constant gets a refusal, not the installed version."""
    done = manifest_of_a_tree_with_version(tmp_path, "")

    assert done.returncode == 1
    assert "stamped" not in done.stdout
    assert "studio_version must be non-empty" in done.stderr
