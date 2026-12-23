# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the command that checks the Studio federation manifest

"""Run the manifest command as a maintainer runs it, on right, stale and broken manifests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("scpn_studio_platform")

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED = REPO_ROOT / "docs" / "_generated" / "studio_manifest.json"


def _manifest_command(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the command in a fresh interpreter with the sources of this checkout."""
    return subprocess.run(
        [sys.executable, "-P", "tools/emit_studio_manifest.py", *arguments],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _older_version(envelope: dict[str, Any]) -> None:
    """Stamp a version that no source tree of today carries."""
    envelope["schema_a"]["studio_version"] = "0.0.7"


def _no_version(envelope: dict[str, Any]) -> None:
    """Take the version stamp away."""
    del envelope["schema_a"]["studio_version"]


def _one_verb_less(envelope: dict[str, Any]) -> None:
    """Drop an advertised verb."""
    envelope["schema_a"]["verbs"].pop()


def _nothing(envelope: dict[str, Any]) -> None:
    """Change no value; the caller writes the same envelope in another layout."""


def test_the_committed_manifest_passes_and_is_what_the_command_writes(tmp_path: Path) -> None:
    """A fresh manifest is the committed one, byte for byte, and both pass the check."""
    fresh = tmp_path / "new" / "studio_manifest.json"
    written = _manifest_command("--artifact", str(fresh))
    assert written.returncode == 0, written.stderr
    assert written.stdout == f"wrote {fresh}\n"
    assert fresh.read_bytes() == COMMITTED.read_bytes()

    checked = _manifest_command("--check")
    assert (checked.returncode, checked.stdout) == (0, ""), checked.stderr


@pytest.mark.parametrize("change", [_older_version, _no_version, _one_verb_less, _nothing])
def test_a_manifest_that_the_producer_would_not_write_is_stale(
    tmp_path: Path, change: Callable[[dict[str, Any]], None]
) -> None:
    """The version counts like every other field, and so does the layout of the file."""
    envelope = json.loads(COMMITTED.read_text(encoding="utf-8"))
    change(envelope)
    altered = tmp_path / "studio_manifest.json"
    altered.write_text(json.dumps(envelope), encoding="utf-8")
    before = altered.read_bytes()

    checked = _manifest_command("--check", "--artifact", str(altered))
    assert checked.returncode == 1, checked.stderr
    assert checked.stdout == f"{altered} is stale; run `python tools/emit_studio_manifest.py`.\n"
    assert altered.read_bytes() == before


@pytest.mark.parametrize("content", [None, b"", b"{ no manifest"])
def test_a_missing_or_unreadable_manifest_is_refused_in_words(
    tmp_path: Path, content: bytes | None
) -> None:
    """A file that is absent or holds no manifest fails the check without a traceback."""
    target = tmp_path / "studio_manifest.json"
    if content is not None:
        target.write_bytes(content)

    checked = _manifest_command("--check", "--artifact", str(target))
    state = "missing" if content is None else "stale"
    assert checked.returncode == 1
    assert checked.stdout == f"{target} is {state}; run `python tools/emit_studio_manifest.py`.\n"
    assert checked.stderr == ""
