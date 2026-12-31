# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — No script of the repository runs a download that nobody checked

"""Every script, container and workflow checks a download against a digest before it runs it.

``curl … | sh`` runs whatever the server sends at that moment. ``tools/install_container_rust.sh``
shows the other way: a fixed version, its reviewed SHA-256, then the start.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# A download whose output goes through a pipe into a shell, on one logical line.
_PIPED = re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:ba|da|k|z)?sh\b")
_EXECUTED = ("*.sh", "*Dockerfile*", "*Makefile", "*.yml", "*.yaml", "*.toml")


def _piped_downloads(text: str) -> list[str]:
    """Return the downloads of a script that go straight into a shell, comments left out."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return [match.group() for match in _PIPED.finditer("\n".join(lines).replace("\\\n", " "))]


@pytest.mark.parametrize(
    ("script", "found"),
    [
        ("curl -sSf https://sh.rustup.rs | sh -s -- -y\n", 1),
        ("wget -qO- https://example.org/i.sh \\\n  | sudo -E bash\n", 1),
        ("curl -o i.sh https://example.org/i.sh\nsha256sum -c i.sha256 && bash i.sh\n", 0),
        ("# curl https://example.org | sh\n", 0),
        ("curl -s https://example.org/list | sort | sha256sum\n", 0),
    ],
)
def test_a_download_that_runs_unchecked_is_found(script: str, found: int) -> None:
    """The search sees a pipe into a shell, also over two lines, and nothing else."""
    assert len(_piped_downloads(script)) == found


def test_no_script_of_the_repository_runs_an_unchecked_download() -> None:
    """Scripts, containers and workflows hold no download that goes straight into a shell."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *_EXECUTED],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    scripts = [ROOT / name for name in listed if name]
    assert ROOT / "tools/upcloud_benchmark.sh" in scripts
    offences = {
        str(path.relative_to(ROOT)): piped
        for path in scripts
        if (piped := _piped_downloads(path.read_text(encoding="utf-8")))
    }
    assert offences == {}
