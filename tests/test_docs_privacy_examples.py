# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the examples of the privacy documentation run as printed

"""Run every Python example of the privacy pages, in the order a reader meets them."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _run_page(page: str) -> dict[str, object]:
    """Run the examples of one page in one namespace and return it."""
    blocks = re.findall(r"^```python\n(.*?)^```", (DOCS / page).read_text("utf-8"), re.M | re.S)
    assert blocks, f"{page} has no Python example"
    names: dict[str, object] = {}
    for number, block in enumerate(blocks, 1):
        exec(compile(block, f"{page} example {number}", "exec"), names)
    return names


def test_the_privacy_reference_runs() -> None:
    """The reference page's contract, noise and audit work as printed."""
    names = _run_page("api/privacy.md")
    assert {"contract", "noisy_spikes", "result"} <= names.keys()


def test_the_privacy_tutorial_prints_what_it_states(capsys: pytest.CaptureFixture[str]) -> None:
    """The tutorial's accountant stops after ten releases, as its comment says."""
    _run_page("tutorials/62_privacy.md")
    line = "Privacy: epsilon=10.0000/10.0 (10 steps), delta=1e-05"
    assert line in capsys.readouterr().out.splitlines()
    assert f"# {line}" in (DOCS / "tutorials/62_privacy.md").read_text("utf-8")
