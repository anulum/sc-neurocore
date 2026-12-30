# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pages whose examples print what the page states

"""Run every Python example of the listed pages and compare its output with the block below it."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = (
    "guides/getting-started.md",
    "guides/USER_MANUAL.md",
    "api/energy_accounting.md",
    "api/hub.md",
    "api/interfaces.md",
    "api/model_zoo.md",
    "api/models.md",
    "api/qat.md",
    "api/quantum.md",
    "api/snn_optimizer.md",
    "api/models/dendrify.md",
    "api/models/destexhe_thalamic.md",
    "api/models/tsodyks_markram.md",
    "tutorials/35_model_zoo.md",
    "tutorials/66_snn_optimizer.md",
    "tutorials/72_energy_accounting.md",
    "tutorials/77_qat.md",
)
#: An example and, below it, the output it states.
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.M | re.S)


def examples() -> list[object]:
    """Return the source and the stated output of each example, named after page and line."""
    found: list[object] = []
    for name in PAGES:
        text = (DOCS / name).read_text(encoding="utf-8")
        for match in EXAMPLE.finditer(text):
            line = len(text[: match.start(1)].splitlines())
            found.append(pytest.param(match[1], match[2], id=f"{name}:{line}"))
    return found


@pytest.mark.parametrize(("source", "stated"), examples())
def test_an_example_prints_what_the_page_states(
    source: str, stated: str | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each example runs on its own, in an empty folder, and prints exactly the output below it."""
    if re.search(r"^(?:import|from) (?:matplotlib|sc_neurocore\.viz)\b", source, re.M):
        pytest.importorskip("matplotlib", reason="the example draws a plot").use("Agg")
    with contextlib.chdir(tmp_path):
        exec(compile(source, "example", "exec"), {"__name__": "__main__"})
    assert capsys.readouterr().out == (stated if stated is not None else "")


@pytest.mark.parametrize("name", PAGES)
def test_no_example_of_a_page_is_overlooked(name: str) -> None:
    """Every Python block is found, also when somebody indents it or writes the fence differently."""
    text = (DOCS / name).read_text(encoding="utf-8")
    blocks = len(re.findall(r"^\s*(?:`{3,}|~{3,})\s*(?:python|py)\b", text, re.M | re.I))
    assert len(EXAMPLE.findall(text)) == blocks > 0
