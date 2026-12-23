# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tutorials run from their first example to their last

"""Run the examples of a tutorial in order, as a reader does who types them in one session.

An example may use names of the ones before it. Where a block of output follows an example, the
example prints exactly that.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"
PAGES = ("25_sc_quantum_bridge.md",)
#: An example and, below it, the output it states.
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.M | re.S)


@pytest.mark.parametrize("name", PAGES)
def test_a_tutorial_runs_from_top_to_bottom(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every example runs after the ones above it and prints the output the page states.

    Parameters
    ----------
    name : str
        File name of the tutorial.
    tmp_path : Path
        Empty folder in which the examples run.
    capsys : pytest.CaptureFixture[str]
        Captures what an example prints.
    """
    text = (TUTORIALS / name).read_text(encoding="utf-8")
    if re.search(r"^ *(?:import|from) matplotlib\b", text, re.M):
        pytest.importorskip("matplotlib", reason="the tutorial draws a plot").use("Agg")
    examples = list(EXAMPLE.finditer(text))
    assert len(examples) == len(
        re.findall(r"^\s*(?:`{3,}|~{3,})\s*(?:python|py)\b", text, re.M | re.I)
    )
    names: dict[str, object] = {"__name__": "__main__"}
    with contextlib.chdir(tmp_path):
        for match in examples:
            line = text.count("\n", 0, match.start()) + 2
            exec(compile("\n" * (line - 1) + match[1], name, "exec"), names)
            printed = capsys.readouterr().out
            if match[2] is not None:
                assert printed == match[2], f"{name}:{line}"
