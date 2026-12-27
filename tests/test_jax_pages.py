# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that run the examples of the pages on JAX

"""Run the examples of the pages on JAX, each page from its first example to its last."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest

pytest.importorskip("jax")

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = ("guides/jax_surrogate_paths.md", "tutorials/37_jax_training.md")
#: An example and, where it prints something, the output that the page states.
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.M | re.S)


@pytest.mark.parametrize("name", PAGES)
def test_the_examples_of_a_page_print_what_it_states(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A later example goes on with the names of the earlier ones, as a reader would."""
    text = (DOCS / name).read_text(encoding="utf-8")
    examples = EXAMPLE.findall(text)
    assert len(examples) == len(re.findall(r"^\s*```python\b", text, re.M)) > 0
    names: dict[str, object] = {"__name__": "__main__"}
    with contextlib.chdir(tmp_path):
        for number, (source, stated) in enumerate(examples, start=1):
            exec(compile(source, f"{name}, example {number}", "exec"), names)
            assert capsys.readouterr().out == stated
