# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the examples in the guide to the research modules

"""The guide to the research modules names only what there is."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "api" / "research-speculative.md"


def test_the_examples_of_the_guide_run() -> None:
    """Every Python example runs as it is printed."""
    examples = re.findall(r"^```python\n(.*?)^```$", GUIDE.read_text(encoding="utf-8"), re.M | re.S)
    assert examples
    for example in examples:
        exec(compile(example, str(GUIDE), "exec"), {})


def test_the_table_lists_every_package() -> None:
    """The table names the folders with modules, no more and no fewer."""
    text = GUIDE.read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `(\w+)/` \|", text, re.M))
    assert listed == {p.parent.name for p in (ROOT / "research").glob("*/__init__.py")} - {"tests"}


def test_the_hosted_checks_run_the_command_of_the_guide() -> None:
    """The command for the tests is the one that every push is checked with."""
    commands = re.findall(
        r"^PYTHONPATH=\S+ python -m pytest .*$", GUIDE.read_text(encoding="utf-8"), re.M
    )
    assert len(commands) == 1
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"        run: {commands[0]}\n" in workflow
