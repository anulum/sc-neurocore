# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — hosted gates that do not hide one another

"""One hosted run names every red gate, because no gate waits for another one."""

from __future__ import annotations

import re

import pytest

from tools.ci_workflow_inventory import ci_job

#: The last step of the preparation in each job whose gates stand side by side.
PREPARATION = {"test": "prepared", "lint": "tools"}

#: What a gate runs: the tests, a simulation, or a generator that compares its committed record.
#: The digest of a downloaded archive is part of the preparation.
GATE = re.compile(r"-m pytest|hdl/test_|tools/cosim_|tools/\S+\.py[^\n]*--(?:check|base)")

#: Steps that need what other gates wrote, so a red one of those has to stop them.
DEPENDENT = {
    "Record compiler and candidate frontend coverage",
    "Preserve compiler and candidate coverage receipts",
}


def _steps(job: str) -> list[dict[str, object]]:
    """Return the steps of one hosted job."""
    steps = ci_job(job)["steps"]
    assert isinstance(steps, list)
    return steps


@pytest.mark.parametrize("job", PREPARATION)
def test_a_gate_runs_whatever_another_gate_said(job: str) -> None:
    """Every step behind the preparation asks for the preparation, not for the gates before it."""
    steps = _steps(job)
    last = [step.get("id") for step in steps].index(PREPARATION[job])
    asked = f"${{{{ !cancelled() && steps.{PREPARATION[job]}.outcome == 'success'"

    waiting = [
        step.get("name", step.get("uses"))
        for step in steps[last + 1 :]
        if not str(step.get("if", "")).startswith((asked, "always()"))
        and step.get("name") not in DEPENDENT
    ]

    assert waiting == []


@pytest.mark.parametrize("job", PREPARATION)
def test_the_preparation_holds_no_gate(job: str) -> None:
    """A red check among the preparation would hide every gate, so none stands there."""
    steps = _steps(job)
    last = [step.get("id") for step in steps].index(PREPARATION[job])

    for step in steps[: last + 1]:
        run = str(step.get("run", ""))
        assert not GATE.search(run), step.get("name")


@pytest.mark.parametrize("job", PREPARATION)
def test_a_condition_names_an_earlier_step(job: str) -> None:
    """A misspelt or later step has no outcome, and its gate would never run."""
    seen: set[str] = set()
    for step in _steps(job):
        named = str(step.get("if", "")).split("steps.")[1:]
        assert {name.split(".")[0] for name in named} <= seen, step.get("name")
        if "id" in step:
            seen.add(str(step["id"]))
