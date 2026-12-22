# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One hosted run for each commit of a pull request

"""Check that no workflow runs twice for the same commit of a pull request."""

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
FILTERS = {"branches", "branches-ignore", "tags", "tags-ignore"}


def _events(path: Path) -> dict[str, Any]:
    """Return the events that start a workflow, with their filters."""
    events: dict[str, Any] = yaml.load(path.read_text("utf-8"), yaml.BaseLoader)["on"]
    return events


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda path: path.stem)
def test_a_push_to_a_pull_request_starts_one_run(path: Path) -> None:
    """A push event without a branch filter would repeat the run of the pull request event."""
    events = _events(path)
    if "push" in events and "pull_request" in events:
        assert FILTERS & set(events["push"]), f"{path.name} runs on every push of every branch"


def test_the_checks_of_main_still_run_on_a_push_to_main() -> None:
    """The filter names main, the only branch that receives direct pushes."""
    for name in ("dependency-audit", "security-scanners", "v3-engine", "yosys-synth"):
        assert _events(WORKFLOWS / f"{name}.yml")["push"]["branches"] == ["main"]
