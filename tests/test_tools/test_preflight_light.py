# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The pre-push hook leaves the heavy gates to the hosted runners, which run every one

"""Every gate the light preflight leaves out runs on the hosted runners, and the pre-push hook is light.

The pre-push hook runs ``tools/preflight.py --light``: no compiler, no whole-package type or security scan and no
test suite on the workstation. That is only safe while each gate it leaves out is a step of a workflow that runs for
every push to ``main`` and every pull request, and whose path filter, if it has one, selects every input the gate
guards locally. Each entry of ``LEFT_TO_CI`` names its workflow and the command text the workflow must contain.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest
import yaml

from tools.preflight import GATE_GUARDS, GATES, LEFT_TO_CI, main

ROOT = Path(__file__).resolve().parents[2]
RANGE_GATES = {"docstring-scope-range", "pre-commit-range"}


def test_every_left_gate_is_a_preflight_gate() -> None:
    """The table names gates the preflight has, so no entry can silently match nothing."""
    names = {name for name, _ in GATES} | RANGE_GATES
    assert set(LEFT_TO_CI) <= names, sorted(set(LEFT_TO_CI) - names)
    assert {"cargo-clippy", "rust-doc-ratchet", "mypy", "frontend", "pre-commit-range"} <= set(
        LEFT_TO_CI
    )


def _glob(pattern: str) -> re.Pattern[str]:
    """Compile a workflow path filter: ``**`` crosses directories, ``*`` and ``?`` stay within one.

    Parameters
    ----------
    pattern : str
        One ``paths`` entry of a workflow trigger.

    Returns
    -------
    re.Pattern of str
        A pattern that matches the repository paths the entry selects.
    """
    parts = re.split(r"(\*\*|\*|\?)", pattern)
    wildcards = {"**": ".*", "*": "[^/]*", "?": "[^/]"}
    return re.compile("".join(wildcards.get(part, re.escape(part)) for part in parts) + r"\Z")


def _sample(guard: str) -> str:
    """Return a repository path that a local gate's ``fnmatch`` guard selects, a directory deep.

    Parameters
    ----------
    guard : str
        One pattern of ``GATE_GUARDS``.

    Returns
    -------
    str
        The guard with each wildcard replaced by a nested file name.
    """
    return guard.replace("*", "nested/sample.file")


@pytest.mark.parametrize("gate", sorted(LEFT_TO_CI))
def test_every_left_gate_runs_in_its_workflow(gate: str) -> None:
    """Each left gate's workflow runs for every push to main and every pull request, and contains its command.

    A path filter on either trigger must select every input the gate guards locally, or a change to an
    unselected input would skip the gate locally and on the runners alike.

    Parameters
    ----------
    gate : str
        A gate the light preflight leaves out.
    """
    workflow, commands = LEFT_TO_CI[gate]
    text = (ROOT / workflow).read_text(encoding="utf-8")
    document = yaml.safe_load(text)
    triggers: dict[str, Any] = document.get("on", document.get(True))
    for event in ("push", "pull_request"):
        assert event in triggers, (gate, workflow, event)
        trigger = triggers[event] or {}
        assert "main" in trigger.get("branches", ["main"]), (gate, workflow, event)
        assert not any(_glob(p).match("main") for p in trigger.get("branches-ignore", [])), (
            gate,
            event,
        )
        # An ignore filter could hide a guarded input from the run; none is used, so none is allowed.
        assert "paths-ignore" not in trigger, (gate, workflow, event)
        paths = trigger.get("paths")
        if paths:
            for guard in GATE_GUARDS.get(gate, ()):
                assert any(_glob(p).match(_sample(guard)) for p in paths), (
                    gate,
                    workflow,
                    event,
                    guard,
                )
    for command in commands:
        assert command in text, (gate, workflow, command)


def test_the_path_filter_reading_matches_the_engine_inputs() -> None:
    """The filter reading selects nested files for ``**`` only, so a missing workflow path is caught."""
    assert _glob("engine/**").match(_sample("engine/*"))
    assert not _glob("engine/*").match(_sample("engine/*"))
    assert _glob("Cargo.lock").match(_sample("Cargo.lock"))
    assert not _glob("engine/**").match(_sample("Cargo.lock"))


def test_the_pre_push_hook_runs_the_light_preflight() -> None:
    """The hook a push runs calls the light mode and nothing heavier."""
    hook = (ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    commands = [line.strip() for line in hook.splitlines() if line.strip().startswith("python ")]
    assert commands == ["python tools/preflight.py --light"]


@pytest.mark.parametrize("flag", ["--all-gates", "--full-suite"])
def test_light_cannot_be_combined_with_a_full_run(
    flag: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A light run that also asks for every gate or the suite is refused, not half-honoured.

    Parameters
    ----------
    flag : str
        The full-run flag combined with ``--light``.
    monkeypatch : pytest.MonkeyPatch
        Sets the command-line arguments.
    """
    monkeypatch.setattr("sys.argv", ["preflight.py", "--light", flag])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
