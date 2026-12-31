# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Checkout credential persistence contract tests

"""Verify that no GitHub Actions checkout leaves its Git credentials behind."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

WORKFLOW_NAMES = tuple(sorted(path.name for path in WORKFLOWS_DIR.glob("*.yml")))


def _checkout_steps(workflow_name: str) -> list[tuple[str, dict[str, Any]]]:
    """Return all ``actions/checkout`` steps paired with their job names.

    Parameters
    ----------
    workflow_name : str
        Workflow filename relative to ``.github/workflows``.

    Returns
    -------
    list[tuple[str, dict[str, Any]]]
        Pairs of job identifier and checkout step mapping.
    """
    workflow_path = WORKFLOWS_DIR / workflow_name
    assert workflow_path.is_file(), f"Missing workflow: {workflow_path}"
    workflow = cast(dict[str, Any], yaml.safe_load(workflow_path.read_text(encoding="utf-8")))
    found: list[tuple[str, dict[str, Any]]] = []
    for job_name, job in cast(dict[str, Any], workflow.get("jobs", {})).items():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps", []):
            if isinstance(step, dict) and str(step.get("uses", "")).startswith("actions/checkout@"):
                found.append((job_name, step))
    return found


@pytest.mark.parametrize("workflow_name", WORKFLOW_NAMES)
def test_no_checkout_keeps_git_credentials(workflow_name: str) -> None:
    """Require ``persist-credentials: false`` in every checkout of every workflow.

    A checkout otherwise keeps the job's token on the disk of the runner until the job
    ends, where each later step and each program that it starts can read it. The
    repository is public, so a fetch needs no token, and a job that pushes names its
    token in that one step.

    Parameters
    ----------
    workflow_name : str
        Workflow filename relative to ``.github/workflows``.
    """
    for job_name, step in _checkout_steps(workflow_name):
        assert step.get("with", {}).get("persist-credentials") is False, (
            f"{workflow_name} job {job_name!r} omits persist-credentials: false"
        )


def test_the_checkouts_of_the_main_and_the_release_workflow_are_found() -> None:
    """The rule above reads real steps: both workflows check the repository out."""
    assert len(_checkout_steps("ci.yml")) > 20
    assert len(_checkout_steps("publish.yml")) > 4
