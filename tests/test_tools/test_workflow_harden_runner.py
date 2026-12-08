# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every CI job starts by hardening its runner

"""Every job of every workflow starts with harden-runner, pinned and in audit mode.

Harden-Runner records each job's outbound network calls, so an unexpected destination of a build or test step is
visible. It has to be the first step, or the steps before it run unobserved. Audit mode comes first; a later change
narrows each job to the destinations its audit records show, with ``egress-policy: block``.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
PINNED = re.compile(r"^step-security/harden-runner@[0-9a-f]{40}$")


def _jobs() -> list[tuple[str, str, dict[str, Any]]]:
    """Return every job that runs its own steps, with its workflow file name.

    Returns
    -------
    list of tuple of (str, str, dict of str to Any)
        Workflow file name, job identifier and job, for jobs with ``steps``.
    """
    jobs = []
    for path in WORKFLOWS:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_id, job in (data.get("jobs") or {}).items():
            if "steps" in job:
                jobs.append((path.name, job_id, job))
    return jobs


def test_the_workflows_have_jobs_to_harden() -> None:
    """The inventory is not empty, so the per-job test below cannot pass vacuously."""
    assert len(WORKFLOWS) >= 20
    assert len(_jobs()) >= 60


@pytest.mark.parametrize(
    ("workflow", "job_id", "job"),
    _jobs(),
    ids=[f"{name}:{job_id}" for name, job_id, _ in _jobs()],
)
def test_every_job_starts_by_hardening_its_runner(
    workflow: str, job_id: str, job: dict[str, Any]
) -> None:
    """The first step is harden-runner, pinned by commit, auditing egress.

    Parameters
    ----------
    workflow : str
        Workflow file name.
    job_id : str
        Job identifier.
    job : dict of str to Any
        The job.
    """
    first = job["steps"][0]
    assert PINNED.match(str(first.get("uses", ""))), (workflow, job_id, first)
    assert first.get("with") == {"egress-policy": "audit"}, (workflow, job_id)
    later = [step for step in job["steps"][1:] if "harden-runner" in str(step.get("uses", ""))]
    assert not later, (workflow, job_id)
