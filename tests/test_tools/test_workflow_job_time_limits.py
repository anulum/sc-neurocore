# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Time limits of the hosted workflow jobs

"""Every hosted job states how long it may run before GitHub ends it.

A job without a limit of its own may hold a runner for six hours. The limit ends a job that
hangs and judges no speed, so it lies well above the time that the job needs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
#: What GitHub allows a job that states no limit, in minutes.
GITHUB_LIMIT = 360


def _jobs_with_steps() -> list[tuple[str, str, dict[str, Any]]]:
    """Return every job that runs steps itself, with its workflow file and its name."""
    found = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        found += [(path.name, name, job) for name, job in jobs.items() if "steps" in job]
    return found


@pytest.mark.parametrize(
    ("workflow", "job_id", "job"),
    [pytest.param(*entry, id=f"{entry[0]}:{entry[1]}") for entry in _jobs_with_steps()],
)
def test_a_hosted_job_states_its_time_limit(
    workflow: str, job_id: str, job: dict[str, Any]
) -> None:
    """A job names its limit in minutes, or an expression that chooses one for its lane.

    Parameters
    ----------
    workflow : str
        Workflow file name.
    job_id : str
        Job identifier.
    job : dict of str to Any
        The job.
    """
    limit = job.get("timeout-minutes")
    if isinstance(limit, str):
        assert limit.startswith("${{") and limit.endswith("}}"), (workflow, job_id, limit)
    else:
        assert isinstance(limit, int) and 0 < limit <= GITHUB_LIMIT, (workflow, job_id, limit)
