# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the one result of the main workflow
"""The main workflow has one job whose result speaks for all others."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.ci_workflow_inventory import ci_jobs

_BASH = shutil.which("bash")
_JQ = shutil.which("jq")
_PAGE = Path(__file__).resolve().parents[2] / "docs/development/ci_workflows.md"


def _verdict(results: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the command of the job as the hosted runner does, with the results of its needs."""
    (_, step) = ci_jobs()["ci-result"].body["steps"]
    assert step["env"] == {"RESULTS": "${{ toJSON(needs) }}"}
    needs = {name: {"result": result, "outputs": {}} for name, result in results.items()}
    return subprocess.run(
        [str(_BASH), "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        env={**os.environ, "RESULTS": json.dumps(needs, indent=2)},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_job_waits_for_every_job_and_runs_whatever_they_did() -> None:
    """A job that is skipped counts as passed in a branch protection, so this one never is."""
    jobs = {name: job.body for name, job in ci_jobs().items()}
    result = jobs["ci-result"]
    assert set(result["needs"]) == set(jobs) - {"ci-result", "publish-test-timings"}
    assert result["if"] == "${{ always() }}"
    assert "continue-on-error" not in result


@pytest.mark.skipif(_BASH is None or _JQ is None, reason="needs bash and jq, as the hosted runner")
def test_only_a_run_without_any_other_result_passes() -> None:
    """One failed, cancelled or skipped job makes the result red, and so does an empty list."""
    good = _verdict({"lint": "success", "test": "success"})
    assert good.returncode == 0, good.stderr
    assert good.stdout.splitlines() == ["success\tlint", "success\ttest", "true"]
    for other in ("failure", "cancelled", "skipped"):
        bad = _verdict({"lint": "success", "test": other})
        assert bad.returncode != 0
        assert f"{other}\ttest" in bad.stdout.splitlines()
    assert _verdict({}).returncode != 0


def test_the_page_says_what_each_job_answers_for() -> None:
    """A job that is added, renamed or removed changes the table."""
    text = _PAGE.read_text(encoding="utf-8")
    section = text.split("## The jobs of `ci.yml`\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([\w-]+)` \| (\S.*) \|$", section, re.MULTILINE)
    assert sorted(name for name, _purpose in rows) == sorted(ci_jobs())
