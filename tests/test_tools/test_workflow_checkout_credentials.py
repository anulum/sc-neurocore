# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Checkout credential persistence contract tests

"""Verify read-only GitHub Actions workflows disable persisted git credentials."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

HARDENED_READONLY_WORKFLOWS = (
    "audit-cadence.yml",
    "compiler-e2e.yml",
    "dependency-audit.yml",
    "docs.yml",
    "hdc-reference.yml",
    "hdl-toolchain.yml",
    "meep-reference.yml",
    "mlir-circt.yml",
    "pre-commit.yml",
    "publish.yml",
    "recorder-coverage.yml",
    "release-build.yml",
    "studio-desktop-bundle.yml",
    "studio-desktop-installation.yml",
    "studio-desktop-runtime.yml",
    "v3-wheels.yml",
    "yosys-synth.yml",
)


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


@pytest.mark.parametrize("workflow_name", HARDENED_READONLY_WORKFLOWS)
def test_readonly_workflows_disable_checkout_credential_persistence(workflow_name: str) -> None:
    """Require every checkout step in hardened workflows to set ``persist-credentials: false``."""
    checkouts = _checkout_steps(workflow_name)
    assert checkouts, f"No actions/checkout steps found in {workflow_name}"
    for job_name, step in checkouts:
        assert step.get("with", {}).get("persist-credentials") is False, (
            f"{workflow_name} job {job_name!r} omits persist-credentials: false"
        )
