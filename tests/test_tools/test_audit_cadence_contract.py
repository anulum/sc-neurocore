# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Audit cadence workflow contract

"""Keep scheduled inventory collection wired to its native prerequisites."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, cast

import yaml


def _repo_root() -> Path:
    """Return the repository root containing the audit cadence workflow."""
    return Path(__file__).resolve().parents[2]


def _load_workflow() -> dict[str, Any]:
    """Load the audit cadence workflow through the same YAML surface CI uses."""
    workflow = _repo_root() / ".github" / "workflows" / "audit-cadence.yml"
    return cast(dict[str, Any], yaml.safe_load(workflow.read_text(encoding="utf-8")))


def _workflow_events(workflow: dict[str, Any]) -> dict[str, Any]:
    """Return GitHub event configuration while preserving YAML's boolean key quirk."""
    raw_events = workflow.get("on")
    if raw_events is None:
        raw_events = cast(dict[Any, Any], workflow).get(True, {})
    return cast(dict[str, Any], raw_events)


def _run_text(workflow: dict[str, Any]) -> str:
    """Return all shell snippets from the test-inventory job."""
    steps = workflow["jobs"]["test-inventory"]["steps"]
    return "\n".join(step["run"] for step in steps if isinstance(step, dict) and "run" in step)


def test_audit_cadence_workflow_is_monthly_and_manual() -> None:
    """Keep the recurring audit cadence explicit and low-privilege."""
    workflow = _load_workflow()
    events = _workflow_events(workflow)

    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["test-inventory"]["permissions"] == {"contents": "read"}
    assert "workflow_dispatch" in events
    assert events["schedule"] == [{"cron": "17 4 1 * *"}]
    assert workflow["concurrency"]["cancel-in-progress"] is False


def test_audit_cadence_collects_inventory_without_running_full_suite() -> None:
    """Ensure the monthly lane stays an inventory audit, not a full test run."""
    run_text = _run_text(_load_workflow())

    assert "python -m pytest tests/ --collect-only -q" in run_text
    assert "tools/test_inventory_audit.py" in run_text
    assert "--output audit-inventory.json" in run_text
    assert "python -m pytest tests/ -q" not in run_text
    assert "--cov" not in run_text


def _installed_locks(workflow: dict[str, Any], job: str) -> set[str]:
    """Return the requirement locks one job's "Install package" step installs.

    Parameters
    ----------
    workflow : dict of str to Any
        A loaded workflow.
    job : str
        The job identifier.

    Returns
    -------
    set of str
        Repository-relative lock paths named after ``-r``.
    """
    steps = workflow["jobs"][job]["steps"]
    runs = [
        step["run"]
        for step in steps
        if isinstance(step, dict) and step.get("name") == "Install package"
    ]
    assert len(runs) == 1, (job, len(runs))
    return set(re.findall(r"-r (requirements/[\w.-]+\.txt)", runs[0]))


def test_audit_cadence_installs_every_lock_the_ci_test_job_installs() -> None:
    """Collect the inventory with the packages the CI test job collects with.

    A lock the test job installs and the audit lane lacks lets a test module that imports one of
    its packages at module level stop collection (qiskit, 2026-12-07).
    """
    ci = cast(
        dict[str, Any],
        yaml.safe_load(
            (_repo_root() / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        ),
    )
    test_locks = _installed_locks(ci, "test")
    audit_locks = _installed_locks(_load_workflow(), "test-inventory")
    assert {"requirements/ci-torch-cpu.txt", "requirements/ci-quantum.txt"} <= test_locks
    assert test_locks <= audit_locks, sorted(test_locks - audit_locks)


def test_audit_cadence_builds_collection_gating_backends() -> None:
    """Keep native parity modules collectable instead of module-skipped."""
    workflow = _load_workflow()
    steps = workflow["jobs"]["test-inventory"]["steps"]
    uses = [str(step.get("uses", "")) for step in steps if isinstance(step, dict)]
    run_text = _run_text(workflow)

    assert any(item.startswith("actions/setup-go@") for item in uses)
    assert any(item.startswith("prefix-dev/setup-pixi@") for item in uses)
    assert "sudo apt-get install -y -qq iverilog" in run_text
    assert "hdl-toolchain" in workflow["jobs"]["test-inventory"]["needs"]
    assert "for model in rk4_neurons wilson_cowan" in run_text
    assert (
        'go_cshared "src/sc_neurocore/accel/go/${model}" "lib${model}.so" "${model}.go"' in run_text
    )
    # The only c-shared build is the out-of-tree one: cgo's header never lands beside a source.
    assert run_text.count("go build -buildmode=c-shared") == 1
    assert 'go build -buildmode=c-shared -o "$out/$lib" "$@"' in run_text
    assert 'cp "$out/$lib" "$dir/$lib"' in run_text
    assert "mojo build --emit shared-lib --target-cpu x86-64-v3" in run_text


def _julia_step(workflow: dict[str, Any], job: str) -> dict[str, Any]:
    """Return the ``julia-1-11`` setup step of one job.

    Parameters
    ----------
    workflow : dict of str to Any
        A loaded workflow.
    job : str
        The job identifier.

    Returns
    -------
    dict of str to Any
        The step whose ``id`` is ``julia-1-11``.
    """
    steps = [
        s
        for s in workflow["jobs"][job]["steps"]
        if isinstance(s, dict) and s.get("id") == "julia-1-11"
    ]
    assert len(steps) == 1, (job, len(steps))
    return cast(dict[str, Any], steps[0])


def test_audit_cadence_collects_the_julia_lane_as_ci_does() -> None:
    """Install the test job's juliacall runtime and require Julia, so the Julia-lane modules collect.

    Without them JuliaCall stays uninitialised and ``require_julia`` skips each Julia-lane module at
    collection: twelve modules went uncollected in every audit from 2026-12-01 to 2026-12-08.
    """
    ci = cast(
        dict[str, Any],
        yaml.safe_load(
            (_repo_root() / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        ),
    )
    audit = _load_workflow()
    assert ci["env"]["SC_NEUROCORE_REQUIRE_JULIA"] == "1"
    assert audit["jobs"]["test-inventory"]["env"]["SC_NEUROCORE_REQUIRE_JULIA"] == "1"
    ci_julia, audit_julia = _julia_step(ci, "test"), _julia_step(audit, "test-inventory")
    assert audit_julia["uses"] == ci_julia["uses"]
    assert audit_julia["with"]["version"] == ci_julia["with"]["version"]
    assert f'= "{ci_julia["with"]["version"]}"' in _run_text(audit)


def test_audit_evidence_is_uploaded_when_the_audit_fails() -> None:
    """The transcript and the verdict reach the artefact store on a failing audit too."""
    steps = _load_workflow()["jobs"]["test-inventory"]["steps"]
    upload = [s for s in steps if isinstance(s, dict) and s.get("name") == "Upload audit evidence"]
    assert len(upload) == 1 and upload[0]["if"] == "always()"


def test_audit_cadence_is_documented_and_in_navigation() -> None:
    """Keep the workflow, public guide, and MkDocs navigation connected."""
    repo = _repo_root()
    docs = (repo / "docs" / "development" / "audit_cadence.md").read_text(encoding="utf-8")
    mkdocs = (repo / "mkdocs.yml").read_text(encoding="utf-8")

    assert "Audit Cadence" in docs
    assert "tools/test_inventory_audit.py" in docs
    assert "audit-inventory.json" in docs
    assert "development/audit_cadence.md" in mkdocs
